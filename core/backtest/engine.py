"""
回测引擎 - 核心模块
包含 BacktestEngine 和相关数据结构
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from typing import List, Dict, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed

from data.akshare_data import fetch_historical_data
from strategy_framework import (
    BaseStrategy, BacktestTrade,
    calculate_sortino_ratio, calculate_calmar_ratio,
    calculate_volatility, calculate_risk_metrics,
    calculate_monthly_returns, calculate_annual_returns
)
from core.trading.price_limit_checker import PriceLimitAndLiquidityFilter
from core.strategy.position_sizing import DynamicDrawdownSizer

import logging
logger = logging.getLogger(__name__)

import logging
logger = logging.getLogger(__name__)


@dataclass
class DetailedBacktestResult:
    """详细回测结果"""
    strategy_name: str
    total_return: float
    max_drawdown: float
    win_rate: float
    trade_count: int
    sharpe_ratio: float
    annual_return: float
    sortino_ratio: float
    calmar_ratio: float
    volatility: float
    trades: List[BacktestTrade]
    portfolio_values: List[Dict]
    benchmark_values: List[Dict]
    initial_cash: float
    final_value: float
    risk_metrics: object = None
    monthly_returns: list = None
    annual_returns: dict = None

    def to_dict(self) -> Dict:
        return {
            'strategy_name': self.strategy_name,
            'total_return': self.total_return,
            'max_drawdown': self.max_drawdown,
            'win_rate': self.win_rate,
            'trade_count': self.trade_count,
            'sharpe_ratio': self.sharpe_ratio,
            'annual_return': self.annual_return,
            'sortino_ratio': self.sortino_ratio,
            'calmar_ratio': self.calmar_ratio,
            'volatility': self.volatility,
            'trades': [t.to_dict() for t in self.trades],
            'portfolio_values': self.portfolio_values,
            'benchmark_values': self.benchmark_values,
            'initial_cash': self.initial_cash,
            'final_value': self.final_value,
            'risk_metrics': self.risk_metrics.to_dict() if self.risk_metrics else {},
            'monthly_returns': self.monthly_returns or [],
            'annual_returns': self.annual_returns or {}
        }


class BacktestEngine:
    """回测引擎（兼容原接口）"""

    def __init__(
        self,
        initial_cash: float = 100000.0,
        enable_limit_filter: bool = True,
        reject_illiquid: bool = True,
        risk_manager=None,
        drawdown_sizer=None,
        # Convenience params: auto-create DynamicDrawdownSizer
        enable_drawdown_sizer: bool = False,
        drawdown_sizer_max_dd: float = 0.20,
        drawdown_sizer_power: float = 1.5,
        drawdown_sizer_min_pos: float = 0.25,
        slippage_pct: float = 0.001,  # 滑点比例 (默认 0.1%)
    ):
        self.initial_cash = initial_cash
        self.commission_rate = 0.0003
        self.stamp_tax = 0.001
        self.slippage_pct = slippage_pct
        # 涨跌停 + 流动性过滤器
        self.limit_filter = PriceLimitAndLiquidityFilter(
            reject_illiquid=reject_illiquid
        ) if enable_limit_filter else None
        # 风险管理器 (止损/止盈/移动止损)
        self.risk_manager = risk_manager
        # 动态仓位管理器 (基于回撤) - 支持两种注入方式:
        #   1) drawdown_sizer= 直接传入实例
        #   2) enable_drawdown_sizer=True 自动创建
        if drawdown_sizer is not None:
            self.drawdown_sizer = drawdown_sizer
        elif enable_drawdown_sizer:
            self.drawdown_sizer = DynamicDrawdownSizer(
                max_allowed_dd=drawdown_sizer_max_dd,
                power=drawdown_sizer_power,
                min_position_pct=drawdown_sizer_min_pos,
            )
        else:
            self.drawdown_sizer = None
        # 回传 drawdown_sizer 给 RiskManager (如果有且支持)
        if self.risk_manager is not None and hasattr(self.risk_manager, 'drawdown_sizer'):
            self.risk_manager.drawdown_sizer = self.drawdown_sizer

    def _fetch_data_parallel(self, codes: List[str], days: int = 500, start_date: str = None, end_date: str = None) -> Dict[str, pd.DataFrame]:
        """并行获取多只股票数据"""
        stock_data = {}
        if not codes:
            return stock_data

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(codes)))) as executor:
            future_to_code = {
                executor.submit(fetch_historical_data, code, days, start_date, end_date): code
                for code in codes
            }

            for future in as_completed(future_to_code):
                code = future_to_code[future]
                try:
                    df = future.result()
                    if df is not None and len(df) > 0:
                        stock_data[code] = df
                except Exception as e:
                    logger.warning(f"Failed to fetch data for {code}: {e}")
                    continue

        return stock_data

    def run_backtest(self, strategy: BaseStrategy, codes: List[str],
                     start_date: str = None, end_date: str = None,
                     benchmark_code: str = '000001') -> DetailedBacktestResult:
        """
        运行回测 - 修复版
        - 使用严格的历史数据（排除未来数据）
        - 正确处理日期类型匹配
        - 返回完整的交易记录和风险指标
        """
        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y%m%d')

        # 获取历史数据 (并行获取以提高性能)
        stock_data = self._fetch_data_parallel(codes, days=500, start_date=start_date, end_date=end_date)

        if not stock_data:
            return DetailedBacktestResult(
                strategy_name=strategy.name,
                total_return=-99.0,
                max_drawdown=100.0,
                win_rate=0.0,
                trade_count=0,
                sharpe_ratio=0.0,
                annual_return=-99.0,
                sortino_ratio=0.0,
                calmar_ratio=0.0,
                volatility=0.0,
                trades=[],
                portfolio_values=[],
                benchmark_values=[],
                initial_cash=self.initial_cash,
                final_value=0.0
            )

        # 统一日期范围 - 使用datetime类型
        all_dates = set()
        for df in stock_data.values():
            all_dates.update(df.index.tolist())
        sorted_dates = sorted(all_dates)

        # 过滤日期范围
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        sorted_dates = [d for d in sorted_dates if start_dt <= d <= end_dt]

        if not sorted_dates:
            return DetailedBacktestResult(
                strategy_name=strategy.name,
                total_return=-99.0,
                max_drawdown=100.0,
                win_rate=0.0,
                trade_count=0,
                sharpe_ratio=0.0,
                annual_return=-99.0,
                sortino_ratio=0.0,
                calmar_ratio=0.0,
                volatility=0.0,
                trades=[],
                portfolio_values=[],
                benchmark_values=[],
                initial_cash=self.initial_cash,
                final_value=0.0
            )

        # 预构建日期到索引的映射表 - O(1) lookup替代O(n)循环
        stock_date_to_idx = {}
        for code, df in stock_data.items():
            stock_date_to_idx[code] = {}
            for idx in df.index:
                key = idx.strftime('%Y-%m-%d') if hasattr(idx, 'strftime') else str(idx)[:10]
                stock_date_to_idx[code][key] = idx

        # 获取基准数据
        benchmark_df = None
        benchmark_dates = {}
        if benchmark_code:
            benchmark_df = fetch_historical_data(benchmark_code, days=500, start_date=start_date, end_date=end_date)
            if benchmark_df is not None:
                benchmark_df = benchmark_df[benchmark_df.index.isin(sorted_dates)]
                # 构建基准日期到索引的映射
                for idx in benchmark_df.index:
                    key = idx.strftime('%Y-%m-%d') if hasattr(idx, 'strftime') else str(idx)[:10]
                    benchmark_dates[key] = idx

        # 模拟交易
        cash = self.initial_cash
        positions = {}
        trades_list = []
        portfolio_values = []
        benchmark_values = []
        buy_records = {}
        peak_portfolio_value = self.initial_cash  # 用于动态回撤仓位控制
        portfolio_value = self.initial_cash  # 初值，第一天内循环使用

        for i, date in enumerate(sorted_dates):
            date_key = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)[:10]

            # --- 风险管理: 先检查所有持仓的止损/止盈/移动止损 ---
            if self.risk_manager is not None and positions:
                for pos_code in list(positions.keys()):
                    pos = positions[pos_code]
                    pos_df = stock_data.get(pos_code)
                    if pos_df is None:
                        continue
                    if date_key not in stock_date_to_idx.get(pos_code, {}):
                        continue
                    pos_date_match = stock_date_to_idx[pos_code][date_key]
                    pos_price = pos_df.loc[pos_date_match, 'close']
                    
                    rm = self.risk_manager
                    risk_reason = ""
                    should_sell = False
                    
                    if rm.check_stop_loss(pos_code, pos_price):
                        should_sell = True
                        risk_reason = "止损"
                    elif rm.check_take_profit(pos_code, pos_price):
                        should_sell = True
                        risk_reason = "止盈"
                    elif rm.check_trailing_stop(pos_code, pos_price):
                        should_sell = True
                        risk_reason = "移动止损"
                    
                    if should_sell:
                        pos_shares = pos['shares']
                        revenue = pos_shares * pos_price * (1 - self.commission_rate - self.stamp_tax)
                        avg_buy = pos['avg_price']
                        buy_cost = avg_buy * pos_shares * (1 + self.commission_rate)
                        risk_pnl = revenue - buy_cost
                        cash += revenue
                        trades_list.append(BacktestTrade(
                            date=date.strftime('%Y-%m-%d'),
                            action='SELL',
                            code=pos_code,
                            price=pos_price,
                            shares=pos_shares,
                            pnl=risk_pnl,
                            notes=risk_reason,
                        ))
                        del positions[pos_code]
                        # 从风险管理器移除
                        if self.risk_manager is not None and pos_code in self.risk_manager.positions:
                            del self.risk_manager.positions[pos_code]

            for code, df in stock_data.items():
                if date_key not in stock_date_to_idx[code]:
                    continue
                date_match = stock_date_to_idx[code][date_key]

                df_hist = df[df.index < date]
                if len(df_hist) < 20:
                    continue

                # 更新持仓最高价 (用于移动止损)
                if code in positions and self.risk_manager is not None:
                    current_price = df.loc[date_match, 'close']
                    if code in self.risk_manager.positions:
                        self.risk_manager.positions[code]['peak_price'] = max(
                            self.risk_manager.positions[code].get('peak_price', current_price),
                            current_price
                        )

                signals = strategy.generate_signals(code, df_hist)
                signal = signals[0] if signals else 'HOLD'

                if signal == 'BUY' and code not in positions and cash > 0:
                    price = df.loc[date_match, 'close']
                    prev_close = df_hist['close'].iloc[-1]

                    # 涨跌停/流动性过滤检查
                    if self.limit_filter is not None:
                        can_buy, reason = self.limit_filter.can_buy(
                            code, price, prev_close, df_hist
                        )
                        if not can_buy:
                            continue

                    # 滑点模型: 买入价上浮 (更差的成交价)
                    exec_price_buy = price * (1 + self.slippage_pct)

                    # 计算当前回撤
                    current_drawdown = max(0.0, (peak_portfolio_value - portfolio_value) / peak_portfolio_value) if portfolio_value > 0 else 0.0
                    # 回撤时降低仓位
                    position_multiplier = 1.0
                    if self.drawdown_sizer is not None:
                        position_multiplier = self.drawdown_sizer.get_position_multiplier(current_drawdown)

                    shares = int(cash * position_multiplier / exec_price_buy / 100) * 100
                    if shares > 0:
                        cost = shares * exec_price_buy * (1 + self.commission_rate + self.stamp_tax)
                        if cost <= cash:
                            positions[code] = {'shares': shares, 'avg_price': exec_price_buy}
                            cash -= cost
                            # 注册到风险管理器
                            if self.risk_manager is not None:
                                self.risk_manager.positions[code] = {
                                    'entry_price': exec_price_buy,
                                    'peak_price': exec_price_buy,
                                    'date': date.strftime('%Y-%m-%d'),
                                }
                            trades_list.append(BacktestTrade(
                                date=date.strftime('%Y-%m-%d'),
                                action='BUY',
                                code=code,
                                price=exec_price_buy,
                                shares=shares,
                                pnl=0.0
                            ))
                            if code not in buy_records:
                                buy_records[code] = []
                            buy_records[code].append({'price': exec_price_buy, 'shares': shares})

                elif signal == 'SELL' and code in positions:
                    pos = positions[code]
                    shares = pos['shares']
                    price = df.loc[date_match, 'close']
                    prev_close = df_hist['close'].iloc[-1]

                    # 跌停时无法卖出的检查
                    if self.limit_filter is not None:
                        can_sell, reason = self.limit_filter.can_sell(
                            code, price, prev_close
                        )
                        if not can_sell:
                            continue

                    # 滑点模型: 卖出价下浮 (更差的成交价)
                    exec_price_sell = price * (1 - self.slippage_pct)

                    revenue = shares * exec_price_sell * (1 - self.commission_rate - self.stamp_tax)
                    avg_buy_price = pos['avg_price']
                    # 买入成本只计佣金 (印花税仅卖出时收取，已在收入侧扣除)
                    buy_cost = avg_buy_price * shares * (1 + self.commission_rate)
                    pnl = revenue - buy_cost
                    cash += revenue
                    trades_list.append(BacktestTrade(
                        date=date.strftime('%Y-%m-%d'),
                        action='SELL',
                        code=code,
                        price=exec_price_sell,
                        shares=shares,
                        pnl=pnl
                    ))
                    if code in buy_records:
                        del buy_records[code]
                    del positions[code]
                    # 从风险管理器移除
                    if self.risk_manager is not None and code in self.risk_manager.positions:
                        del self.risk_manager.positions[code]
            portfolio_value = cash
            for code, pos in positions.items():
                if code in stock_data:
                    df_code = stock_data[code]
                    if date_key in stock_date_to_idx[code]:
                        match = stock_date_to_idx[code][date_key]
                        price = df_code.loc[match, 'close']
                        portfolio_value += pos['shares'] * price

            portfolio_values.append({
                'date': date.strftime('%Y-%m-%d'),
                'value': round(portfolio_value, 2)
            })

            # 更新峰值 (用于动态回撤仓位控制)
            if portfolio_value > peak_portfolio_value:
                peak_portfolio_value = portfolio_value

            # 基准价值 (使用 benchmark_df 的真实数据)
            if benchmark_df is not None and len(benchmark_df) > 0 and date_key in benchmark_dates:
                bench_idx = benchmark_dates[date_key]
                bench_price = benchmark_df.loc[bench_idx]['close']
                bench_value = self.initial_cash * (bench_price / benchmark_df.iloc[0]['close'])
                benchmark_values.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'value': round(bench_value, 2)
                })

        # 计算指标
        if portfolio_values:
            values = pd.Series([p['value'] for p in portfolio_values])
            dates_str = [p['date'] for p in portfolio_values]

            total_return = (values.iloc[-1] / values.iloc[0] - 1) * 100
            years = len(sorted_dates) / 365
            annual_return = (values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1 if years > 0 else 0
            annual_return_pct = annual_return * 100

            peak = values.expanding(min_periods=1).max()
            drawdown = (values - peak) / peak
            max_drawdown = abs(drawdown.min()) * 100

            returns = values.pct_change().dropna()

            if len(returns) > 1 and returns.std() != 0:
                sharpe = (returns.mean() / returns.std()) * (252 ** 0.5)
            else:
                sharpe = 0.0

            sortino = calculate_sortino_ratio(returns)
            calmar = calculate_calmar_ratio(annual_return / 100, abs(max_drawdown / 100))
            volatility = calculate_volatility(returns) * 100

            closed_trades = [t for t in trades_list if t.action == 'SELL']
            if closed_trades:
                wins = sum(1 for t in closed_trades if t.pnl > 0)
                win_rate = (wins / len(closed_trades)) * 100
            else:
                win_rate = 0.0

            final_value = values.iloc[-1]
            risk_metrics = calculate_risk_metrics(portfolio_values, benchmark_values, trades_list)
            monthly_ret = calculate_monthly_returns(portfolio_values)
            annual_ret = calculate_annual_returns(portfolio_values)
        else:
            total_return = -100.0
            max_drawdown = 100.0
            sharpe = 0.0
            sortino = 0.0
            calmar = 0.0
            volatility = 0.0
            win_rate = 0.0
            annual_return_pct = -100.0
            final_value = 0.0
            risk_metrics = None
            monthly_ret = []
            annual_ret = {}

        return DetailedBacktestResult(
            strategy_name=strategy.name,
            total_return=round(total_return, 2),
            max_drawdown=round(max_drawdown, 2),
            win_rate=round(win_rate, 2),
            trade_count=len(trades_list),
            sharpe_ratio=round(sharpe, 2),
            annual_return=round(annual_return_pct, 2),
            sortino_ratio=round(sortino, 2),
            calmar_ratio=round(calmar, 2),
            volatility=round(volatility, 2),
            trades=trades_list,
            portfolio_values=portfolio_values,
            benchmark_values=benchmark_values,
            initial_cash=self.initial_cash,
            final_value=round(final_value, 2),
            risk_metrics=risk_metrics,
            monthly_returns=[m.to_dict() for m in monthly_ret] if monthly_ret else [],
            annual_returns=annual_ret
        )

    def compare_strategies(self, codes: List[str], start_date: str = None, end_date: str = None) -> List:
        """对比多个策略"""
        from strategy_framework import TrendFollowingStrategy, MultiFactorStrategy, BacktestResult

        strategies = [
            TrendFollowingStrategy(5, 20),
            TrendFollowingStrategy(10, 60),
            MultiFactorStrategy()
        ]

        results = []
        for strategy in strategies:
            result = self.run_backtest(strategy, codes, start_date, end_date)
            results.append(BacktestResult(
                strategy_name=result.strategy_name,
                total_return=result.total_return,
                max_drawdown=result.max_drawdown,
                win_rate=result.win_rate,
                trade_count=result.trade_count,
                sharpe_ratio=result.sharpe_ratio,
                annual_return=result.annual_return
            ))

        return results
