"""
并行回测引擎 - 优化版本
性能优化策略：
1. 预计算技术指标（避免每步重复计算）
2. 向量化信号生成
3. 增量计算组合价值
4. 减少内存分配
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from typing import List, Dict, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

from data.akshare_data import fetch_historical_data
from strategy_framework import (
    BaseStrategy, BacktestTrade,
    calculate_sortino_ratio, calculate_calmar_ratio,
    calculate_volatility, calculate_risk_metrics,
    calculate_monthly_returns, calculate_annual_returns
)

from core.backtest.engine import DetailedBacktestResult, BacktestEngine
from core.trading.price_limit_checker import PriceLimitAndLiquidityFilter
from core.strategy.position_sizing import DynamicDrawdownSizer

import logging
logger = logging.getLogger(__name__)


class IndicatorCache:
    """技术指标缓存 - 避免重复计算"""

    def __init__(self):
        self._cache: Dict[str, object] = {}

    def compute_ma(self, df: pd.DataFrame, periods: List[int]) -> Dict[int, pd.Series]:
        """预计算均线"""
        result = {}
        for period in periods:
            col_name = f'ma_{period}'
            if col_name not in self._cache:
                self._cache[col_name] = df['close'].rolling(period).mean()
            result[period] = self._cache[col_name]
        return result

    def compute_rsi(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """预计算RSI"""
        col_name = f'rsi_{period}'
        if col_name not in self._cache:
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / loss
            self._cache[col_name] = 100 - (100 / (1 + rs))
        return self._cache[col_name]

    def compute_macd(
        self,
        df: pd.DataFrame,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """预计算MACD"""
        cache_key = f'macd_{fast}_{slow}_{signal}'
        if cache_key not in self._cache:
            ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
            ema_slow = df['close'].ewm(span=slow, adjust=False).mean()
            macd_line = ema_fast - ema_slow
            signal_line = macd_line.ewm(span=signal, adjust=False).mean()
            hist = macd_line - signal_line
            self._cache[cache_key] = (macd_line, signal_line, hist)
        return self._cache[cache_key]

    def compute_bbands(
        self,
        df: pd.DataFrame,
        period: int = 20,
        std_dev: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """预计算布林带"""
        cache_key = f'bbands_{period}_{std_dev}'
        if cache_key not in self._cache:
            middle = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            upper = middle + (std * std_dev)
            lower = middle - (std * std_dev)
            self._cache[cache_key] = (lower, middle, upper)
        return self._cache[cache_key]

    def compute_kdj(
        self,
        df: pd.DataFrame,
        k_period: int = 9,
        d_period: int = 3
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """预计算KDJ（向量化版本）"""
        cache_key = f'kdj_{k_period}_{d_period}'
        if cache_key not in self._cache:
            low = df['low'].rolling(window=k_period).min()
            high = df['high'].rolling(window=k_period).max()
            close = df['close']
            rsv = (close - low) / (high - low) * 100
            rsv = rsv.fillna(50)

            # 向量化K/D计算：使用ewm替代Python循环，alpha=1/3 等价于 (2/3)*prev + (1/3)*rsv
            k = rsv.ewm(alpha=1/3, adjust=False).mean()
            d = k.ewm(alpha=1/3, adjust=False).mean()
            j = 3 * k - 2 * d

            self._cache[cache_key] = (k, d, j)
        return self._cache[cache_key]

    def compute_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """预计算ATR"""
        cache_key = f'atr_{period}'
        if cache_key not in self._cache:
            high_low = df['high'] - df['low']
            high_close = abs(df['high'] - df['close'].shift())
            low_close = abs(df['low'] - df['close'].shift())
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            self._cache[cache_key] = tr.rolling(period).mean()
        return self._cache[cache_key]

    def precompute_all(self, df: pd.DataFrame):
        """预计算所有常用指标"""
        self.compute_ma(df, [5, 10, 20, 60, 120])
        self.compute_rsi(df, 14)
        self.compute_macd(df, 12, 26, 9)
        self.compute_bbands(df, 20, 2.0)
        self.compute_kdj(df, 9, 3)
        self.compute_atr(df, 14)

    def clear(self):
        """清空缓存"""
        self._cache.clear()


class OptimizedBacktestEngine:
    """
    优化版回测引擎
    性能优化策略：
    1. 预计算技术指标（避免每步重复计算）
    2. 向量化信号生成
    3. 增量计算组合价值
    4. 减少内存分配
    """

    def __init__(
        self,
        initial_cash: float = 100000.0,
        enable_limit_filter: bool = True,
        reject_illiquid: bool = True,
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
        self.limit_filter = PriceLimitAndLiquidityFilter(
            reject_illiquid=reject_illiquid
        ) if enable_limit_filter else None
        # 动态仓位管理器 (基于回撤)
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

    def run_backtest(
        self,
        strategy: BaseStrategy,
        codes: List[str],
        start_date: str = None,
        end_date: str = None,
        benchmark_code: str = '000001'
    ) -> DetailedBacktestResult:
        """运行优化版回测"""
        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y%m%d')

        # 并行获取数据
        stock_data = self._fetch_data_parallel(codes, days=500)

        if not stock_data:
            return self._empty_result(strategy.name)

        # 统一日期范围
        all_dates = set()
        for df in stock_data.values():
            all_dates.update(df.index.tolist())
        sorted_dates = sorted(all_dates)

        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        sorted_dates = [d for d in sorted_dates if start_dt <= d <= end_dt]

        if not sorted_dates:
            return self._empty_result(strategy.name)

        # 预计算所有股票的指标
        indicator_caches: Dict[str, IndicatorCache] = {}
        for code, df in stock_data.items():
            cache = IndicatorCache()
            cache.precompute_all(df)
            indicator_caches[code] = cache

        # 预构建日期索引映射和指标切片
        stock_date_to_idx = {}
        stock_indicator_slices = {}
        for code, df in stock_data.items():
            stock_date_to_idx[code] = {}
            for idx in df.index:
                key = idx.strftime('%Y-%m-%d') if hasattr(idx, 'strftime') else str(idx)[:10]
                stock_date_to_idx[code][key] = idx

            # 预计算指标切片: date -> (df_hist, indicators_dict)
            # 避免每步重复 filter + copy + reindex
            cache = indicator_caches[code]
            stock_indicator_slices[code] = {}
            for date in sorted_dates:
                date_key = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)[:10]
                if date_key not in stock_date_to_idx[code]:
                    continue
                df_hist = df[df.index < date]
                if len(df_hist) < 20:
                    continue
                # 直接用 loc 而非 copy+reindex: 避免重复内存分配
                indicators = {}
                for col_name, value in cache._cache.items():
                    if isinstance(value, tuple):
                        for i, series in enumerate(value):
                            indicators[f'{col_name}_{i}'] = series.loc[df_hist.index]
                    else:
                        indicators[col_name] = value.loc[df_hist.index]
                stock_indicator_slices[code][date_key] = (df_hist, indicators)

        # 获取基准数据
        benchmark_df = None
        benchmark_dates = {}
        if benchmark_code:
            benchmark_df = fetch_historical_data(benchmark_code, days=500)
            if benchmark_df is not None:
                benchmark_df = benchmark_df[benchmark_df.index.isin(sorted_dates)]
                # 构建基准日期到索引的映射
                for idx in benchmark_df.index:
                    key = idx.strftime('%Y-%m-%d') if hasattr(idx, 'strftime') else str(idx)[:10]
                    benchmark_dates[key] = idx

        # 初始化状态
        cash = self.initial_cash
        positions = {}
        trades_list = []
        portfolio_values = []
        benchmark_values = []

        # 预分配数组（性能优化）
        n_dates = len(sorted_dates)
        portfolio_value_arr = np.zeros(n_dates)

        # 动态回撤仓位控制：峰值追踪
        self._peak_value = self.initial_cash

        # 主回测循环
        for i, date in enumerate(sorted_dates):
            date_key = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)[:10]

            for code, df in stock_data.items():
                if date_key not in stock_date_to_idx[code]:
                    continue

                # 使用预计算的指标切片
                if date_key not in stock_indicator_slices[code]:
                    continue
                df_hist, indicators = stock_indicator_slices[code][date_key]

                # 注入预计算的指标
                df_with_indicators = df_hist.copy()
                for col_name, series in indicators.items():
                    df_with_indicators[col_name] = series

                signals = strategy.generate_signals(code, df_with_indicators)
                signal = signals[0] if signals else 'HOLD'

                # 执行交易
                if signal == 'BUY' and code not in positions and cash > 0:
                    price = df.loc[stock_date_to_idx[code][date_key], 'close']
                    prev_close = df_hist['close'].iloc[-1]

                    # 涨跌停/流动性过滤检查
                    if self.limit_filter is not None:
                        can_buy, reason = self.limit_filter.can_buy(
                            code, price, prev_close, df_hist
                        )
                        if not can_buy:
                            continue

                    # 滑点模型: 买入价上浮
                    exec_price = price * (1 + self.slippage_pct)

                    # 计算当前回撤 (用于动态仓位管理)
                    current_drawdown_value = cash  # 没有持仓时，现金就是组合价值
                    for _c, _p in positions.items():
                        if _c in stock_data and date_key in stock_date_to_idx[_c]:
                            _price = stock_data[_c].loc[stock_date_to_idx[_c][date_key], 'close']
                            current_drawdown_value += _p['shares'] * _price
                    position_multiplier = 1.0
                    if self.drawdown_sizer is not None:
                        dd = max(0.0, (self._peak_value - current_drawdown_value) / self._peak_value) if self._peak_value > 0 else 0.0
                        position_multiplier = self.drawdown_sizer.get_position_multiplier(dd)

                    shares = int(cash * position_multiplier / exec_price / 100) * 100
                    if shares > 0:
                        cost = shares * exec_price * (1 + self.commission_rate + self.stamp_tax)
                        if cost <= cash:
                            positions[code] = {'shares': shares, 'avg_price': exec_price}
                            cash -= cost
                            trades_list.append(BacktestTrade(
                                date=date.strftime('%Y-%m-%d'),
                                action='BUY',
                                code=code,
                                price=exec_price,
                                shares=shares,
                                pnl=0.0
                            ))

                elif signal == 'SELL' and code in positions:
                    pos = positions[code]
                    shares = pos['shares']
                    price = df.loc[stock_date_to_idx[code][date_key], 'close']
                    prev_close = df_hist['close'].iloc[-1]

                    # 跌停时无法卖出的检查
                    if self.limit_filter is not None:
                        can_sell, reason = self.limit_filter.can_sell(
                            code, price, prev_close
                        )
                        if not can_sell:
                            continue

                    # 滑点模型: 卖出价下浮
                    exec_price = price * (1 - self.slippage_pct)

                    revenue = shares * exec_price * (1 - self.commission_rate - self.stamp_tax)
                    avg_buy_price = pos['avg_price']
                    # 买入成本只计佣金 (印花税仅卖出时收取)
                    buy_cost = avg_buy_price * shares * (1 + self.commission_rate)
                    pnl = revenue - buy_cost
                    cash += revenue
                    trades_list.append(BacktestTrade(
                        date=date.strftime('%Y-%m-%d'),
                        action='SELL',
                        code=code,
                        price=exec_price,
                        shares=shares,
                        pnl=pnl
                    ))
                    del positions[code]

            # 计算组合价值（增量更新）
            portfolio_value = cash
            for code, pos in positions.items():
                if code in stock_data and date_key in stock_date_to_idx[code]:
                    price = stock_data[code].loc[stock_date_to_idx[code][date_key], 'close']
                    portfolio_value += pos['shares'] * price

            portfolio_value_arr[i] = portfolio_value
            portfolio_values.append({
                'date': date.strftime('%Y-%m-%d'),
                'value': round(portfolio_value, 2)
            })

            # 更新峰值 (用于动态回撤仓位控制)
            if portfolio_value > self._peak_value:
                self._peak_value = portfolio_value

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
        return self._compute_metrics(
            strategy.name, portfolio_values, benchmark_values,
            trades_list, portfolio_value_arr, sorted_dates
        )

    def _fetch_data_parallel(self, codes: List[str], days: int = 500) -> Dict[str, pd.DataFrame]:
        """并行获取多只股票数据"""
        stock_data = {}

        with ThreadPoolExecutor(max_workers=min(8, len(codes))) as executor:
            future_to_code = {
                executor.submit(fetch_historical_data, code, days): code
                for code in codes
            }

            for future in as_completed(future_to_code):
                code = future_to_code[future]
                try:
                    df = future.result()
                    if df is not None and len(df) > 0:
                        stock_data[code] = df
                except Exception as e:
                    logger.warning(f"OptimizedBacktestEngine: Failed to fetch data for {code}: {e}")
                    continue

        return stock_data

    def _compute_metrics(
        self,
        strategy_name: str,
        portfolio_values: List[Dict],
        benchmark_values: List[Dict],
        trades_list: List[BacktestTrade],
        value_arr: np.ndarray,
        sorted_dates: List
    ) -> DetailedBacktestResult:
        """计算回测指标"""
        if not portfolio_values or len(portfolio_values) < 2:
            return self._empty_result(strategy_name)

        values = pd.Series([p['value'] for p in portfolio_values])

        total_return = (values.iloc[-1] / values.iloc[0] - 1) * 100
        years = len(sorted_dates) / 365
        annual_return = (values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1 if years > 0 else 0
        annual_return_pct = annual_return * 100

        # 最大回撤
        peak = values.expanding(min_periods=1).max()
        drawdown = (values - peak) / peak
        max_drawdown = abs(drawdown.min()) * 100

        # 收益率序列
        returns = values.pct_change().dropna()

        # 夏普比率
        if len(returns) > 1 and returns.std() != 0:
            sharpe = (returns.mean() / returns.std()) * (252 ** 0.5)
        else:
            sharpe = 0.0

        # 其他指标
        sortino = calculate_sortino_ratio(returns)
        calmar = calculate_calmar_ratio(annual_return, abs(max_drawdown / 100))
        volatility = calculate_volatility(returns) * 100

        # 胜率
        closed_trades = [t for t in trades_list if t.action == 'SELL']
        if closed_trades:
            wins = sum(1 for t in closed_trades if t.pnl > 0)
            win_rate = (wins / len(closed_trades)) * 100
        else:
            win_rate = 0.0

        final_value = values.iloc[-1]

        # 风险指标
        risk_metrics = calculate_risk_metrics(portfolio_values, benchmark_values, trades_list)
        monthly_ret = calculate_monthly_returns(portfolio_values)
        annual_ret = calculate_annual_returns(portfolio_values)

        return DetailedBacktestResult(
            strategy_name=strategy_name,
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

    def _empty_result(self, strategy_name: str) -> DetailedBacktestResult:
        """返回空结果"""
        return DetailedBacktestResult(
            strategy_name=strategy_name,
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
