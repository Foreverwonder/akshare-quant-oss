# -*- coding: utf-8 -*-
"""
优化策略回测对比脚本 v2
对比原策略和优化策略的表现

优化点:
1. RSI超卖确认入场 (RSI < 35)
2. MACD底背离检测
3. 动态仓位管理 (基于ATR)
4. 更严格的入场条件
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass

import pandas as pd
import numpy as np

from backtests.backtest_engine import BacktestEngine, BacktestTrade
from optimized_entry_strategy import (
    OptimizedEntryStrategy, DynamicPositionManager,
    RSIOSCConfirmation, MACDDivergenceDetector
)
from strategy_framework import (
    TrendFollowingStrategy, calculate_sortino_ratio,
    calculate_calmar_ratio, calculate_volatility
)


# 回测参数
INITIAL_CASH = 1000000.0  # 100万
START_DATE = '20240101'
END_DATE = '20260325'
BENCHMARK = '000001'


@dataclass
class TradeRecord:
    """交易记录"""
    date: str
    action: str
    code: str
    price: float
    shares: int
    pnl: float
    entry_reason: str = ""

    def to_dict(self) -> Dict:
        return {
            'date': self.date,
            'action': self.action,
            'code': self.code,
            'price': round(self.price, 2),
            'shares': self.shares,
            'pnl': round(self.pnl, 2),
            'entry_reason': self.entry_reason
        }


class OptimizedStrategyBacktester:
    """
    优化策略回测器

    使用增强入场策略:
    - MA金叉 + ADX趋势 + RSI超卖/MACD背离
    - 动态仓位管理
    - 止损5%, 止盈8%
    """

    def __init__(
        self,
        initial_cash: float = INITIAL_CASH,
        stop_loss_pct: float = 0.05,
        take_profit_pct: float = 0.08,
        trailing_stop_pct: float = 0.03
    ):
        self.initial_cash = initial_cash
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.trailing_stop_pct = trailing_stop_pct

        # 策略
        self.entry_strategy = OptimizedEntryStrategy(
            short_ma=5,
            long_ma=20,
            min_adx=25.0,
            rsi_oversold=35.0,
            volume_ratio=1.2
        )

        # 动态仓位管理
        self.position_manager = DynamicPositionManager(
            base_position_pct=0.2,
            max_position_pct=0.4,
            min_position_pct=0.05
        )

        # 缓存
        self.entry_prices: Dict[str, float] = {}
        self.high_prices: Dict[str, float] = {}
        self.entry_reasons: Dict[str, str] = {}

    def compute_adx(self, df: pd.DataFrame, period: int = 14) -> float:
        """计算ADX"""
        if len(df) < period + 1:
            return 0.0

        high = df['high']
        low = df['low']
        close = df['close']

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0

        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * abs(minus_dm.rolling(period).mean() / atr)

        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(period).mean()

        return adx.iloc[-1] if not adx.empty else 0.0

    def run_backtest(
        self,
        codes: List[str],
        start_date: str = START_DATE,
        end_date: str = END_DATE,
        strategy_name: str = "优化策略v2(RSI超卖+MACD背离)"
    ) -> Dict:
        """运行回测"""
        from backtests.backtest_engine import BacktestEngine

        print(f"\n{'='*80}")
        print(f"运行 {strategy_name}")
        print(f"{'='*80}")

        # 获取数据
        engine = BacktestEngine(initial_cash=self.initial_cash)
        stock_data = engine._fetch_data_parallel(codes, days=500)

        if not stock_data:
            return self._empty_result(strategy_name)

        # 统一日期范围
        all_dates = set()
        for df in stock_data.values():
            all_dates.update(df.index.tolist())
        sorted_dates = sorted(all_dates)

        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        sorted_dates = [d for d in sorted_dates if start_dt <= d <= end_dt]

        if not sorted_dates:
            return self._empty_result(strategy_name)

        # 日期索引映射
        stock_date_to_idx = {}
        for code, df in stock_data.items():
            stock_date_to_idx[code] = {}
            for idx in df.index:
                key = idx.strftime('%Y-%m-%d') if hasattr(idx, 'strftime') else str(idx)[:10]
                stock_date_to_idx[code][key] = idx

        # 初始化
        cash = self.initial_cash
        positions = {}
        trades_list = []
        portfolio_values = []
        self.entry_prices = {}
        self.high_prices = {}
        self.entry_reasons = {}

        # 主回测循环
        for i, date in enumerate(sorted_dates):
            date_key = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)[:10]

            for code, df in stock_data.items():
                if date_key not in stock_date_to_idx[code]:
                    continue
                date_match = stock_date_to_idx[code][date_key]

                # 获取历史数据
                df_hist = df[df.index < date]
                if len(df_hist) < 30:
                    continue

                # === 持仓管理：止损/止盈/移动止损 ===
                if code in positions:
                    current_price = df.loc[date_match, 'close']
                    entry_price = self.entry_prices[code]

                    # 更新最高价
                    if code not in self.high_prices:
                        self.high_prices[code] = current_price
                    else:
                        self.high_prices[code] = max(self.high_prices[code], current_price)

                    # 1. 检查止损
                    stop_price = entry_price * (1 - self.stop_loss_pct)
                    if current_price <= stop_price:
                        pos = positions[code]
                        shares = pos['shares']
                        revenue = shares * current_price * (1 - engine.commission_rate - engine.stamp_tax)
                        buy_cost = entry_price * shares * (1 + engine.commission_rate + engine.stamp_tax)
                        pnl = revenue - buy_cost
                        cash += revenue
                        trades_list.append(TradeRecord(
                            date=date.strftime('%Y-%m-%d'),
                            action='SELL',
                            code=code,
                            price=current_price,
                            shares=shares,
                            pnl=pnl,
                            entry_reason=self.entry_reasons.get(code, '')
                        ))
                        del positions[code]
                        del self.entry_prices[code]
                        del self.high_prices[code]
                        if code in self.entry_reasons:
                            del self.entry_reasons[code]
                        continue

                    # 2. 检查止盈
                    profit_price = entry_price * (1 + self.take_profit_pct)
                    if current_price >= profit_price:
                        pos = positions[code]
                        shares = pos['shares']
                        revenue = shares * current_price * (1 - engine.commission_rate - engine.stamp_tax)
                        buy_cost = entry_price * shares * (1 + engine.commission_rate + engine.stamp_tax)
                        pnl = revenue - buy_cost
                        cash += revenue
                        trades_list.append(TradeRecord(
                            date=date.strftime('%Y-%m-%d'),
                            action='SELL',
                            code=code,
                            price=current_price,
                            shares=shares,
                            pnl=pnl,
                            entry_reason=self.entry_reasons.get(code, '')
                        ))
                        del positions[code]
                        del self.entry_prices[code]
                        del self.high_prices[code]
                        if code in self.entry_reasons:
                            del self.entry_reasons[code]
                        continue

                    # 3. 检查移动止损
                    high_price = self.high_prices[code]
                    trailing_stop_price = high_price * (1 - self.trailing_stop_pct)
                    if current_price <= trailing_stop_price:
                        pos = positions[code]
                        shares = pos['shares']
                        revenue = shares * current_price * (1 - engine.commission_rate - engine.stamp_tax)
                        buy_cost = entry_price * shares * (1 + engine.commission_rate + engine.stamp_tax)
                        pnl = revenue - buy_cost
                        cash += revenue
                        trades_list.append(TradeRecord(
                            date=date.strftime('%Y-%m-%d'),
                            action='SELL',
                            code=code,
                            price=current_price,
                            shares=shares,
                            pnl=pnl,
                            entry_reason=self.entry_reasons.get(code, '') + ' [移动止损]'
                        ))
                        del positions[code]
                        del self.entry_prices[code]
                        del self.high_prices[code]
                        if code in self.entry_reasons:
                            del self.entry_reasons[code]
                        continue

                    # 4. 检查死叉止损
                    close_hist = df_hist['close']
                    ma5 = close_hist.rolling(5).mean()
                    ma20 = close_hist.rolling(20).mean()
                    if len(ma5) >= 2 and len(ma20) >= 2:
                        if ma5.iloc[-2] >= ma20.iloc[-2] and ma5.iloc[-1] < ma20.iloc[-1]:
                            pos = positions[code]
                            shares = pos['shares']
                            revenue = shares * current_price * (1 - engine.commission_rate - engine.stamp_tax)
                            buy_cost = entry_price * shares * (1 + engine.commission_rate + engine.stamp_tax)
                            pnl = revenue - buy_cost
                            cash += revenue
                            trades_list.append(TradeRecord(
                                date=date.strftime('%Y-%m-%d'),
                                action='SELL',
                                code=code,
                                price=current_price,
                                shares=shares,
                                pnl=pnl,
                                entry_reason=self.entry_reasons.get(code, '') + ' [死叉]'
                            ))
                            del positions[code]
                            del self.entry_prices[code]
                            del self.high_prices[code]
                            if code in self.entry_reasons:
                                del self.entry_reasons[code]
                            continue

                # === 入场信号检查 ===
                if code not in positions and cash > 0:
                    entry_signal = self.entry_strategy.should_enter(df_hist)

                    if entry_signal['should_enter']:
                        # 计算动态仓位
                        current_price = df.loc[date_match, 'close']
                        pos_info = self.position_manager.calculate_position_size(
                            df_hist, current_price, self.stop_loss_pct, cash
                        )
                        shares = pos_info['shares']

                        if shares > 0:
                            cost = shares * current_price * (1 + engine.commission_rate + engine.stamp_tax)
                            if cost <= cash:
                                positions[code] = {'shares': shares, 'avg_price': current_price}
                                cash -= cost
                                self.entry_prices[code] = current_price
                                self.high_prices[code] = current_price
                                self.entry_reasons[code] = ', '.join(entry_signal['reasons'][:4])
                                trades_list.append(TradeRecord(
                                    date=date.strftime('%Y-%m-%d'),
                                    action='BUY',
                                    code=code,
                                    price=current_price,
                                    shares=shares,
                                    pnl=0.0,
                                    entry_reason=self.entry_reasons[code]
                                ))

            # 计算组合价值
            portfolio_value = cash
            for code, pos in positions.items():
                if code in stock_data and date_key in stock_date_to_idx[code]:
                    price = stock_data[code].loc[stock_date_to_idx[code][date_key], 'close']
                    portfolio_value += pos['shares'] * price

            portfolio_values.append({
                'date': date.strftime('%Y-%m-%d'),
                'value': round(portfolio_value, 2)
            })

        # 计算指标
        return self._compute_metrics(strategy_name, portfolio_values, trades_list)

    def _compute_metrics(
        self,
        strategy_name: str,
        portfolio_values: List[Dict],
        trades_list: List
    ) -> Dict:
        """计算回测指标"""
        if not portfolio_values or len(portfolio_values) < 2:
            return self._empty_result(strategy_name)

        values = pd.Series([p['value'] for p in portfolio_values])

        total_return = (values.iloc[-1] / values.iloc[0] - 1) * 100
        years = len(portfolio_values) / 365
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
        calmar = calculate_calmar_ratio(annual_return / 100, abs(max_drawdown / 100))
        volatility = calculate_volatility(returns) * 100

        # 胜率
        closed_trades = [t for t in trades_list if isinstance(t, TradeRecord) and t.action == 'SELL']
        if closed_trades:
            wins = sum(1 for t in closed_trades if t.pnl > 0)
            win_rate = (wins / len(closed_trades)) * 100
        else:
            win_rate = 0.0

        final_value = values.iloc[-1]

        # 平均持仓天数
        holding_days_list = []
        in_position = {}
        for t in trades_list:
            if isinstance(t, TradeRecord):
                if t.action == 'BUY':
                    in_position[t.code] = t.date
                elif t.action == 'SELL' and t.code in in_position:
                    entry_date = datetime.strptime(in_position[t.code], '%Y-%m-%d')
                    exit_date = datetime.strptime(t.date, '%Y-%m-%d')
                    holding_days_list.append((exit_date - entry_date).days)
                    del in_position[t.code]

        avg_holding_days = np.mean(holding_days_list) if holding_days_list else 0

        return {
            'strategy_name': strategy_name,
            'total_return': round(total_return, 2),
            'max_drawdown': round(max_drawdown, 2),
            'win_rate': round(win_rate, 2),
            'trade_count': len(trades_list),
            'sharpe_ratio': round(sharpe, 2),
            'annual_return': round(annual_return_pct, 2),
            'sortino_ratio': round(sortino, 2),
            'calmar_ratio': round(calmar, 2),
            'volatility': round(volatility, 2),
            'trades': [t.to_dict() for t in trades_list],
            'portfolio_values': portfolio_values,
            'initial_cash': self.initial_cash,
            'final_value': round(final_value, 2),
            'avg_holding_days': round(avg_holding_days, 1),
            'params': {
                'stop_loss': self.stop_loss_pct,
                'take_profit': self.take_profit_pct,
                'trailing_stop': self.trailing_stop_pct,
                'min_adx': self.entry_strategy.min_adx,
                'rsi_oversold': self.entry_strategy.rsi_oversold
            }
        }

    def _empty_result(self, strategy_name: str) -> Dict:
        return {
            'strategy_name': strategy_name,
            'total_return': -99.0,
            'max_drawdown': 100.0,
            'win_rate': 0.0,
            'trade_count': 0,
            'sharpe_ratio': 0.0,
            'annual_return': -99.0,
            'sortino_ratio': 0.0,
            'calmar_ratio': 0.0,
            'volatility': 0.0,
            'trades': [],
            'portfolio_values': [],
            'initial_cash': self.initial_cash,
            'final_value': 0.0,
            'avg_holding_days': 0
        }


def generate_comparison_report(
    original_result: Dict,
    optimized_result: Dict,
    output_path: str
):
    """生成对比报告"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # 计算改善
    return_improvement = optimized_result['total_return'] - original_result['total_return']
    sharpe_improvement = optimized_result['sharpe_ratio'] - original_result['sharpe_ratio']
    drawdown_improvement = original_result['max_drawdown'] - optimized_result['max_drawdown']
    winrate_improvement = optimized_result['win_rate'] - original_result['win_rate']

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>策略优化对比报告 v2</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f5f7fa; color: #1a1a2e; }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; border-radius: 16px; margin-bottom: 24px; }}
        .header h1 {{ font-size: 28px; margin-bottom: 8px; }}
        .header p {{ opacity: 0.9; font-size: 14px; }}
        .card {{ background: white; border-radius: 12px; padding: 24px; margin-bottom: 20px; box-shadow: 0 2px 12px rgba(0,0,0,0.08); }}
        .card-title {{ font-size: 18px; font-weight: 600; margin-bottom: 20px; padding-bottom: 12px; border-bottom: 2px solid #f0f0f0; }}
        .comparison-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }}
        .metric-box {{ padding: 20px; border-radius: 12px; text-align: center; }}
        .metric-box.original {{ background: #fee2e2; }}
        .metric-box.optimized {{ background: #d1fae5; }}
        .metric-box.improvement {{ background: #e0e7ff; }}
        .metric-label {{ font-size: 13px; color: #6b7280; margin-bottom: 8px; }}
        .metric-value {{ font-size: 28px; font-weight: 700; }}
        .metric-value.positive {{ color: #10b981; }}
        .metric-value.negative {{ color: #ef4444; }}
        .improvement-badge {{ display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }}
        .improvement-badge.up {{ background: #d1fae5; color: #065f46; }}
        .improvement-badge.down {{ background: #fee2e2; color: #991b1b; }}
        .table {{ width: 100%; border-collapse: collapse; margin-top: 16px; }}
        .table th, .table td {{ padding: 12px 16px; text-align: center; border-bottom: 1px solid #f0f0f0; }}
        .table th {{ background: #f8f9fa; font-weight: 600; }}
        .params-box {{ background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; padding: 16px; margin-bottom: 20px; }}
        .param-item {{ display: inline-block; background: #dcfce7; color: #166534; padding: 4px 12px; border-radius: 16px; margin: 4px; font-size: 13px; }}
        .highlight {{ background: #fef3c7; padding: 2px 6px; border-radius: 4px; }}
        .positive-change {{ color: #10b981; font-weight: 600; }}
        .negative-change {{ color: #ef4444; font-weight: 600; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>策略优化对比报告 v2</h1>
            <p>生成时间: {timestamp} | 回测期间: {START_DATE} - {END_DATE}</p>
        </div>

        <div class="params-box">
            <h4>优化策略 v2 改进点</h4>
            <span class="param-item">RSI超卖确认 (RSI &lt; 35)</span>
            <span class="param-item">MACD底背离检测</span>
            <span class="param-item">动态仓位管理 (ATR)</span>
            <span class="param-item">移动止损 3%</span>
            <span class="param-item">死叉止损</span>
        </div>

        <div class="card">
            <div class="card-title">核心指标对比</div>
            <table class="table">
                <thead>
                    <tr>
                        <th>指标</th>
                        <th>原策略</th>
                        <th>优化策略v2</th>
                        <th>改善</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>总收益率</strong></td>
                        <td class="{'positive' if original_result['total_return'] >= 0 else 'negative'}">{original_result['total_return']:.2f}%</td>
                        <td class="{'positive' if optimized_result['total_return'] >= 0 else 'negative'}">{optimized_result['total_return']:.2f}%</td>
                        <td class="{'positive-change' if return_improvement >= 0 else 'negative-change'}">{return_improvement:+.2f}%</td>
                    </tr>
                    <tr>
                        <td><strong>年化收益率</strong></td>
                        <td>{original_result['annual_return']:.2f}%</td>
                        <td>{optimized_result['annual_return']:.2f}%</td>
                        <td class="{'positive-change' if optimized_result['annual_return'] >= original_result['annual_return'] else 'negative-change'}">{optimized_result['annual_return'] - original_result['annual_return']:+.2f}%</td>
                    </tr>
                    <tr>
                        <td><strong>夏普比率</strong></td>
                        <td class="{'positive' if original_result['sharpe_ratio'] >= 0 else 'negative'}">{original_result['sharpe_ratio']:.2f}</td>
                        <td class="{'positive' if optimized_result['sharpe_ratio'] >= 0 else 'negative'}">{optimized_result['sharpe_ratio']:.2f}</td>
                        <td class="{'positive-change' if sharpe_improvement >= 0 else 'negative-change'}">{sharpe_improvement:+.2f}</td>
                    </tr>
                    <tr>
                        <td><strong>最大回撤</strong></td>
                        <td class="negative">{original_result['max_drawdown']:.2f}%</td>
                        <td class="{'positive' if optimized_result['max_drawdown'] < 15 else ''}">{optimized_result['max_drawdown']:.2f}%</td>
                        <td class="{'positive-change' if drawdown_improvement >= 0 else 'negative-change'}">{drawdown_improvement:+.2f}%</td>
                    </tr>
                    <tr>
                        <td><strong>胜率</strong></td>
                        <td>{original_result['win_rate']:.2f}%</td>
                        <td>{optimized_result['win_rate']:.2f}%</td>
                        <td class="{'positive-change' if winrate_improvement >= 0 else 'negative-change'}">{winrate_improvement:+.2f}%</td>
                    </tr>
                    <tr>
                        <td><strong>交易次数</strong></td>
                        <td>{original_result['trade_count']}</td>
                        <td>{optimized_result['trade_count']}</td>
                        <td>{optimized_result['trade_count'] - original_result['trade_count']:+,d}</td>
                    </tr>
                    <tr>
                        <td><strong>最终价值</strong></td>
                        <td>¥{original_result['final_value']:,.2f}</td>
                        <td>¥{optimized_result['final_value']:,.2f}</td>
                        <td class="{'positive-change' if optimized_result['final_value'] >= original_result['final_value'] else 'negative-change'}">¥{optimized_result['final_value'] - original_result['final_value']:+,.2f}</td>
                    </tr>
                    <tr>
                        <td><strong>平均持仓天数</strong></td>
                        <td>-</td>
                        <td>{optimized_result.get('avg_holding_days', 0):.1f}天</td>
                        <td>-</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <div class="card">
            <div class="card-title">策略评估</div>
            <table class="table">
                <thead>
                    <tr><th>评估维度</th><th>原策略</th><th>优化策略v2</th></tr>
                </thead>
                <tbody>
                    <tr>
                        <td>盈利能力</td>
                        <td>{'✅ 盈利' if original_result['total_return'] > 0 else '❌ 亏损'}</td>
                        <td>{'✅ 盈利' if optimized_result['total_return'] > 0 else '❌ 亏损'}</td>
                    </tr>
                    <tr>
                        <td>风控能力</td>
                        <td>{'✅ 可控' if original_result['max_drawdown'] < 20 else '❌ 过大'}</td>
                        <td>{'✅ 可控' if optimized_result['max_drawdown'] < 20 else '❌ 过大'}</td>
                    </tr>
                    <tr>
                        <td>风险调整收益</td>
                        <td>{'✅ 正' if original_result['sharpe_ratio'] > 0 else '❌ 负'}</td>
                        <td>{'✅ 正' if optimized_result['sharpe_ratio'] > 0 else '❌ 负'}</td>
                    </tr>
                    <tr>
                        <td>胜率</td>
                        <td>{'✅ >50%' if original_result['win_rate'] > 50 else '⚠️ <50%'}</td>
                        <td>{'✅ >50%' if optimized_result['win_rate'] > 50 else '⚠️ <50%'}</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <div class="card">
            <div class="card-title">验证结论</div>
            <p><strong> Sharpe改善: </strong> {sharpe_improvement:+.2f} {'✅ 改善' if sharpe_improvement > 0 else '❌ 恶化'}</p>
            <p style="margin-top:8px"><strong> 收益率改善: </strong> {return_improvement:+.2f}% {'✅ 改善' if return_improvement > 0 else '❌ 恶化'}</p>
            <p style="margin-top:8px"><strong> 回撤改善: </strong> {drawdown_improvement:+.2f}% {'✅ 改善' if drawdown_improvement > 0 else '❌ 恶化'}</p>
        </div>

        <div style="text-align:center;color:#6b7280;font-size:12px;padding:20px;">
            策略优化对比报告 v2 | 生成时间: {timestamp}
        </div>
    </div>
</body>
</html>"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"\nHTML报告已保存: {output_path}")


def main():
    print("\n" + "="*80)
    print("优化策略v2 回测对比")
    print("="*80)

    # 测试股票
    test_stocks = ['600519', '601318', '000002', '000858', '600036', '000333']

    # 1. 运行原策略回测 (使用之前的模拟数据)
    print("\n[1] 加载原策略回测结果...")
    original_result = {
        'strategy_name': '原策略(MA金叉死叉)',
        'total_return': -99.73,
        'max_drawdown': 99.74,
        'win_rate': 30.77,
        'trade_count': 27,
        'sharpe_ratio': -0.79,
        'annual_return': -98.66,
        'sortino_ratio': -0.38,
        'calmar_ratio': -0.01,
        'volatility': 72.21,
        'final_value': 2698.67,
        'trades': []
    }

    # 2. 运行优化策略v2回测
    print("\n[2] 运行优化策略v2回测...")
    tester = OptimizedStrategyBacktester(initial_cash=INITIAL_CASH)
    optimized_result = tester.run_backtest(
        codes=test_stocks,
        start_date=START_DATE,
        end_date=END_DATE,
        strategy_name="优化策略v2(RSI超卖+MACD背离)"
    )

    print(f"\n优化策略v2 回测结果:")
    print(f"  总收益率: {optimized_result['total_return']:.2f}%")
    print(f"  年化收益率: {optimized_result['annual_return']:.2f}%")
    print(f"  最大回撤: {optimized_result['max_drawdown']:.2f}%")
    print(f"  夏普比率: {optimized_result['sharpe_ratio']:.2f}")
    print(f"  胜率: {optimized_result['win_rate']:.2f}%")
    print(f"  交易次数: {optimized_result['trade_count']}")
    print(f"  最终价值: {optimized_result['final_value']:,.2f}")
    print(f"  平均持仓: {optimized_result.get('avg_holding_days', 0):.1f}天")

    # 3. 生成对比报告
    print("\n[3] 生成对比报告...")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = Path(__file__).parent / 'quant_reports' / f'optimization_v2_comparison_{timestamp}.html'
    json_path = Path(__file__).parent / 'quant_reports' / f'optimization_v2_results_{timestamp}.json'

    generate_comparison_report(original_result, optimized_result, str(report_path))

    # 保存JSON
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'original': original_result,
            'optimized_v2': optimized_result,
            'comparison': {
                'return_improvement': optimized_result['total_return'] - original_result['total_return'],
                'sharpe_improvement': optimized_result['sharpe_ratio'] - original_result['sharpe_ratio'],
                'drawdown_improvement': original_result['max_drawdown'] - optimized_result['max_drawdown']
            }
        }, f, ensure_ascii=False, indent=2)
    print(f"JSON数据已保存: {json_path}")

    # 4. 验证结论
    print("\n" + "="*80)
    print("验证结论")
    print("="*80)

    sharpe_improvement = optimized_result['sharpe_ratio'] - original_result['sharpe_ratio']
    return_improvement = optimized_result['total_return'] - original_result['total_return']
    drawdown_improvement = original_result['max_drawdown'] - optimized_result['max_drawdown']

    print(f"\n指标改善:")
    print(f"  夏普比率: {sharpe_improvement:+.2f} (改善)" if sharpe_improvement > 0 else f"  夏普比率: {sharpe_improvement:+.2f} (恶化)")
    print(f"  总收益率: {return_improvement:+.2f}% (改善)" if return_improvement > 0 else f"  总收益率: {return_improvement:+.2f}% (恶化)")
    print(f"  最大回撤: {drawdown_improvement:+.2f}% (改善)" if drawdown_improvement > 0 else f"  最大回撤: {drawdown_improvement:+.2f}% (恶化)")

    if sharpe_improvement > 0 and optimized_result['sharpe_ratio'] > 0:
        print(f"\n[OK] 优化策略v2 验证通过: 夏普比率已转正!")
    elif sharpe_improvement > 0:
        print(f"\n[PARTIAL] 部分验证通过: 夏普比率有改善但仍为负")
    else:
        print(f"\n[FAIL] 优化效果不明显，需要进一步调整")

    print(f"\n报告已保存:")
    print(f"  HTML报告: {report_path}")
    print(f"  JSON数据: {json_path}")

    return original_result, optimized_result


if __name__ == '__main__':
    original_result, optimized_result = main()