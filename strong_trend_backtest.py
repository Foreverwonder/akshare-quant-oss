# -*- coding: utf-8 -*-
"""
强趋势股票模拟盘验证
任务：
1. 使用强趋势股票(600519茅台ADX31.2、601318平安ADX41.5、000002万科ADX35.9)
2. 应用优化策略(止损5%/止盈8%/ADX>25过滤)
3. 生成回测报告
4. 验证策略在强趋势股票上的表现
5. 对比之前亏损股票的差异
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json
from datetime import datetime
from typing import List, Dict

import pandas as pd
import numpy as np

from backtests.backtest_engine import BacktestEngine
from enhanced_strategy import EnhancedTrendStrategy, ConservativeStrategy, OptimizedRiskManager
from strategy_framework import (
    TrendFollowingStrategy, MultiFactorStrategy,
    calculate_sortino_ratio, calculate_calmar_ratio,
    calculate_volatility, calculate_risk_metrics,
    calculate_monthly_returns, calculate_annual_returns
)
from data.akshare_data import fetch_historical_data, fetch_stock_names


# 强趋势股票列表
STRONG_TREND_STOCKS = {
    '600519': {'name': '贵州茅台', 'adx': 31.2},
    '601318': {'name': '中国平安', 'adx': 41.5},
    '000002': {'name': '万科A', 'adx': 35.9},
}

# 之前亏损的股票列表 (用于对比)
LOSING_STOCKS = {
    '000858': {'name': '五粮液'},
    '000333': {'name': '美的集团'},
    '600036': {'name': '招商银行'},
}

# 回测参数
INITIAL_CASH = 1000000.0  # 初始资金100万
START_DATE = '20240101'
END_DATE = '20260325'
BENCHMARK = '000001'  # 上证指数
YEN = ''

# 优化策略参数
STOP_LOSS_PCT = 0.05  # 止损5%
TAKE_PROFIT_PCT = 0.08  # 止盈8%
MIN_ADX = 25.0  # ADX>25过滤


class OptimizedBacktestEngine(BacktestEngine):
    """带风控的优化回测引擎"""

    def __init__(self, initial_cash: float = 1000000.0):
        super().__init__(initial_cash)
        self.stop_loss_pct = STOP_LOSS_PCT
        self.take_profit_pct = TAKE_PROFIT_PCT
        self.min_adx = MIN_ADX
        self.entry_prices: Dict[str, float] = {}
        self.high_prices: Dict[str, float] = {}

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

    def run_optimized_backtest(
        self,
        codes: List[str],
        start_date: str = START_DATE,
        end_date: str = END_DATE,
        strategy_name: str = "优化策略(止损5%/止盈8%/ADX>25)"
    ) -> Dict:
        """运行优化版回测 - 带止损止盈和ADX过滤"""
        from backtests.backtest_engine import BacktestTrade

        print(f"\n{'='*80}")
        print(f"运行优化策略回测")
        print(f"{'='*80}")
        print(f"止损: {STOP_LOSS_PCT*100}% | 止盈: {TAKE_PROFIT_PCT*100}% | ADX过滤: >{MIN_ADX}")
        print(f"回测期间: {start_date} - {end_date}")
        print(f"股票: {codes}")

        # 获取数据
        stock_data = self._fetch_data_parallel(codes, days=500)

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

        # 策略指标
        short_ma, long_ma = 5, 20

        for i, date in enumerate(sorted_dates):
            date_key = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)[:10]

            for code, df in stock_data.items():
                if date_key not in stock_date_to_idx[code]:
                    continue
                date_match = stock_date_to_idx[code][date_key]

                # 获取历史数据用于信号生成
                df_hist = df[df.index < date]
                if len(df_hist) < long_ma + 1:
                    continue

                # === 检查止损/止盈（持仓管理）===
                if code in positions:
                    current_price = df.loc[date_match, 'close']

                    # 更新最高价
                    if code not in self.high_prices:
                        self.high_prices[code] = current_price
                    else:
                        self.high_prices[code] = max(self.high_prices[code], current_price)

                    entry_price = self.entry_prices[code]

                    # 检查止损
                    stop_price = entry_price * (1 - self.stop_loss_pct)
                    if current_price <= stop_price:
                        # 触发止损
                        pos = positions[code]
                        shares = pos['shares']
                        revenue = shares * current_price * (1 - self.commission_rate - self.stamp_tax)
                        buy_cost = entry_price * shares * (1 + self.commission_rate + self.stamp_tax)
                        pnl = revenue - buy_cost
                        cash += revenue
                        trades_list.append(BacktestTrade(
                            date=date.strftime('%Y-%m-%d'),
                            action='SELL',
                            code=code,
                            price=current_price,
                            shares=shares,
                            pnl=pnl
                        ))
                        del positions[code]
                        del self.entry_prices[code]
                        del self.high_prices[code]
                        continue

                    # 检查止盈
                    profit_price = entry_price * (1 + self.take_profit_pct)
                    if current_price >= profit_price:
                        # 触发止盈
                        pos = positions[code]
                        shares = pos['shares']
                        revenue = shares * current_price * (1 - self.commission_rate - self.stamp_tax)
                        buy_cost = entry_price * shares * (1 + self.commission_rate + self.stamp_tax)
                        pnl = revenue - buy_cost
                        cash += revenue
                        trades_list.append(BacktestTrade(
                            date=date.strftime('%Y-%m-%d'),
                            action='SELL',
                            code=code,
                            price=current_price,
                            shares=shares,
                            pnl=pnl
                        ))
                        del positions[code]
                        del self.entry_prices[code]
                        del self.high_prices[code]
                        continue

                # === 信号生成 ===
                # 计算ADX
                adx = self.compute_adx(df_hist)

                # ADX过滤：只在ADX>25时买入
                if code not in positions and adx > self.min_adx:
                    close = df_hist['close']
                    ma5 = close.rolling(short_ma).mean()
                    ma20 = close.rolling(long_ma).mean()

                    if len(ma5) >= 2 and len(ma20) >= 2:
                        ma5_prev = ma5.iloc[-2]
                        ma20_prev = ma20.iloc[-2]
                        ma5_curr = ma5.iloc[-1]
                        ma20_curr = ma20.iloc[-1]

                        # 金叉信号
                        if ma5_prev <= ma20_prev and ma5_curr > ma20_curr:
                            price = df.loc[date_match, 'close']
                            shares = int(cash / price / 100) * 100
                            if shares > 0:
                                cost = shares * price * (1 + self.commission_rate + self.stamp_tax)
                                if cost <= cash:
                                    positions[code] = {'shares': shares, 'avg_price': price}
                                    cash -= cost
                                    self.entry_prices[code] = price
                                    self.high_prices[code] = price
                                    trades_list.append(BacktestTrade(
                                        date=date.strftime('%Y-%m-%d'),
                                        action='BUY',
                                        code=code,
                                        price=price,
                                        shares=shares,
                                        pnl=0.0
                                    ))

                # === 死叉卖出 ===
                elif code in positions:
                    close = df_hist['close']
                    ma5 = close.rolling(short_ma).mean()
                    ma20 = close.rolling(long_ma).mean()

                    if len(ma5) >= 2 and len(ma20) >= 2:
                        ma5_prev = ma5.iloc[-2]
                        ma20_prev = ma20.iloc[-2]
                        ma5_curr = ma5.iloc[-1]
                        ma20_curr = ma20.iloc[-1]

                        # 死叉信号
                        if ma5_prev >= ma20_prev and ma5_curr < ma20_curr:
                            pos = positions[code]
                            shares = pos['shares']
                            price = df.loc[date_match, 'close']
                            revenue = shares * price * (1 - self.commission_rate - self.stamp_tax)
                            entry_price = self.entry_prices[code]
                            buy_cost = entry_price * shares * (1 + self.commission_rate + self.stamp_tax)
                            pnl = revenue - buy_cost
                            cash += revenue
                            trades_list.append(BacktestTrade(
                                date=date.strftime('%Y-%m-%d'),
                                action='SELL',
                                code=code,
                                price=price,
                                shares=shares,
                                pnl=pnl
                            ))
                            del positions[code]
                            if code in self.entry_prices:
                                del self.entry_prices[code]
                            if code in self.high_prices:
                                del self.high_prices[code]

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
        return self._compute_metrics_v2(
            strategy_name, portfolio_values, trades_list
        )

    def _compute_metrics_v2(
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
        closed_trades = [t for t in trades_list if t.action == 'SELL']
        if closed_trades:
            wins = sum(1 for t in closed_trades if t.pnl > 0)
            win_rate = (wins / len(closed_trades)) * 100
        else:
            win_rate = 0.0

        final_value = values.iloc[-1]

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
            'params': {
                'stop_loss': STOP_LOSS_PCT,
                'take_profit': TAKE_PROFIT_PCT,
                'min_adx': MIN_ADX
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
            'final_value': 0.0
        }


def generate_html_report(result: Dict, stock_info: Dict, output_path: str):
    """生成HTML报告"""
    trades = result.get('trades', [])
    portfolio_values = result.get('portfolio_values', [])

    # 获取股票信息
    stock_tags = ''.join(
        f'<span class="stock-tag">{code} {info["name"]}<br><small style="color:#6b7280">ADX:{info["adx"]}</small></span>'
        for code, info in stock_info.items()
    )

    stock_rows = ''.join(
        f'<tr><td>{code}</td><td>{info["name"]}</td><td>{info.get("adx", "N/A")}</td></tr>'
        for code, info in stock_info.items()
    )

    trade_rows = ''.join(
        f'<tr><td>{t["date"]}</td><td class="trade-{"buy" if t["action"] == "BUY" else "sell"}">{t["action"]}</td>'
        f'<td>{t["code"]}</td><td>¥{t["price"]:.2f}</td><td>{t["shares"]}</td>'
        f'<td class="{"positive" if t["pnl"] > 0 else "negative" if t["pnl"] < 0 else ""}">'
        f'{f"¥{t["pnl"]:,.2f}" if t["pnl"] != 0 else "-"}</td></tr>'
        for t in trades[:50]
    )

    # 收益评估
    total_return = result['total_return']
    max_drawdown = result['max_drawdown']
    sharpe = result['sharpe_ratio']
    win_rate = result['win_rate']

    profit评估 = '盈利' if total_return > 0 else '亏损'
    profit_class = 'badge-success' if total_return > 0 else 'badge-danger'

    risk_level = '低' if max_drawdown < 10 else '中' if max_drawdown < 20 else '高'
    risk_class = 'badge-success' if max_drawdown < 10 else 'badge-warning' if max_drawdown < 20 else 'badge-danger'

    risk_adj = '优秀' if sharpe >= 1 else '良好' if sharpe >= 0.5 else '一般'
    risk_adj_class = 'badge-success' if sharpe >= 1 else 'badge-warning' if sharpe >= 0.5 else 'badge-danger'

    overall = '可实盘' if win_rate >= 50 and total_return > 0 else '观察' if win_rate >= 40 else '需优化'
    overall_class = 'badge-success' if win_rate >= 50 and total_return > 0 else 'badge-warning' if win_rate >= 40 else 'badge-danger'

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>强趋势股票模拟盘验证报告 - {datetime.now().strftime('%Y%m%d')}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f5f7fa; color: #1a1a2e; }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
        .header {{ background: linear-gradient(135deg, #059669 0%, #10b981 100%); color: white; padding: 30px; border-radius: 16px; margin-bottom: 24px; box-shadow: 0 10px 40px rgba(5, 150, 105, 0.3); }}
        .header h1 {{ font-size: 28px; margin-bottom: 8px; }}
        .header p {{ opacity: 0.9; font-size: 14px; }}
        .card {{ background: white; border-radius: 12px; padding: 24px; margin-bottom: 20px; box-shadow: 0 2px 12px rgba(0,0,0,0.08); }}
        .card-title {{ font-size: 18px; font-weight: 600; color: #1a1a2e; margin-bottom: 20px; padding-bottom: 12px; border-bottom: 2px solid #f0f0f0; }}
        .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; }}
        .metric-card {{ background: #f8f9fa; border-radius: 10px; padding: 20px; text-align: center; }}
        .metric-label {{ font-size: 13px; color: #6b7280; margin-bottom: 8px; }}
        .metric-value {{ font-size: 24px; font-weight: 700; }}
        .metric-value.positive {{ color: #10b981; }}
        .metric-value.negative {{ color: #ef4444; }}
        .metric-value.neutral {{ color: #6b7280; }}
        .positive {{ color: #10b981; }}
        .negative {{ color: #ef4444; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 16px; }}
        th, td {{ padding: 12px 16px; text-align: left; border-bottom: 1px solid #f0f0f0; }}
        th {{ background: #f8f9fa; font-weight: 600; color: #374151; font-size: 13px; }}
        td {{ font-size: 14px; }}
        .stock-tag {{ display: inline-block; background: #d1fae5; color: #065f46; padding: 6px 12px; border-radius: 20px; margin: 4px; font-size: 13px; }}
        .trade-buy {{ color: #10b981; font-weight: 600; }}
        .trade-sell {{ color: #ef4444; font-weight: 600; }}
        .badge {{ display: inline-block; padding: 4px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; }}
        .badge-success {{ background: #d1fae5; color: #065f46; }}
        .badge-danger {{ background: #fee2e2; color: #991b1b; }}
        .badge-warning {{ background: #fef3c7; color: #92400e; }}
        .params-box {{ background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; padding: 16px; margin-bottom: 20px; }}
        .params-box h4 {{ color: #166534; margin-bottom: 8px; }}
        .param-item {{ display: inline-block; background: #dcfce7; color: #166534; padding: 4px 12px; border-radius: 16px; margin: 4px; font-size: 13px; }}
        .comparison-table {{ margin-top: 20px; }}
        .comparison-table th {{ background: #fef3c7; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>强趋势股票模拟盘验证报告</h1>
            <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 回测期间: {START_DATE} - {END_DATE}</p>
        </div>

        <div class="params-box">
            <h4>优化策略参数</h4>
            <span class="param-item">止损: {STOP_LOSS_PCT*100}%</span>
            <span class="param-item">止盈: {TAKE_PROFIT_PCT*100}%</span>
            <span class="param-item">ADX过滤: >{MIN_ADX}</span>
            <span class="param-item">初始资金: ¥{INITIAL_CASH:,.0f}</span>
        </div>

        <div class="card">
            <div class="card-title">强趋势股票池 (ADX > 25)</div>
            <div style="margin-bottom: 16px;">
                {stock_tags}
            </div>
            <table>
                <thead>
                    <tr><th>代码</th><th>名称</th><th>ADX</th></tr>
                </thead>
                <tbody>
                    {stock_rows}
                </tbody>
            </table>
        </div>

        <div class="card">
            <div class="card-title">核心绩效指标</div>
            <div class="metrics-grid">
                <div class="metric-card">
                    <div class="metric-label">总收益率</div>
                    <div class="metric-value {'positive' if total_return >= 0 else 'negative'}">{total_return:.2f}%</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">年化收益率</div>
                    <div class="metric-value {'positive' if result['annual_return'] >= 0 else 'negative'}">{result['annual_return']:.2f}%</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">最大回撤</div>
                    <div class="metric-value negative">{max_drawdown:.2f}%</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">夏普比率</div>
                    <div class="metric-value {'positive' if sharpe >= 1 else 'neutral'}">{sharpe:.2f}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">索提诺比率</div>
                    <div class="metric-value {'positive' if result['sortino_ratio'] >= 1 else 'neutral'}">{result['sortino_ratio']:.2f}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">卡尔玛比率</div>
                    <div class="metric-value {'positive' if result['calmar_ratio'] >= 1 else 'neutral'}">{result['calmar_ratio']:.2f}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">胜率</div>
                    <div class="metric-value neutral">{win_rate:.2f}%</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">交易次数</div>
                    <div class="metric-value neutral">{result['trade_count']} 笔</div>
                </div>
            </div>
        </div>

        <div class="card">
            <div class="card-title">账户信息</div>
            <table>
                <tr>
                    <th>初始资金</th>
                    <td>¥{result['initial_cash']:,.2f}</td>
                    <th>最终价值</th>
                    <td class="{'positive' if result['final_value'] >= result['initial_cash'] else 'negative'}">¥{result['final_value']:,.2f}</td>
                </tr>
                <tr>
                    <th>总收益</th>
                    <td class="{'positive' if (result['final_value'] - result['initial_cash']) >= 0 else 'negative'}">¥{result['final_value'] - result['initial_cash']:,.2f}</td>
                    <th>波动率</th>
                    <td>{result['volatility']:.2f}%</td>
                </tr>
            </table>
        </div>

        <div class="card">
            <div class="card-title">交易记录 (共 {len(trades)} 笔)</div>
            <table>
                <thead>
                    <tr><th>日期</th><th>方向</th><th>代码</th><th>价格</th><th>数量</th><th>盈亏</th></tr>
                </thead>
                <tbody>
                    {trade_rows}
                </tbody>
            </table>
            {f'<p style="color:#6b7280;margin-top:12px">还有 {len(trades)-50} 笔交易...</p>' if len(trades) > 50 else ''}
        </div>

        <div class="card">
            <div class="card-title">策略评估</div>
            <table>
                <tr>
                    <th>收益评估</th>
                    <td><span class="badge {profit_class}">{profit评估}</span></td>
                    <th>风险等级</th>
                    <td><span class="badge {risk_class}">{risk_level}</span></td>
                </tr>
                <tr>
                    <th>风险调整收益</th>
                    <td><span class="badge {risk_adj_class}">{risk_adj}</span></td>
                    <th>综合评价</th>
                    <td><span class="badge {overall_class}">{overall}</span></td>
                </tr>
            </table>
        </div>

        <div style="text-align:center;color:#6b7280;font-size:12px;padding:20px;">
            强趋势股票模拟盘验证 | 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
</body>
</html>"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"\nHTML报告已保存: {output_path}")


def main():
    print("\n" + "="*80)
    print("强趋势股票模拟盘验证")
    print("="*80)
    print(f"\n强趋势股票池: {list(STRONG_TREND_STOCKS.keys())}")
    print(f"优化策略: 止损{STOP_LOSS_PCT*100}% | 止盈{TAKE_PROFIT_PCT*100}% | ADX>{MIN_ADX}")

    # 创建回测引擎
    engine = OptimizedBacktestEngine(initial_cash=INITIAL_CASH)

    # 运行强趋势股票回测
    print("\n" + "="*80)
    print("第一步: 强趋势股票回测 (600519/601318/000002)")
    print("="*80)

    strong_trend_codes = list(STRONG_TREND_STOCKS.keys())
    strong_result = engine.run_optimized_backtest(
        codes=strong_trend_codes,
        strategy_name="强趋势优化策略(止损5%/止盈8%/ADX>25)"
    )

    print(f"\n强趋势股票回测结果:")
    print(f"  总收益率: {strong_result['total_return']:.2f}%")
    print(f"  年化收益率: {strong_result['annual_return']:.2f}%")
    print(f"  最大回撤: {strong_result['max_drawdown']:.2f}%")
    print(f"  夏普比率: {strong_result['sharpe_ratio']:.2f}")
    print(f"  胜率: {strong_result['win_rate']:.2f}%")
    print(f"  交易次数: {strong_result['trade_count']}")
    print(f"  最终价值: {YEN}{strong_result['final_value']:,.2f}")

    # 生成报告
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    html_path = Path(__file__).parent / 'quant_reports' / f'strong_trend_backtest_{timestamp}.html'
    json_path = Path(__file__).parent / 'quant_reports' / f'strong_trend_backtest_{timestamp}.json'

    generate_html_report(strong_result, STRONG_TREND_STOCKS, str(html_path))

    # 保存JSON
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(strong_result, f, ensure_ascii=False, indent=2)
    print(f"JSON数据已保存: {json_path}")

    # 对比之前亏损的股票
    print("\n" + "="*80)
    print("第二步: 对比之前亏损的股票")
    print("="*80)

    losing_codes = list(LOSING_STOCKS.keys())
    losing_result = engine.run_optimized_backtest(
        codes=losing_codes,
        strategy_name="亏损股票优化策略"
    )

    print(f"\n之前亏损股票回测结果:")
    print(f"  总收益率: {losing_result['total_return']:.2f}%")
    print(f"  年化收益率: {losing_result['annual_return']:.2f}%")
    print(f"  最大回撤: {losing_result['max_drawdown']:.2f}%")
    print(f"  夏普比率: {losing_result['sharpe_ratio']:.2f}")
    print(f"  胜率: {losing_result['win_rate']:.2f}%")
    print(f"  交易次数: {losing_result['trade_count']}")

    # 对比总结
    print("\n" + "="*80)
    print("第三步: 对比分析")
    print("="*80)

    print(f"\n{'指标':<20} {'强趋势股票':>15} {'亏损股票':>15} {'差异':>15}")
    print("-" * 65)
    print(f"{'总收益率':<20} {strong_result['total_return']:>14.2f}% {losing_result['total_return']:>14.2f}% {strong_result['total_return'] - losing_result['total_return']:>+14.2f}%")
    print(f"{'年化收益率':<20} {strong_result['annual_return']:>14.2f}% {losing_result['annual_return']:>14.2f}% {strong_result['annual_return'] - losing_result['annual_return']:>+14.2f}%")
    print(f"{'最大回撤':<20} {strong_result['max_drawdown']:>14.2f}% {losing_result['max_drawdown']:>14.2f}% {strong_result['max_drawdown'] - losing_result['max_drawdown']:>+14.2f}%")
    print(f"{'夏普比率':<20} {strong_result['sharpe_ratio']:>15.2f} {losing_result['sharpe_ratio']:>15.2f} {strong_result['sharpe_ratio'] - losing_result['sharpe_ratio']:>+15.2f}")
    print(f"{'胜率':<20} {strong_result['win_rate']:>14.2f}% {losing_result['win_rate']:>14.2f}% {strong_result['win_rate'] - losing_result['win_rate']:>+14.2f}%")
    print(f"{'交易次数':<20} {strong_result['trade_count']:>15} {losing_result['trade_count']:>15} {strong_result['trade_count'] - losing_result['trade_count']:>+15}")

    # 验证结论
    print("\n" + "="*80)
    print("验证结论")
    print("="*80)

    if strong_result['total_return'] > losing_result['total_return']:
        print(f"\n[OK] 优化策略在强趋势股票上的表现优于亏损股票")
        print(f"  强趋势股票收益率: {strong_result['total_return']:.2f}%")
        print(f"  亏损股票收益率: {losing_result['total_return']:.2f}%")
        improvement = strong_result['total_return'] - losing_result['total_return']
        print(f"  提升: {improvement:.2f}%")
    else:
        print(f"\n[FAIL] 优化策略在强趋势股票上的表现未优于亏损股票")

    if strong_result['win_rate'] > 50:
        print(f"\n[OK] 强趋势股票胜率: {strong_result['win_rate']:.2f}% (>50%)")
    else:
        print(f"\n[FAIL] 强趋势股票胜率: {strong_result['win_rate']:.2f}% (<50%)")

    if strong_result['max_drawdown'] < 20:
        print(f"[OK] 最大回撤控制在: {strong_result['max_drawdown']:.2f}% (<20%)")
    else:
        print(f"[FAIL] 最大回撤过大: {strong_result['max_drawdown']:.2f}% (>20%)")

    print(f"\n报告已保存:")
    print(f"  HTML报告: {html_path}")
    print(f"  JSON数据: {json_path}")

    print("\n" + "="*80)
    print("强趋势股票模拟盘验证完成!")
    print("="*80)

    return strong_result, losing_result


if __name__ == '__main__':
    strong_result, losing_result = main()