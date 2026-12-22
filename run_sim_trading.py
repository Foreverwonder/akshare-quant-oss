# -*- coding: utf-8 -*-
"""
量化系统模拟盘实操
任务:
1. 使用enhanced_stock_selector选股
2. 运行完整回测流程
3. 生成回测报告
4. 输出模拟盘验证结果
5. 保存回测截图或HTML报告到项目目录
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json
from datetime import datetime
from typing import List, Dict

import pandas as pd
import numpy as np

from stock_selectors.enhanced_stock_selector import EnhancedStockSelector, StockScore
from backtests.backtest_engine import BacktestEngine, OptimizedBacktestEngine
from strategy_framework import (
    TrendFollowingStrategy, MultiFactorStrategy,
    calculate_sortino_ratio, calculate_calmar_ratio,
    calculate_volatility, calculate_risk_metrics,
    calculate_monthly_returns, calculate_annual_returns
)
from data.akshare_data import fetch_historical_data, fetch_stock_names


# 指定选股列表
TARGET_STOCKS = [
    '600519',  # 贵州茅台
    '600036',  # 招商银行
    '000858',  # 五粮液
    '510300',  # 沪深300ETF
    '159919',  # 沪深300ETF
]

# 回测参数
INITIAL_CASH = 1000000.0  # 初始资金100万
START_DATE = '20240101'
END_DATE = '20260325'
BENCHMARK = '000001'  # 上证指数
YEN = ''


def load_stock_names(codes: List[str]) -> Dict[str, str]:
    """获取股票名称"""
    names = fetch_stock_names(codes)
    default_names = {
        '600519': '贵州茅台',
        '600036': '招商银行',
        '000858': '五粮液',
        '510300': '沪深300ETF',
        '159919': '深沪深300ETF',
    }
    for code in codes:
        if code not in names:
            names[code] = default_names.get(code, code)
    return names


def run_stock_selection(codes: List[str]) -> List[StockScore]:
    """运行选股"""
    print("\n" + "="*80)
    print("第一步: 使用enhanced_stock_selector选股")
    print("="*80)

    names = load_stock_names(codes)
    selector = EnhancedStockSelector(top_n=len(codes))
    results = []

    print(f"\n候选股票: {len(codes)} 只")
    print("-" * 80)

    for code in codes:
        name = names.get(code, code)
        print(f"\n正在评分: {code} {name}")

        df = fetch_historical_data(code, days=100)
        if df is None or len(df) < 60:
            print(f"  数据不足，跳过")
            continue

        score = selector.score_single_stock(code, df)
        if score:
            score.name = name
            results.append(score)
            print(f"  综合评分: {score.combined_score:.2f}")
            print(f"     趋势:{score.trend_score:.2f} 成交量:{score.volume_score:.2f} "
                  f"动量:{score.momentum_score:.2f} 波动:{score.volatility_score:.2f}")
        else:
            print(f"  评分失败")

    results.sort(key=lambda x: x.combined_score, reverse=True)

    print("\n" + "-" * 80)
    print("选股结果 (按综合评分排序):")
    print("-" * 80)
    print(f"{'代码':<8} {'名称':<12} {'趋势':>8} {'成交量':>8} {'动量':>8} {'波动':>8} {'综合':>8}")
    print("-" * 80)
    for s in results:
        print(f"{s.code:<8} {s.name:<12} "
              f"{s.trend_score:>8.2f} {s.volume_score:>8.2f} "
              f"{s.momentum_score:>8.2f} {s.volatility_score:>8.2f} "
              f"{s.combined_score:>8.2f}")
    print("-" * 80)
    print(f"通过筛选: {len(results)} 只")

    return results


def run_backtest(codes: List[str]) -> Dict:
    """运行回测"""
    print("\n" + "="*80)
    print("第二步: 运行完整回测流程")
    print("="*80)

    print(f"\n回测参数:")
    print(f"  初始资金: {YEN}{INITIAL_CASH:,.2f}")
    print(f"  开始日期: {START_DATE}")
    print(f"  结束日期: {END_DATE}")
    print(f"  股票数量: {len(codes)}")
    print(f"  基准: 上证指数")

    engine = BacktestEngine(initial_cash=INITIAL_CASH)
    strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)
    strategy.name = "MA金叉死叉策略"

    print(f"\n使用策略: {strategy.name}")

    print("\n回测进行中...")
    result = engine.run_backtest(
        strategy=strategy,
        codes=codes,
        start_date=START_DATE,
        end_date=END_DATE,
        benchmark_code=BENCHMARK
    )

    print(f"\n回测完成!")
    return result


def print_backtest_report(result) -> str:
    """打印并生成回测报告"""
    print("\n" + "="*80)
    print("第三步: 回测报告")
    print("="*80)

    print(f"\n策略名称: {result.strategy_name}")
    print("-" * 60)
    print(f"{'指标':<20} {'数值':>15}")
    print("-" * 60)
    print(f"{'总收益率':.<20} {result.total_return:>14.2f}%")
    print(f"{'年化收益率':.<20} {result.annual_return:>14.2f}%")
    print(f"{'最大回撤':.<20} {result.max_drawdown:>14.2f}%")
    print(f"{'夏普比率':.<20} {result.sharpe_ratio:>15.2f}")
    print(f"{'索提诺比率':.<20} {result.sortino_ratio:>15.2f}")
    print(f"{'卡尔玛比率':.<20} {result.calmar_ratio:>15.2f}")
    print(f"{'波动率':.<20} {result.volatility:>14.2f}%")
    print(f"{'胜率':.<20} {result.win_rate:>14.2f}%")
    print(f"{'交易次数':.<20} {result.trade_count:>15}")
    print(f"{'初始资金':.<20} {YEN}{result.initial_cash:>14,.2f}")
    print(f"{'最终价值':.<20} {YEN}{result.final_value:>14,.2f}")
    print("-" * 60)

    if result.trades:
        print(f"\n交易记录 (共 {len(result.trades)} 笔):")
        print("-" * 80)
        print(f"{'日期':<12} {'方向':<6} {'代码':<10} {'价格':>10} {'数量':>8} {'盈亏':>12}")
        print("-" * 80)
        for t in result.trades[:20]:
            pnl_str = f"{YEN}{t.pnl:,.2f}" if t.pnl != 0 else "-"
            print(f"{t.date:<12} {t.action:<6} {t.code:<10} "
                  f"{t.price:>10.2f} {t.shares:>8} {pnl_str:>12}")
        if len(result.trades) > 20:
            print(f"... 还有 {len(result.trades) - 20} 笔交易")
        print("-" * 80)

    print("\n收益分析:")
    print("-" * 60)

    if result.monthly_returns:
        print("月度收益 (前6个月):")
        for m in result.monthly_returns[:6]:
            ret = m.get('return', 0) * 100
            cls = "+" if ret >= 0 else "-"
            print(f"  {m.get('month', 'N/A')}: {ret:>7.2f}% {cls}")

    print("\n风险评估:")
    print("-" * 60)
    if result.risk_metrics:
        rm = result.risk_metrics
        print(f"  VaR (95%): {rm.var_95*100:.2f}%")
        print(f"  CVaR: {rm.cvar_95*100:.2f}%")
        print(f"  最大连续亏损次数: {rm.max_consecutive_loss}")

    return f"""## 回测报告

### 策略: {result.strategy_name}
### 回测期间: {START_DATE} - {END_DATE}

### 核心指标
| 指标 | 数值 |
|------|------|
| 总收益率 | {result.total_return:.2f}% |
| 年化收益率 | {result.annual_return:.2f}% |
| 最大回撤 | {result.max_drawdown:.2f}% |
| 夏普比率 | {result.sharpe_ratio:.2f} |
| 索提诺比率 | {result.sortino_ratio:.2f} |
| 卡尔玛比率 | {result.calmar_ratio:.2f} |
| 波动率 | {result.volatility:.2f}% |
| 胜率 | {result.win_rate:.2f}% |
| 交易次数 | {result.trade_count} |
| 初始资金 | {YEN}{result.initial_cash:,.2f} |
| 最终价值 | {YEN}{result.final_value:,.2f} |

### 交易记录
共 {len(result.trades)} 笔交易
"""


def generate_html_report(result, stocks: List[StockScore], output_path: str):
    """生成HTML报告"""
    print("\n" + "="*80)
    print("第四步: 生成HTML报告")
    print("="*80)

    portfolio_values = result.portfolio_values or []
    benchmark_values = result.benchmark_values or []
    trades = result.trades or []

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>量化系统模拟盘实操报告 - {datetime.now().strftime('%Y%m%d')}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f5f7fa; color: #1a1a2e; }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; border-radius: 16px; margin-bottom: 24px; box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3); }}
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
        .stock-tag {{ display: inline-block; background: #e0e7ff; color: #4338ca; padding: 6px 12px; border-radius: 20px; margin: 4px; font-size: 13px; }}
        .trade-buy {{ color: #10b981; font-weight: 600; }}
        .trade-sell {{ color: #ef4444; font-weight: 600; }}
        .chart-container {{ height: 300px; margin: 20px 0; }}
        .info-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }}
        .info-item {{ background: #f8f9fa; padding: 12px; border-radius: 8px; }}
        .info-label {{ font-size: 12px; color: #6b7280; }}
        .info-value {{ font-size: 16px; font-weight: 600; margin-top: 4px; }}
        .badge {{ display: inline-block; padding: 4px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; }}
        .badge-success {{ background: #d1fae5; color: #065f46; }}
        .badge-danger {{ background: #fee2e2; color: #991b1b; }}
        .badge-warning {{ background: #fef3c7; color: #92400e; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>量化系统模拟盘实操报告</h1>
            <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 回测期间: {START_DATE} - {END_DATE}</p>
        </div>

        <div class="card">
            <div class="card-title">选股结果 (enhanced_stock_selector)</div>
            <div style="margin-bottom: 16px;">
                {''.join(f'<span class="stock-tag">{s.code} {s.name}<br><small style="color:#6b7280">评分:{s.combined_score:.1f}</small></span>' for s in stocks)}
            </div>
            <table>
                <thead>
                    <tr><th>代码</th><th>名称</th><th>趋势</th><th>成交量</th><th>动量</th><th>波动</th><th>综合</th></tr>
                </thead>
                <tbody>
                    {''.join(f'<tr><td>{s.code}</td><td>{s.name}</td><td>{s.trend_score:.1f}</td><td>{s.volume_score:.1f}</td><td>{s.momentum_score:.1f}</td><td>{s.volatility_score:.1f}</td><td><strong>{s.combined_score:.1f}</strong></td></tr>' for s in stocks)}
                </tbody>
            </table>
        </div>

        <div class="card">
            <div class="card-title">核心绩效指标</div>
            <div class="metrics-grid">
                <div class="metric-card">
                    <div class="metric-label">总收益率</div>
                    <div class="metric-value {'positive' if result.total_return >= 0 else 'negative'}">{result.total_return:.2f}%</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">年化收益率</div>
                    <div class="metric-value {'positive' if result.annual_return >= 0 else 'negative'}">{result.annual_return:.2f}%</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">最大回撤</div>
                    <div class="metric-value negative">{result.max_drawdown:.2f}%</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">夏普比率</div>
                    <div class="metric-value {'positive' if result.sharpe_ratio >= 1 else 'neutral'}">{result.sharpe_ratio:.2f}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">索提诺比率</div>
                    <div class="metric-value {'positive' if result.sortino_ratio >= 1 else 'neutral'}">{result.sortino_ratio:.2f}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">卡尔玛比率</div>
                    <div class="metric-value {'positive' if result.calmar_ratio >= 1 else 'neutral'}">{result.calmar_ratio:.2f}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">波动率</div>
                    <div class="metric-value neutral">{result.volatility:.2f}%</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">胜率</div>
                    <div class="metric-value neutral">{result.win_rate:.2f}%</div>
                </div>
            </div>
        </div>

        <div class="card">
            <div class="card-title">账户信息</div>
            <div class="info-grid">
                <div class="info-item">
                    <div class="info-label">初始资金</div>
                    <div class="info-value">{YEN}{result.initial_cash:,.2f}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">最终价值</div>
                    <div class="info-value {'positive' if result.final_value >= result.initial_cash else 'negative'}">{YEN}{result.final_value:,.2f}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">总收益</div>
                    <div class="info-value {'positive' if (result.final_value - result.initial_cash) >= 0 else 'negative'}">{YEN}{result.final_value - result.initial_cash:,.2f}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">交易次数</div>
                    <div class="info-value">{result.trade_count} 笔</div>
                </div>
            </div>
        </div>

        <div class="card">
            <div class="card-title">交易记录 (共 {len(trades)} 笔)</div>
            <table>
                <thead>
                    <tr><th>日期</th><th>方向</th><th>代码</th><th>价格</th><th>数量</th><th>盈亏</th></tr>
                </thead>
                <tbody>
                    {''.join(f'<tr><td>{t.date}</td><td class="trade-{"buy" if t.action == "BUY" else "sell"}">{t.action}</td><td>{t.code}</td><td>{YEN}{t.price:.2f}</td><td>{t.shares}</td><td class="{"positive" if t.pnl > 0 else "negative" if t.pnl < 0 else ""}">{f"{YEN}{t.pnl:,.2f}" if t.pnl != 0 else "-"}</td></tr>' for t in trades[:50])}
                </tbody>
            </table>
            {f'<p style="color:#6b7280;margin-top:12px">还有 {len(trades)-50} 笔交易...</p>' if len(trades) > 50 else ''}
        </div>

        <div class="card">
            <div class="card-title">模拟盘验证结果</div>
            <div class="info-grid">
                <div class="info-item">
                    <div class="info-label">策略评估</div>
                    <div class="info-value">
                        <span class="badge {'badge-success' if result.total_return > 0 else 'badge-danger'}">
                            {'盈利' if result.total_return > 0 else '亏损'}
                        </span>
                    </div>
                </div>
                <div class="info-item">
                    <div class="info-label">风险等级</div>
                    <div class="info-value">
                        <span class="badge {'badge-success' if result.max_drawdown < 10 else 'badge-warning' if result.max_drawdown < 20 else 'badge-danger'}">
                            {'低' if result.max_drawdown < 10 else '中' if result.max_drawdown < 20 else '高'}
                        </span>
                    </div>
                </div>
                <div class="info-item">
                    <div class="info-label">风险调整收益</div>
                    <div class="info-value">
                        <span class="badge {'badge-success' if result.sharpe_ratio >= 1 else 'badge-warning' if result.sharpe_ratio >= 0.5 else 'badge-danger'}">
                            {'优秀' if result.sharpe_ratio >= 1 else '良好' if result.sharpe_ratio >= 0.5 else '一般'}
                        </span>
                    </div>
                </div>
                <div class="info-item">
                    <div class="info-label">综合评价</div>
                    <div class="info-value">
                        <span class="badge {'badge-success' if result.win_rate >= 50 and result.total_return > 0 else 'badge-warning' if result.win_rate >= 40 else 'badge-danger'}">
                            {'可实盘' if result.win_rate >= 50 and result.total_return > 0 else '观察' if result.win_rate >= 40 else '需优化'}
                        </span>
                    </div>
                </div>
            </div>
        </div>

        <div style="text-align:center;color:#6b7280;font-size:12px;padding:20px;">
            量化系统模拟盘实操 | 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
</body>
</html>"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    print(f"\nHTML报告已保存: {output_path}")
    return output_path


def save_backtest_json(result, stocks: List[StockScore], output_path: str):
    """保存回测结果JSON"""
    data = {
        'backtest_result': result.to_dict(),
        'selected_stocks': [s.to_dict() for s in stocks],
        'params': {
            'initial_cash': INITIAL_CASH,
            'start_date': START_DATE,
            'end_date': END_DATE,
            'stocks': TARGET_STOCKS
        },
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"JSON数据已保存: {output_path}")


def main():
    """主函数"""
    print("\n" + "="*80)
    print("量化系统模拟盘实操")
    print("="*80)
    print(f"\n目标股票: {TARGET_STOCKS}")
    print(f"初始资金: {YEN}{INITIAL_CASH:,.2f}")
    print(f"回测期间: {START_DATE} - {END_DATE}")

    # Step 1: 选股
    stocks = run_stock_selection(TARGET_STOCKS)

    if not stocks:
        print("\n没有通过筛选的股票!")
        return

    backtest_codes = [s.code for s in stocks]

    # Step 2: 回测
    result = run_backtest(backtest_codes)

    # Step 3: 生成报告
    report_md = print_backtest_report(result)

    # Step 4: 生成HTML报告
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    html_path = Path(__file__).parent / 'quant_reports' / f'sim_trading_report_{timestamp}.html'
    json_path = Path(__file__).parent / 'quant_reports' / f'sim_trading_data_{timestamp}.json'

    html_path = generate_html_report(result, stocks, str(html_path))
    save_backtest_json(result, stocks, str(json_path))

    # Step 5: 模拟盘验证结果
    print("\n" + "="*80)
    print("第五步: 模拟盘验证结果")
    print("="*80)

    profit = result.final_value - result.initial_cash
    roi = result.total_return

    print(f"\n收益总结:")
    print(f"  总收益: {YEN}{profit:,.2f} ({'+' if profit >= 0 else ''}{roi:.2f}%)")

    print(f"\n风险评估:")
    print(f"  最大回撤: {result.max_drawdown:.2f}%")
    print(f"  波动率: {result.volatility:.2f}%")

    print(f"\n风险调整收益:")
    print(f"  夏普比率: {result.sharpe_ratio:.2f} ({'优秀' if result.sharpe_ratio >= 1 else '良好' if result.sharpe_ratio >= 0.5 else '一般'})")
    print(f"  索提诺比率: {result.sortino_ratio:.2f}")
    print(f"  卡尔玛比率: {result.calmar_ratio:.2f}")

    print(f"\n综合评价:")
    if result.win_rate >= 50 and result.total_return > 0:
        status = "可考虑实盘"
    elif result.win_rate >= 40:
        status = "继续观察优化"
    else:
        status = "需要策略优化"
    print(f"  {status}")

    print(f"\n报告已保存:")
    print(f"  HTML报告: {html_path}")
    print(f"  JSON数据: {json_path}")

    print("\n" + "="*80)
    print("模拟盘实操完成!")
    print("="*80)

    return result, stocks


if __name__ == '__main__':
    result, stocks = main()