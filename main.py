#!/usr/bin/env python3
"""
量化交易系统 - 主程序入口
用法: python main.py <command>

Commands:
    all       - 运行全部模块（选股+回测+信号+报告）
    select    - 选股
    backtest  - 回测（串行）
    pbacktest - 回测（并行，Phase 4优化）
    signal    - 信号监测
    report    - 生成报告
    bench     - 性能基准测试
    status    - 实盘状态（查看真实持仓和盈亏）
    fundamental - 基本面分析选股
    recommend - 综合推荐（基本面+技术面）
"""

import sys
import argparse
import os
import io
import json
from datetime import datetime
from typing import List, Dict

# Fix Windows GBK console encoding for emoji output
if sys.platform == 'win32':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stock_selectors.stock_selector import StockSelector
from backtests.backtest_engine import BacktestEngine
from backtests.parallel_backtest_engine import ParallelBacktestEngine, BatchParallelProcessor
from signals.signal_monitor import SignalMonitor
from data.akshare_data import get_index_components
from strategy_framework import TrendFollowingStrategy, MultiFactorStrategy
from phase5_report import OptimizationReportGenerator, OptimizationReportConfig


def print_banner():
    print("=" * 60)
    print("   量化交易系统 - 终极版")
    print("   Quant Trading System - Ultimate Edition")
    print("=" * 60)
    print()


def run_select(n: int = 10):
    """选股"""
    print("\n" + "=" * 50)
    print("[实时选股]")
    print("=" * 50)

    selector = StockSelector(top_n=50)

    print(f"\n候选股票数: 50")
    print("正在获取实时数据...\n")

    # 趋势选股
    trend_stocks = selector.select_by_trend()
    print(f"📈 趋势选股 (均线多头): {len(trend_stocks)} 只")
    for i, s in enumerate(trend_stocks[:5], 1):
        print(f"  {i}. {s['code']} - {s['name']}: 强度 {s['strength']}%")

    # 成交量选股
    volume_stocks = selector.select_by_volume()
    print(f"\n📊 成交量选股 (放量突破): {len(volume_stocks)} 只")
    for i, s in enumerate(volume_stocks[:5], 1):
        print(f"  {i}. {s['code']} - {s['name']}: 量比 {s['volume_ratio']}")

    # 动量选股
    momentum_stocks = selector.select_by_momentum()
    print(f"\n🚀 动量选股 (强势股): {len(momentum_stocks)} 只")
    for i, s in enumerate(momentum_stocks[:5], 1):
        print(f"  {i}. {s['code']} - {s['name']}: 涨幅 {s['momentum']}%")

    # TOP 10 推荐
    top = selector.get_top_stocks(method='trend', top=n)
    print(f"\n🏆 TOP {n} 推荐:")
    print("-" * 50)
    for i, s in enumerate(top, 1):
        print(f"  {i}. {s['code']} {s['name']}: 强度 {s['strength']}%")

    return top


def run_fundamental(codes: List[str] = None, top_n: int = 10):
    """基本面分析"""
    print("\n" + "=" * 50)
    print("[基本面分析]")
    print("=" * 50)

    selector = StockSelector(top_n=50)

    print(f"\n候选股票数: 50")
    print("正在获取基本面数据...\n")

    # 基本面选股
    fundamental_stocks = selector.select_by_fundamental(codes=codes, top_n=top_n)

    if not fundamental_stocks:
        print("未找到符合基本面条件的股票")
        return []

    print(f"📊 基本面选股 (Top {len(fundamental_stocks)}):")
    print("-" * 70)
    print(f"{'排名':<4} {'代码':<8} {'名称':<10} {'总分':<6} {'盈利':<6} {'成长':<6} {'估值':<6} {'风险':<6}")
    print("-" * 70)

    for s in fundamental_stocks:
        print(f"{s['rank']:<4} {s['code']:<8} {s['name']:<10} {s['total_score']:<6} "
              f"{s['profitability_score']:<6} {s['growth_score']:<6} {s['valuation_score']:<6} {s['risk_score']:<6}")

    return fundamental_stocks


def run_recommend(codes: List[str] = None, top_n: int = 10):
    """综合推荐：基本面 + 技术面"""
    print("\n" + "=" * 50)
    print("[综合推荐 - 基本面 + 技术面]")
    print("=" * 50)

    selector = StockSelector(top_n=50)

    print(f"\n候选股票数: 50")
    print("正在获取数据...\n")

    # 获取各维度选股结果
    trend_stocks = selector.select_by_trend()
    volume_stocks = selector.select_by_volume()
    momentum_stocks = selector.select_by_momentum()
    fundamental_stocks = selector.select_by_fundamental(codes=codes, top_n=top_n * 2)

    if not fundamental_stocks:
        print("基本面数据获取失败")
        return []

    # 构建评分矩阵
    stock_scores: Dict[str, Dict] = {}
    for s in fundamental_stocks:
        code = s['code']
        stock_scores[code] = {
            'code': code,
            'name': s['name'],
            'fundamental': s['total_score'],
            'trend': 0,
            'volume': 0,
            'momentum': 0,
            'combined': s['total_score'] * 0.4  # 基本面权重40%
        }

    # 添加技术面评分
    for s in trend_stocks[:20]:
        if s['code'] in stock_scores:
            stock_scores[s['code']]['trend'] = s['strength']
            stock_scores[s['code']]['combined'] += s['strength'] * 0.2  # 趋势权重20%

    for s in volume_stocks[:20]:
        if s['code'] in stock_scores:
            stock_scores[s['code']]['volume'] = s['volume_ratio']
            stock_scores[s['code']]['combined'] += min(s['volume_ratio'], 5) * 0.2  # 成交量权重20%

    for s in momentum_stocks[:20]:
        if s['code'] in stock_scores:
            stock_scores[s['code']]['momentum'] = s['momentum']
            stock_scores[s['code']]['combined'] += max(s['momentum'], 0) * 0.2  # 动量权重20%

    # 排序并输出
    ranked = sorted(stock_scores.values(), key=lambda x: x['combined'], reverse=True)[:top_n]

    print(f"🏆 综合推荐 (Top {top_n}):")
    print("-" * 90)
    print(f"{'排名':<4} {'代码':<8} {'名称':<10} {'基本面':<6} {'趋势':<6} {'量比':<6} {'动量':<6} {'综合':<6}")
    print("-" * 90)

    for i, s in enumerate(ranked, 1):
        print(f"{i:<4} {s['code']:<8} {s['name']:<10} {s['fundamental']:<6} "
              f"{s['trend']:<6} {s['volume']:<6} {s['momentum']:<6} {s['combined']:<6.2f}")

    return ranked


def run_backtest(codes: List[str] = None, days: int = 365, parallel: bool = False):
    """回测"""
    print("\n" + "=" * 50)
    print("[策略回测]")
    print("=" * 50)

    if codes is None:
        codes = get_index_components()[:10]

    print(f"\n回测标的: {len(codes)} 只")
    print(f"回测期间: 最近 {days} 天")
    print(f"候选: {codes[:5]}...")
    print(f"模式: {'并行' if parallel else '串行'}\n")

    engine = BacktestEngine(initial_cash=100000)

    # 策略1: 趋势跟踪
    print("--- 策略1: 趋势跟踪 (MA5/20) ---")
    strategy1 = TrendFollowingStrategy(5, 20)

    if parallel:
        parallel_engine = ParallelBacktestEngine(initial_cash=100000)
        result1 = parallel_engine.run_parallel_backtest(strategy1, codes, show_progress=True)
        print(f"  总收益: {result1.total_return}%")
        print(f"  年化收益: {result1.annual_return}%")
        print(f"  最大回撤: {result1.max_drawdown}%")
        print(f"  夏普比率: {result1.sharpe_ratio}")
        print(f"  交易次数: {result1.trade_count}")
        print(f"  执行时间: {result1.execution_time:.2f}s")
    else:
        result1 = engine.run_backtest(strategy1, codes)
        print(f"  总收益: {result1.total_return}%")
        print(f"  年化收益: {result1.annual_return}%")
        print(f"  最大回撤: {result1.max_drawdown}%")
        print(f"  夏普比率: {result1.sharpe_ratio}")
        print(f"  交易次数: {result1.trade_count}")

    # 策略2: 多因子
    print("\n--- 策略2: 多因子策略 ---")
    strategy2 = MultiFactorStrategy()

    if parallel:
        result2 = parallel_engine.run_parallel_backtest(strategy2, codes, show_progress=False)
        print(f"  总收益: {result2.total_return}%")
        print(f"  年化收益: {result2.annual_return}%")
        print(f"  最大回撤: {result2.max_drawdown}%")
        print(f"  夏普比率: {result2.sharpe_ratio}")
        print(f"  交易次数: {result2.trade_count}")
        print(f"  执行时间: {result2.execution_time:.2f}s")
    else:
        result2 = engine.run_backtest(strategy2, codes)
        print(f"  总收益: {result2.total_return}%")
        print(f"  年化收益: {result2.annual_return}%")
        print(f"  最大回撤: {result2.max_drawdown}%")
        print(f"  夏普比率: {result2.sharpe_ratio}")
        print(f"  交易次数: {result2.trade_count}")

    # 对比
    print("\n" + "-" * 50)
    print("[策略对比]")
    print(f"  趋势跟踪: 收益 {result1.total_return}% | 回撤 {result1.max_drawdown}% | 夏普 {result1.sharpe_ratio}")
    print(f"  多因子:    收益 {result2.total_return}% | 回撤 {result2.max_drawdown}% | 夏普 {result2.sharpe_ratio}")

    return [result1, result2]


def run_benchmark(codes: List[str] = None):
    """性能基准测试"""
    print("\n" + "=" * 50)
    print("[性能基准测试 - Phase 4 并行优化]")
    print("=" * 50)

    if codes is None:
        codes = get_index_components()[:10]

    print(f"\n测试股票: {len(codes)} 只")
    print(f"候选: {codes[:5]}...")

    strategy = TrendFollowingStrategy(5, 20)
    engine = ParallelBacktestEngine(initial_cash=100000)

    print(f"\n进程数: {engine.n_workers}")
    bench_result = engine.benchmark_comparison(codes, strategy, n_runs=2)

    return bench_result


def run_signal(watchlist: List[str] = None):
    """信号监测"""
    print("\n" + "=" * 50)
    print("[信号监测]")
    print("=" * 50)
    
    if watchlist is None:
        watchlist = get_index_components()[:20]
    
    print(f"\n监控标的: {len(watchlist)} 只")
    print("正在扫描信号...\n")
    
    monitor = SignalMonitor()
    result = monitor.watchlist_signals(watchlist)
    
    # 买入信号
    buy_signals = result['buy_signals']
    print(f"📈 买入信号: {len(buy_signals)} 个")
    if buy_signals:
        for s in buy_signals[:5]:
            print(f"  ✅ {s['code']} {s['name']} @ {s['price']} | 强度 {s['strength']}% | {s['strategy']}")
    else:
        print("  暂无买入信号")
    
    # 卖出信号
    sell_signals = result['sell_signals']
    print(f"\n📉 卖出信号: {len(sell_signals)} 个")
    if sell_signals:
        for s in sell_signals[:5]:
            print(f"  🔴 {s['code']} {s['name']} @ {s['price']} | 盈亏 {s['pnl']}%")
    else:
        print("  暂无卖出信号")
    
    print(f"\n⏰ {result['timestamp']}")
    
    return result


def run_report():
    """生成报告"""
    print("\n" + "=" * 50)
    print("[每日报告]")
    print("=" * 50)
    
    today = datetime.now().strftime('%Y-%m-%d')
    print(f"\n📅 日期: {today}")
    
    # 选股
    top = run_select(10)
    
    # 回测
    results = run_backtest()
    
    # 信号
    signals = run_signal()
    
    # 汇总
    print("\n" + "=" * 50)
    print("[系统状态]")
    print("=" * 50)
    print(f"  选股结果: {len(top)} 只推荐")
    print(f"  回测收益: {results[0].total_return if results else 0}%")
    print(f"  买入信号: {len(signals['buy_signals'])} 个")
    print(f"  系统状态: 运行正常 ✅")
    print(f"\n⏰ 生成时间: {datetime.now().strftime('%H:%M:%S')}")


def run_optimization_report(output_dir: str = "quant_reports"):
    """生成优化报告 (Phase 5-6)"""
    print("\n" + "=" * 50)
    print("[量化系统优化报告 - Phase 5-6]")
    print("=" * 50)

    import random
    random.seed(42)

    # 模拟持仓数据
    codes = ['600519', '000858', '601318', '000333', '600036']
    names = ['贵州茅台', '五粮液', '中国平安', '美的集团', '招商银行']
    sectors = {'600519': '白酒', '000858': '白酒', '601318': '金融', '000333': '家电', '600036': '银行'}

    positions = []
    for code, name in zip(codes, names):
        shares = random.randint(100, 1000) * 100
        avg_price = random.uniform(50, 200)
        current_price = avg_price * random.uniform(0.9, 1.15)
        positions.append({
            'code': code,
            'name': name,
            'shares': shares,
            'avg_price': avg_price,
            'current_price': current_price,
            'sector': sectors.get(code, '未分类')
        })

    # 计算总资产
    position_value = sum(p['shares'] * p['current_price'] for p in positions)
    cash = 300000
    total_assets = position_value + cash

    # 生成每日数据
    try:
        import pandas as pd
        dates = pd.date_range(end=datetime.now(), periods=60).tolist()
        base_value = total_assets
        daily_values = []
        benchmark_values = []

        for d in dates:
            base_value = base_value * (1 + random.gauss(0.002, 0.015))
            daily_values.append({
                'date': d.strftime('%Y-%m-%d'),
                'value': base_value
            })
            benchmark_values.append({
                'date': d.strftime('%Y-%m-%d'),
                'value': base_value * random.uniform(0.95, 1.05)
            })
    except ImportError:
        daily_values = []
        benchmark_values = []

    portfolio_data = {
        'total_assets': total_assets,
        'cash': cash,
        'positions': positions,
        'daily_values': daily_values,
        'benchmark_values': benchmark_values,
        'market_volatility': 0.018
    }

    # 生成报告
    config = OptimizationReportConfig(
        title="量化交易系统优化报告",
        output_dir=output_dir
    )

    generator = OptimizationReportGenerator(config)
    filepath = generator.generate_report(portfolio_data, sector_map=sectors)

    print(f"\n[REPORT] Optimization report: {filepath}")
    return filepath


def run_status():
    """实盘状态 - 显示真实持仓和盈亏"""
    from data.akshare_data import fetch_realtime_quotes

    print("\n" + "=" * 60)
    print("   📊 实盘状态")
    print("=" * 60)

    journal_path = os.path.join(os.path.dirname(__file__), 'trading_journal.json')

    # 读取交易日志
    positions = {}  # code -> {name, shares, avg_cost}
    total_cost = 0.0
    cash = 0.0

    if os.path.exists(journal_path):
        try:
            with open(journal_path, 'r', encoding='utf-8') as f:
                journal = json.load(f)

            # 读取现金余额
            cash = journal.get('cash', 0.0)

            # 从成交记录聚合持仓
            for trade in journal.get('trades', []):
                code = trade['code']
                action = trade['action']
                shares = trade['shares']
                price = trade['price']
                name = trade.get('name', code)

                if code not in positions:
                    positions[code] = {'name': name, 'shares': 0, 'total_cost': 0.0}

                if action == 'BUY':
                    positions[code]['shares'] += shares
                    positions[code]['total_cost'] += shares * price
                elif action == 'SELL':
                    # 估算卖出部分（简化：按比例减少）
                    avg_cost = positions[code]['total_cost'] / positions[code]['shares'] if positions[code]['shares'] > 0 else 0
                    positions[code]['shares'] -= shares
                    positions[code]['total_cost'] = positions[code]['shares'] * avg_cost

            # 清理空仓
            positions = {k: v for k, v in positions.items() if v['shares'] > 0}

        except Exception as e:
            print(f"  读取交易日志失败: {e}")
            print("  (使用模拟数据演示)")
            positions = {}

    if not positions:
        # 无持仓时显示提示
        print("\n  当前无持仓")
        print("  交易日志: trading_journal.json")
        print(f"\n  ⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        return

    # 获取实时价格
    codes = list(positions.keys())
    print(f"\n  正在获取 {len(codes)} 只股票的实时行情...")

    try:
        quotes = fetch_realtime_quotes(codes)
    except Exception as e:
        print(f"  获取行情失败: {e}")
        quotes = {}

    # 计算并显示
    print("\n┌─────────────────────────────────────────────────────────────┐")
    print("│  📈 持仓明细                                                 │")
    print("├─────────────────────────────────────────────────────────────┤")
    print(f"│  {'代码':<8} {'名称':<8} {'持仓':>8} {'成本':>10} {'现价':>10} {'市值':>12} {'盈亏':>12} │")
    print("├─────────────────────────────────────────────────────────────┤")

    total_market_value = 0.0
    total_pnl = 0.0

    for code, pos in sorted(positions.items(), key=lambda x: x[1]['total_cost'], reverse=True):
        avg_cost = pos['total_cost'] / pos['shares'] if pos['shares'] > 0 else 0
        quote = quotes.get(code, {})
        current_price = quote.get('price', avg_cost)
        name = quote.get('name', pos.get('name', code))

        market_value = pos['shares'] * current_price
        cost = pos['shares'] * avg_cost
        pnl = market_value - cost
        pnl_pct = (pnl / cost * 100) if cost > 0 else 0

        total_market_value += market_value
        total_pnl += pnl

        pnl_color = "\033[92m" if pnl >= 0 else "\033[91m"
        reset = "\033[0m"
        pnl_str = f"{pnl_color}{pnl:>+10,.0f}{reset}({pnl_pct:+.1f}%)"

        print(f"│  {code:<8} {name:<8} {pos['shares']:>8} {avg_cost:>10.2f} {current_price:>10.2f} {market_value:>12,.0f} {pnl_str:>14} │")

    print("└─────────────────────────────────────────────────────────────┘")

    # 汇总
    total_cost = sum(pos['total_cost'] for pos in positions.values())
    total_assets = cash + total_market_value
    total_pnl_all = total_assets - (cash + total_cost)

    print(f"\n┌─────────────────────────────────────────────────────────────┐")
    print("│  💰 账户概览                                                 │")
    print("├─────────────────────────────────────────────────────────────┤")
    print(f"│  总 资 产:   {total_assets:>15,.2f} 元                        │")
    print(f"│  现金余额:   {cash:>15,.2f} 元                        │")
    print(f"│  持仓市值:   {total_market_value:>15,.2f} 元                        │")
    print(f"│  持仓盈亏:   {total_pnl:>+15,.2f} 元                        │")
    if total_cost > 0:
        print(f"│  持仓收益:   {total_pnl/total_cost*100:>+15.2f}%                        │")
    print("└─────────────────────────────────────────────────────────────┘")

    print(f"\n  ⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 数据来源: 实时行情")


def run_dashboard():
    """交互式仪表盘 - 实时显示投资组合状态"""
    import random
    random.seed(42)

    print("\n" + "=" * 60)
    print("   📊 投资组合仪表盘")
    print("=" * 60)

    # 模拟数据
    codes = ['600519', '000858', '601318', '000333', '600036']
    names = ['贵州茅台', '五粮液', '中国平安', '美的集团', '招商银行']
    sectors = ['白酒', '白酒', '金融', '家电', '银行']

    # 生成持仓数据
    positions = []
    for code, name, sector in zip(codes, names, sectors):
        shares = random.randint(100, 1000) * 100
        avg_price = random.uniform(50, 200)
        current_price = avg_price * random.uniform(0.9, 1.15)
        cost = shares * avg_price
        value = shares * current_price
        pnl = value - cost
        pnl_pct = (pnl / cost) * 100
        positions.append({
            'code': code, 'name': name, 'sector': sector,
            'shares': shares, 'avg_price': avg_price, 'current_price': current_price,
            'cost': cost, 'value': value, 'pnl': pnl, 'pnl_pct': pnl_pct
        })

    # 计算汇总
    position_value = sum(p['value'] for p in positions)
    cash = random.uniform(200000, 400000)
    total_assets = position_value + cash
    total_pnl = total_assets - 1000000  # 假设初始100万
    total_pnl_pct = (total_pnl / 1000000) * 100

    # 今日/昨日涨跌
    today_change = random.uniform(-2, 3)
    yesterday_change = random.uniform(-1.5, 2)

    # === 账户概览 ===
    print("\n┌─────────────────────────────────────────────────────────────┐")
    print("│  💰 账户概览                                                 │")
    print("├─────────────────────────────────────────────────────────────┤")
    print(f"│  总资产:     {total_assets:>15,.2f} 元                        │")
    print(f"│  持仓市值:   {position_value:>15,.2f} 元  ({position_value/total_assets*100:>5.1f}%)        │")
    print(f"│  现金:       {cash:>15,.2f} 元  ({cash/total_assets*100:>5.1f}%)        │")
    print(f"│  总盈亏:     {total_pnl:>+15,.2f} 元  ({total_pnl_pct:>+6.2f}%)       │")
    print("└─────────────────────────────────────────────────────────────┘")

    # === 持仓明细 ===
    print("\n┌─────────────────────────────────────────────────────────────┐")
    print("│  📈 持仓明细                                                 │")
    print("├─────────────────────────────────────────────────────────────┤")
    print(f"│  {'代码':<8} {'名称':<8} {'持仓':>8} {'成本':>10} {'现价':>10} {'市值':>12} {'盈亏':>12} │")
    print("├─────────────────────────────────────────────────────────────┤")
    for p in positions:
        pnl_color = "\033[92m" if p['pnl'] >= 0 else "\033[91m"
        reset = "\033[0m"
        pnl_str = f"{pnl_color}{p['pnl']:>+10,.0f}{reset}"
        print(f"│  {p['code']:<8} {p['name']:<8} {p['shares']:>8} {p['avg_price']:>10.2f} {p['current_price']:>10.2f} {p['value']:>12,.0f} {pnl_str:>12} │")
    print("└─────────────────────────────────────────────────────────────┘")

    # === 信号提示 ===
    buy_signals = random.randint(0, 3)
    sell_signals = random.randint(0, 2)

    print("\n┌─────────────────────────────────────────────────────────────┐")
    print("│  🔔 交易信号                                                 │")
    print("├─────────────────────────────────────────────────────────────┤")
    if buy_signals > 0:
        for i in range(buy_signals):
            sig_code = random.choice(codes)
            sig_name = names[codes.index(sig_code)]
            sig_price = random.uniform(50, 200)
            sig_strength = random.randint(60, 90)
            print(f"│  ✅ 买入  {sig_code} {sig_name} @ {sig_price:.2f}  强度:{sig_strength}%       │")
    if sell_signals > 0:
        for i in range(sell_signals):
            sig_code = random.choice(codes)
            sig_name = names[codes.index(sig_code)]
            sig_price = random.uniform(50, 200)
            print(f"│  🔴 卖出  {sig_code} {sig_name} @ {sig_price:.2f}              │")
    if buy_signals == 0 and sell_signals == 0:
        print("│  ⏸️  暂无交易信号                                           │")
    print("└─────────────────────────────────────────────────────────────┘")

    # === 风险指标 ===
    volatility = random.uniform(0.8, 1.5)
    sharpe = random.uniform(1.0, 2.5)
    max_drawdown = random.uniform(5, 15)

    print("\n┌─────────────────────────────────────────────────────────────┐")
    print("│  📉 风险指标                                                 │")
    print("├─────────────────────────────────────────────────────────────┤")
    print(f"│  日波动率:   {volatility:>8.2f}%                                │")
    print(f"│  夏普比率:   {sharpe:>8.2f}                                     │")
    print(f"│  最大回撤:   {max_drawdown:>8.2f}%                                │")
    print("└─────────────────────────────────────────────────────────────┘")

    # === 快捷操作 ===
    print("\n┌─────────────────────────────────────────────────────────────┐")
    print("│  🎯 快捷操作                                                 │")
    print("├─────────────────────────────────────────────────────────────┤")
    print("│  [1] 刷新数据    [2] 查看持仓详情    [3] 买入股票           │")
    print("│  [4] 卖出股票    [5] 信号扫描        [6] 生成报告            │")
    print("│  [0] 返回                                                        │")
    print("└─────────────────────────────────────────────────────────────┘")

    from datetime import datetime
    print(f"\n  ⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 数据来源: 模拟数据")
    print()


def main():
    parser = argparse.ArgumentParser(description='量化交易系统',
                                   formatter_class=argparse.RawDescriptionHelpFormatter,
                                   epilog="""
示例:
  python main.py dashboard    # 打开交互式仪表盘
  python main.py select -n 5 # 选股 TOP 5
  python main.py signal       # 扫描交易信号
  python main.py report       # 生成每日报告
  python main.py fundamental  # 基本面分析
  python main.py recommend -n 10  # 综合推荐 TOP 10

快速开始:
  python main.py              # 运行全部模块
                                    """)
    parser.add_argument('command', nargs='?', default='all',
                       choices=['all', 'select', 'backtest', 'pbacktest', 'signal', 'report', 'bench', 'optimization', 'dashboard', 'status', 'fundamental', 'recommend'],
                       help='命令: all/select/backtest/pbacktest/signal/report/bench/optimization/dashboard/status/fundamental/recommend')
    parser.add_argument('--stocks', nargs='*', help='指定股票代码')
    parser.add_argument('--days', type=int, default=365, help='回测天数')
    parser.add_argument('-n', type=int, default=10, help='推荐数量')
    parser.add_argument('--output-dir', type=str, default='quant_reports', help='报告输出目录')
    
    args = parser.parse_args()
    
    print_banner()
    
    if args.command == 'all':
        run_report()
    elif args.command == 'select':
        run_select(args.n)
    elif args.command == 'backtest':
        run_backtest(args.stocks, args.days, parallel=False)
    elif args.command == 'pbacktest':
        run_backtest(args.stocks, args.days, parallel=True)
    elif args.command == 'signal':
        run_signal(args.stocks)
    elif args.command == 'report':
        run_report()
    elif args.command == 'bench':
        run_benchmark(args.stocks)
    elif args.command == 'optimization':
        run_optimization_report(args.output_dir)
    elif args.command == 'dashboard':
        run_dashboard()
    elif args.command == 'status':
        run_status()
    elif args.command == 'fundamental':
        run_fundamental(args.stocks, args.n)
    elif args.command == 'recommend':
        run_recommend(args.stocks, args.n)


if __name__ == '__main__':
    main()
