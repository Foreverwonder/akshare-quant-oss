"""
模拟盘稳定性测试
连续运行3次模拟盘验证策略稳定性
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from backtests.backtest_engine import BacktestEngine
from backtests.parallel_backtest_engine import ParallelBacktestEngine
from strategy_framework import (
    TrendFollowingStrategy,
    MultiFactorStrategy,
    MomentumStrategy,
    BollingerBandsStrategy,
    KDJStrategy,
    MACDStrategy
)
from datetime import datetime, timedelta
import json


def run_simulation_session(session_num: int, stocks: list = None) -> dict:
    """运行单次模拟会话"""
    print(f"\n{'='*60}")
    print(f"模拟盘会话 #{session_num}")
    print(f"{'='*60}")

    if stocks is None:
        stocks = ['600519', '000858', '601318', '000333', '600036']

    engine = BacktestEngine(initial_cash=100000)

    strategies = [
        TrendFollowingStrategy(5, 20),
        MomentumStrategy(14),
        BollingerBandsStrategy(20, 2.0),
        MACDStrategy(12, 26, 9),
    ]

    results = {}

    for strategy in strategies:
        print(f"\n  测试策略: {strategy.name}")
        try:
            result = engine.run_backtest(
                strategy,
                stocks,
                start_date=(datetime.now() - timedelta(days=120)).strftime('%Y%m%d'),
                end_date=datetime.now().strftime('%Y%m%d')
            )

            results[strategy.name] = {
                'trade_count': result.trade_count,
                'total_return': round(result.total_return, 2),
                'max_drawdown': round(result.max_drawdown, 2),
                'sharpe_ratio': round(result.sharpe_ratio, 2),
                'win_rate': round(result.win_rate, 2) if hasattr(result, 'win_rate') else 0,
                'status': 'success'
            }

            print(f"    交易次数: {result.trade_count}")
            print(f"    总收益: {result.total_return:.2f}%")
            print(f"    最大回撤: {result.max_drawdown:.2f}%")
            print(f"    夏普比率: {result.sharpe_ratio:.2f}")

        except Exception as e:
            print(f"    错误: {e}")
            results[strategy.name] = {
                'trade_count': 0,
                'total_return': 0,
                'max_drawdown': 0,
                'sharpe_ratio': 0,
                'win_rate': 0,
                'status': 'error',
                'error': str(e)
            }

    return results


def _run_parallel_simulation_impl(stocks: list = None) -> dict:
    """Run parallel simulation (internal implementation, returns dict)."""
    if stocks is None:
        stocks = ['600519', '000858', '601318']

    parallel_engine = ParallelBacktestEngine(initial_cash=100000, n_workers=2)
    strategy = TrendFollowingStrategy(5, 20)

    try:
        result = parallel_engine.run_parallel_backtest(
            strategy,
            stocks,
            start_date=(datetime.now() - timedelta(days=90)).strftime('%Y%m%d'),
            end_date=datetime.now().strftime('%Y%m%d'),
            show_progress=False
        )
        return {
            'status': 'success',
            'trade_count': result.trade_count,
            'avg_return': round(result.total_return, 2),
            'win_rate': round(result.win_rate, 2)
        }
    except Exception as e:
        return {
            'status': 'error',
            'error': str(e)
        }


def test_parallel_simulation(stocks: list = None) -> None:
    """Test parallel simulation (pytest entry point)."""
    print(f"\n{'='*60}")
    print("并行模拟测试")
    print(f"{'='*60}")

    result_data = _run_parallel_simulation_impl(stocks)

    assert result_data['status'] == 'success', f"Parallel simulation failed: {result_data.get('error', 'unknown')}"

    print(f"\n  策略: TrendFollowingStrategy")
    print(f"  股票数量: {len(stocks) if stocks else 3}")
    print(f"  总交易次数: {result_data['trade_count']}")
    print(f"  平均收益: {result_data['avg_return']:.2f}%")
    print(f"  胜率: {result_data['win_rate']:.2f}%")

    assert result_data['trade_count'] >= 0, f"Expected trade_count >= 0, got {result_data['trade_count']}"
    assert result_data['avg_return'] is not None, "avg_return should not be None"
    assert 0 <= result_data['win_rate'] <= 100, f"win_rate should be 0-100, got {result_data['win_rate']}"


def analyze_stability(all_sessions: list) -> dict:
    """分析多次运行的稳定性"""
    print(f"\n{'='*60}")
    print("稳定性分析")
    print(f"{'='*60}")

    stability_report = {
        'strategy_stability': {},
        'consistency_score': 0,
        'recommendations': []
    }

    # 获取所有策略名
    strategy_names = set()
    for session in all_sessions:
        strategy_names.update(session.keys())

    for strategy_name in strategy_names:
        returns = []
        drawdowns = []
        trade_counts = []

        for session in all_sessions:
            if strategy_name in session:
                data = session[strategy_name]
                if data['status'] == 'success':
                    returns.append(data['total_return'])
                    drawdowns.append(data['max_drawdown'])
                    trade_counts.append(data['trade_count'])

        if returns:
            avg_return = sum(returns) / len(returns)
            std_return = (sum((r - avg_return) ** 2 for r in returns) / len(returns)) ** 0.5 if len(returns) > 1 else 0

            stability_report['strategy_stability'][strategy_name] = {
                'avg_return': round(avg_return, 2),
                'std_return': round(std_return, 2),
                'avg_drawdown': round(sum(drawdowns) / len(drawdowns), 2),
                'avg_trade_count': round(sum(trade_counts) / len(trade_counts), 1),
                'runs': len(returns)
            }

            # 判断稳定性
            if std_return > 5:
                stability_report['recommendations'].append(
                    f"{strategy_name}: 收益波动较大(标准差{std_return:.2f}%), 建议优化参数"
                )
            else:
                print(f"  {strategy_name}: 稳定 (标准差={std_return:.2f}%)")

    # 计算总体一致性得分
    if all_sessions:
        total_trades = [sum(s.get(t, {}).get('trade_count', 0) for s in all_sessions)
                       for t in ['TrendFollowingStrategy', 'MomentumStrategy']]
        if total_trades and len(set(total_trades)) == 1:
            stability_report['consistency_score'] = 100
        elif total_trades:
            stability_report['consistency_score'] = max(0, 100 - abs(total_trades[0] - total_trades[-1]) * 10)

    return stability_report


def run_three_session_simulation():
    """连续运行3次模拟盘"""
    print("\n" + "="*60)
    print("量化交易系统 - 模拟盘稳定性测试")
    print("目标: 验证策略稳定性")
    print("="*60)

    stocks = ['600519', '000858', '601318', '000333', '600036']

    all_sessions = []

    # 会话1
    print("\n\n>>> 开始会话 1/3")
    session1 = run_simulation_session(1, stocks)
    all_sessions.append(session1)

    # 会话2
    print("\n\n>>> 开始会话 2/3")
    session2 = run_simulation_session(2, stocks)
    all_sessions.append(session2)

    # 会话3
    print("\n\n>>> 开始会话 3/3")
    session3 = run_simulation_session(3, stocks)
    all_sessions.append(session3)

    # 并行模拟测试
    print("\n\n>>> 并行模拟测试")
    parallel_result = _run_parallel_simulation_impl(stocks)

    # 稳定性分析
    stability_report = analyze_stability(all_sessions)

    # 生成报告
    print("\n\n" + "="*60)
    print("最终报告")
    print("="*60)

    report = {
        'test_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'stocks_tested': stocks,
        'sessions': [
            {f'session_{i+1}': session} for i, session in enumerate(all_sessions)
        ],
        'parallel_test': parallel_result,
        'stability_report': stability_report
    }

    # 保存报告
    report_path = Path(__file__).parent / 'simulation_report.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n报告已保存: {report_path}")

    # 输出汇总
    print(f"\n稳定性得分: {stability_report['consistency_score']}/100")
    if stability_report['recommendations']:
        print("\n建议:")
        for rec in stability_report['recommendations']:
            print(f"  - {rec}")

    return report


if __name__ == '__main__':
    run_three_session_simulation()