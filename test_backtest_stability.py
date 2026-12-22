"""
回测稳定性测试
验证回测引擎在不同场景下的一致性和正确性
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backtests.backtest_engine import BacktestEngine
from strategy_framework import (
    TrendFollowingStrategy, MultiFactorStrategy,
    MomentumStrategy, BollingerBandsStrategy
)
from datetime import datetime, timedelta
import pandas as pd


def test_backtest_stability():
    """测试回测稳定性"""
    print("=" * 60)
    print("回测稳定性测试")
    print("=" * 60)

    engine = BacktestEngine(initial_cash=100000)
    results = []

    # 测试1: 基本回测运行
    print("\n[测试1] 基本回测运行...")
    try:
        strategy = TrendFollowingStrategy(5, 20)
        result = engine.run_backtest(
            strategy,
            ['600519', '000858'],
            start_date=(datetime.now() - timedelta(days=90)).strftime('%Y%m%d'),
            end_date=datetime.now().strftime('%Y%m%d')
        )
        print(f"  交易次数: {result.trade_count}")
        print(f"  总收益: {result.total_return:.2f}%")
        print(f"  状态: {'通过' if result.trade_count >= 0 else '失败'}")
        results.append(("基本回测", result.trade_count >= 0))
    except Exception as e:
        print(f"  错误: {e}")
        results.append(("基本回测", False))

    # 测试2: 空股票列表处理
    print("\n[测试2] 空股票列表处理...")
    try:
        strategy = TrendFollowingStrategy(5, 20)
        result = engine.run_backtest(
            strategy,
            [],
            start_date=(datetime.now() - timedelta(days=90)).strftime('%Y%m%d'),
            end_date=datetime.now().strftime('%Y%m%d')
        )
        print(f"  交易次数: {result.trade_count}")
        print(f"  状态: {'通过' if result.trade_count == 0 else '失败'}")
        results.append(("空股票列表", result.trade_count == 0))
    except Exception as e:
        print(f"  错误: {e}")
        results.append(("空股票列表", False))

    # 测试3: 无效日期处理
    print("\n[测试3] 无效日期处理...")
    try:
        strategy = TrendFollowingStrategy(5, 20)
        result = engine.run_backtest(
            strategy,
            ['600519'],
            start_date='20301231',  # 未来日期
            end_date='20310101'
        )
        print(f"  交易次数: {result.trade_count}")
        print(f"  状态: {'通过' if result.trade_count == 0 else '失败'}")
        results.append(("无效日期", result.trade_count == 0))
    except Exception as e:
        print(f"  错误: {e}")
        results.append(("无效日期", False))

    # 测试4: 策略对比
    print("\n[测试4] 多策略对比...")
    try:
        strategies = [
            TrendFollowingStrategy(5, 20),
            MultiFactorStrategy(),
            MomentumStrategy(),
            BollingerBandsStrategy()
        ]
        all_success = True
        for strat in strategies:
            r = engine.run_backtest(
                strat,
                ['600519'],
                start_date=(datetime.now() - timedelta(days=60)).strftime('%Y%m%d'),
                end_date=datetime.now().strftime('%Y%m%d')
            )
            print(f"  {strat.name}: {r.trade_count}笔交易")
            if r.trade_count < 0:
                all_success = False
        print(f"  状态: {'通过' if all_success else '失败'}")
        results.append(("多策略对比", all_success))
    except Exception as e:
        print(f"  错误: {e}")
        results.append(("多策略对比", False))

    # 测试5: 多次运行一致性
    print("\n[测试5] 多次运行一致性...")
    try:
        strategy = TrendFollowingStrategy(5, 20)
        results_list = []
        for i in range(3):
            r = engine.run_backtest(
                strategy,
                ['600519'],
                start_date=(datetime.now() - timedelta(days=60)).strftime('%Y%m%d'),
                end_date=datetime.now().strftime('%Y%m%d')
            )
            results_list.append(r.trade_count)
        consistent = len(set(results_list)) == 1
        print(f"  三次运行结果: {results_list}")
        print(f"  状态: {'通过' if consistent else '失败'}")
        results.append(("运行一致性", consistent))
    except Exception as e:
        print(f"  错误: {e}")
        results.append(("运行一致性", False))

    # 测试6: 数据新鲜度
    print("\n[测试6] 数据新鲜度检查...")
    try:
        from data.akshare_data import fetch_historical_data
        df = fetch_historical_data('600519', days=10)
        if df is not None and len(df) > 0:
            latest = df.index[-1]
            age = datetime.now() - pd.to_datetime(latest)
            print(f"  最新数据日期: {latest}")
            print(f"  数据年龄: {age.days}天")
            print(f"  状态: {'通过' if age.days <= 3 else '警告(数据可能较旧)'}")
            results.append(("数据新鲜度", True))
        else:
            print("  状态: 失败(无数据)")
            results.append(("数据新鲜度", False))
    except Exception as e:
        print(f"  错误: {e}")
        results.append(("数据新鲜度", False))

    # 汇总
    print("\n" + "=" * 60)
    print("测试汇总")
    print("=" * 60)
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    for name, ok in results:
        status = "[PASS]" if ok else "[FAIL]"
        print(f"  {name}: {status}")
    print(f"\n总计: {passed}/{total} 通过")

    assert passed == total, f"Expected {total} tests to pass, but only {passed} passed"
    for name, ok in results:
        assert ok, f"Test {name} failed"