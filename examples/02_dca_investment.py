"""
量化交易系统使用示例 - 雪球定投策略

本示例展示如何使用定投功能:
1. 创建定投计划
2. 执行定投
3. 估值调整定投
4. 绩效分析
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dca_investment import DCAManager, DCAType, DCAStatus
import tempfile
import os


def example_fixed_dca():
    """固定金额定投示例"""
    print("=" * 50)
    print("示例1: 固定金额定投")
    print("=" * 50)

    # 创建临时配置
    temp_dir = tempfile.mkdtemp()
    config_path = os.path.join(temp_dir, 'dca_config.json')

    manager = DCAManager(config_path=config_path)

    # 创建定投计划 - 每周定投2000元
    plan_id = manager.create_plan(
        name="茅台定投",
        code="600519",
        name_full="贵州茅台",
        dca_type=DCAType.FIXED_AMOUNT.value,
        invest_amount=2000,
        frequency="weekly"
    )
    print(f"创建定投计划: {plan_id}")

    # 模拟多次定投执行
    prices = [1800, 1750, 1820, 1780, 1850]
    for i, price in enumerate(prices):
        ok, msg, record = manager.execute_invest(
            plan_id=plan_id,
            current_price=price,
            current_total_assets=100000
        )
        if ok:
            print(f"第{i+1}次定投 @ ¥{price}: {record.shares}股")
        else:
            print(f"第{i+1}次定投失败: {msg}")

    # 获取绩效
    perf = manager.get_performance(plan_id, current_price=1850)
    print(f"\n绩效分析:")
    print(f"  总投入: ¥{perf.total_invested:,.2f}")
    print(f"  当前价值: ¥{perf.current_value:,.2f}")
    print(f"  收益率: {perf.return_rate:.2%}")
    print(f"  持仓数量: {perf.total_shares}股")

    # 清理
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


def example_valuation_adjusted_dca():
    """估值调整定投示例"""
    print("\n" + "=" * 50)
    print("示例2: 估值调整定投")
    print("=" * 50)

    temp_dir = tempfile.mkdtemp()
    config_path = os.path.join(temp_dir, 'dca_va_config.json')

    manager = DCAManager(config_path=config_path)

    # 创建估值调整定投计划
    plan_id = manager.create_plan(
        name="沪深300定投",
        code="510300",
        name_full="沪深300ETF",
        dca_type=DCAType.VALUATION_ADJUSTED.value,
        invest_amount=1000,
        frequency="monthly",
        enable_valuation=True
    )
    print(f"创建估值调整定投: {plan_id}")

    # 低估值场景 - PE=8
    ok, msg, record = manager.execute_invest(
        plan_id=plan_id,
        current_price=4.0,
        current_pe=8.0,
        current_total_assets=100000
    )
    print(f"低估值(PE=8) @ ¥4.0: {'成功' if ok else '失败'}")
    if ok:
        print(f"  投入金额: ¥{record.amount:,.2f}")
        print(f"  买入股数: {record.shares}")

    # 高估值场景 - PE=35
    plan = manager.get_plan(plan_id)
    plan.next_invest_date = "2000-01-01"  # 强制触发

    ok, msg, record = manager.execute_invest(
        plan_id=plan_id,
        current_price=5.0,
        current_pe=35.0,
        current_total_assets=100000
    )
    print(f"高估值(PE=35) @ ¥5.0: {'成功' if ok else '失败'}")
    if ok:
        print(f"  投入金额: ¥{record.amount:,.2f}")
        print(f"  买入股数: {record.shares}")
        print(f"  (高估值减少投入)")


def example_portfolio_dca():
    """组合定投示例"""
    print("\n" + "=" * 50)
    print("示例3: 组合定投管理")
    print("=" * 50)

    temp_dir = tempfile.mkdtemp()
    config_path = os.path.join(temp_dir, 'portfolio_config.json')

    manager = DCAManager(config_path=config_path)

    # 创建多个定投计划
    plans = [
        ("茅台定投", "600519", "贵州茅台", 2000),
        ("招行定投", "600036", "招商银行", 1500),
        ("平安定投", "601318", "中国平安", 1000),
    ]

    for name, code, name_full, amount in plans:
        plan_id = manager.create_plan(
            name=name,
            code=code,
            name_full=name_full,
            dca_type=DCAType.FIXED_AMOUNT.value,
            invest_amount=amount,
            frequency="weekly"
        )
        # 执行一次定投
        manager.execute_invest(plan_id, 30.0, 100000)
        print(f"创建: {name} (ID: {plan_id})")

    # 获取组合摘要
    prices = {
        "600519": 1800,
        "600036": 35,
        "601318": 45
    }
    summary = manager.get_portfolio_summary(prices)

    print(f"\n组合摘要:")
    print(f"  总投入: ¥{summary['total_invested']:,.2f}")
    print(f"  当前总价值: ¥{summary['total_value']:,.2f}")
    print(f"  总收益: ¥{summary['total_return']:,.2f}")
    print(f"  收益率: {summary['total_return_rate']:.2%}")
    print(f"  计划数: {summary['plan_count']}")
    print(f"  活跃计划: {summary['active_count']}")

    # 清理
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


def example_get_due_plans():
    """待执行定投计划示例"""
    print("\n" + "=" * 50)
    print("示例4: 待执行定投计划")
    print("=" * 50)

    temp_dir = tempfile.mkdtemp()
    config_path = os.path.join(temp_dir, 'due_config.json')

    manager = DCAManager(config_path=config_path)

    # 创建计划并设置到期
    plan_id = manager.create_plan(
        name="测试定投",
        code="600519",
        name_full="贵州茅台",
        dca_type=DCAType.FIXED_AMOUNT.value,
        invest_amount=1000,
        frequency="weekly"
    )

    # 强制设置过期
    from datetime import datetime, timedelta
    plan = manager.get_plan(plan_id)
    plan.next_invest_date = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')

    # 获取到期计划
    due_plans = manager.get_due_plans()
    print(f"到期计划数: {len(due_plans)}")
    if due_plans:
        print(f"到期计划: {due_plans[0].name}")


if __name__ == '__main__':
    example_fixed_dca()
    example_valuation_adjusted_dca()
    example_portfolio_dca()
    example_get_due_plans()
    print("\n" + "=" * 50)
    print("定投示例执行完成!")
    print("=" * 50)
