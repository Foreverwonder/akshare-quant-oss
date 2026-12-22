"""
量化交易系统使用示例 - 基础功能

本示例展示如何使用量化交易系统的基础功能:
1. 资金管理
2. 信号通知
3. 订单执行
4. 风控日志
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from live_trading import LiveCapitalManager, AccountStatus
from signal_notification import SignalNotifier, TradingSignal, NotificationConfig, NotificationLevel
from auto_trading import AutoTrader, TradingHours, OrderSide
from risk_control_logger import RiskControlLogger, RiskEventType, LogLevel


def example_basic_trading():
    """基础交易示例"""
    print("=" * 50)
    print("示例1: 基础交易流程")
    print("=" * 50)

    # 1. 初始化资金管理器
    manager = LiveCapitalManager(initial_cash=100000)
    print(f"初始资金: ¥{manager.cash:,.2f}")

    # 2. 执行买入 - 使用低价股避免资金不足
    # 注意: 100股@500 = 50000 + 佣金 < 100000资金
    ok, msg = manager.execute_buy('600519', '贵州茅台', 500, 100)
    if ok:
        print(f"买入成功: {msg}")
        print(f"当前持仓: {manager.positions}")
        print(f"剩余资金: ¥{manager.cash:,.2f}")
    else:
        print(f"买入失败: {msg}")

    # 3. 价格更新并检查风险
    prices = {'600519': 480}
    alerts = manager.check_risk(prices)
    if alerts:
        print(f"风险提示: {alerts}")

    # 4. 执行卖出
    ok, msg, pnl = manager.execute_sell('600519', 550, 100)
    if ok:
        print(f"卖出成功: 盈利 ¥{pnl:,.2f}")
        print(f"剩余资金: ¥{manager.cash:,.2f}")


def example_signal_notification():
    """信号通知示例"""
    print("\n" + "=" * 50)
    print("示例2: 信号通知")
    print("=" * 50)

    # 初始化通知配置
    config = NotificationConfig(
        enable_webhook=False,  # 关闭webhook测试
        enable_desktop=False,
        enable_sound=False,
        min_strength=50
    )

    notifier = SignalNotifier(config)

    # 创建交易信号
    signal = TradingSignal(
        code='600519',
        name='贵州茅台',
        signal_type='BUY',
        price=1850.0,
        strength=85.0,
        reason='MACD金叉形成',
        strategy='MACD',
        target_price=2000,
        stop_loss=1750
    )

    # 发送通知
    result = notifier.notify(signal)
    print(f"信号发送: {'成功' if result else '失败'}")

    # 获取统计
    stats = notifier.get_statistics()
    print(f"信号统计: {stats}")


def example_auto_trader():
    """自动交易示例"""
    print("\n" + "=" * 50)
    print("示例3: 自动交易")
    print("=" * 50)

    # 初始化组件
    manager = LiveCapitalManager(initial_cash=100000)
    hours = TradingHours()
    trader = AutoTrader(capital_manager=manager, trading_hours=hours)

    # 创建买入信号
    signal = TradingSignal(
        code='600036',
        name='招商银行',
        signal_type='BUY',
        price=35.0,
        strength=80.0,
        reason='RSI超卖',
        strategy='RSI',
        position_size=0.1  # 10%仓位
    )

    # 执行信号
    prices = {'600036': 35.0}
    ok, msg, order_id = trader.execute_signal(signal, prices)

    if ok:
        print(f"订单执行成功: {order_id}")
        print(f"持仓: {manager.positions}")
    else:
        print(f"订单执行失败: {msg}")


def example_risk_control():
    """风控日志示例"""
    print("\n" + "=" * 50)
    print("示例4: 风控日志")
    print("=" * 50)

    import tempfile
    import os

    temp_dir = tempfile.mkdtemp()
    db_path = os.path.join(temp_dir, 'risk_control.db')

    logger = RiskControlLogger(db_path=db_path)

    # 记录交易
    log_id = logger.log_trade(
        action='BUY',
        code='600519',
        name='贵州茅台',
        price=1800,
        shares=100,
        amount=180000,
        commission=54,
        balance_before=100000,
        balance_after=99946,
        strategy='MACD',
        order_id='ORD001'
    )
    print(f"交易日志ID: {log_id}")

    # 记录风险事件
    event_id = logger.log_risk_event(
        event_type=RiskEventType.DRAWOWN_LIMIT.value,
        level=LogLevel.WARNING.value,
        message="回撤达到10%",
        details={'drawdown': 0.10}
    )
    print(f"风险事件ID: {event_id}")

    # 获取统计
    stats = logger.get_trade_statistics()
    print(f"交易统计: {stats}")

    # 清理
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


def example_trading_hours():
    """交易时间判断示例"""
    print("\n" + "=" * 50)
    print("示例5: 交易时间判断")
    print("=" * 50)

    hours = TradingHours()

    from datetime import datetime

    # 测试多个时间点
    test_times = [
        datetime(2024, 1, 15, 9, 30),   # 开盘
        datetime(2024, 1, 15, 11, 30),   # 午间休市前
        datetime(2024, 1, 15, 12, 30),   # 午间休市
        datetime(2024, 1, 15, 14, 30),   # 下午交易
        datetime(2024, 1, 15, 15, 30),   # 收盘后
        datetime(2024, 1, 15, 3, 0),     # 凌晨 (非交易时段)
    ]

    for t in test_times:
        is_trading = hours.is_trading_time(t)
        status = "交易中" if is_trading else "休市"
        print(f"{t.strftime('%H:%M')} - {status}")


if __name__ == '__main__':
    example_basic_trading()
    example_signal_notification()
    example_auto_trader()
    example_risk_control()
    example_trading_hours()
    print("\n" + "=" * 50)
    print("所有示例执行完成!")
    print("=" * 50)
