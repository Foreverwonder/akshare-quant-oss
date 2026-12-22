# -*- coding: utf-8 -*-
"""
实盘纸带测试与信号通知集成 — 演示脚本

演示完整的信号→记录→成交→纸带更新的闭环流程
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
# Also add quant_system dir
sys.path.insert(0, str(Path(__file__).parent / 'quant_system'))

import os, tempfile
os.chdir(Path(__file__).parent / 'quant_system' if Path('quant_system').exists() else Path(__file__).parent)

os.environ['PYTHONIOENCODING'] = 'utf-8'
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from unittest.mock import MagicMock
from signal_notification import TradingSignal
from auto_trading import AutoTrader
from live_trading import LiveCapitalManager
from core.trading.tape_integration import TapeBridge, get_tape_bridge

# ============================================================
print("=" * 70)
print("  实盘纸带测试与信号通知集成 演示")
print("=" * 70)

tape_file = tempfile.mktemp(suffix="_demo.json")

# 1. 初始化 TapeBridge
print("\n[1] 初始化 TapeBridge")
bridge = TapeBridge(tape_path=tape_file)
print(f"    纸带文件: {tape_file}")
print(f"    初始条目: {len(bridge.recorder.entries)}")

# 2. 创建模拟资金管理器 + 自动交易器
print("\n[2] 初始化自动交易环境")
cm = LiveCapitalManager(initial_cash=500000, reserved_cash=10000)
trader = AutoTrader(capital_manager=cm, notifier=MagicMock())
trader.tape_bridge = bridge  # 注入纸带桥接
print(f"    初始资金: {cm.cash:,.0f}")
print(f"    策略门槛: confidence >= {trader.min_confidence_threshold}")

# ============================================================
# 3. 第一个信号: 买入 招商银行
print("\n[3] 信号 #1: 买入 600036 招商银行")
signal1 = TradingSignal(
    code='600036', name='招商银行', signal_type='BUY',
    price=36.5, strength=88.0, reason='均线金叉+MACD放量',
    strategy='MA_MACD', confidence=0.82,
    target_price=42.0, stop_loss=34.0,
    position_size=0.15,
)

# 记录到纸带
entry1 = bridge.record_signal(signal1, prev_close=36.0)
print(f"    纸带记录: [{entry1.code}] {entry1.decision} @ {entry1.price}")
print(f"    置信度: {entry1.context['confidence']}")
print(f"    目标价: {entry1.context.get('target_price', 'N/A')}")

# 执行交易
ok, msg, order_id = trader.execute_signal(signal1, {'600036': 36.5})
print(f"    订单执行: {msg} (Order: {order_id})")

# 更新纸带成交信息
if trader.trades:
    trade1 = trader.trades[-1]
    fill1 = bridge.update_from_trade(trade1)
    print(f"    成交价格: {fill1.fill_price}")
    print(f"    佣金: {fill1.context.get('commission', 0):.2f}")
    print(f"    滑点: {fill1.slippage:.3f} ({fill1.slippage_pct:.2%})")

# ============================================================
# 4. 第二个信号: 买入 贵州茅台
print("\n[4] 信号 #2: 买入 600519 贵州茅台")
signal2 = TradingSignal(
    code='600519', name='贵州茅台', signal_type='BUY',
    price=1750.0, strength=92.0, reason='底部放量突破年线',
    strategy='VolumeBreakout', confidence=0.9,
    target_price=1900.0, stop_loss=1650.0,
    position_size=0.1,
)

entry2 = bridge.record_signal(signal2, prev_close=1720.0)
print(f"    纸带记录: [{entry2.code}] {entry2.decision} @ {entry2.price}")

ok, msg, order_id = trader.execute_signal(signal2, {'600519': 1750.0})
print(f"    订单执行: {msg} (Order: {order_id})")

if trader.trades:
    trade2 = trader.trades[-1]
    fill2 = bridge.update_from_trade(trade2)
    print(f"    成交股数: {fill2.context.get('shares', 0)}")
    print(f"    滑点: {fill2.slippage:.3f}")

# ============================================================
# 5. 第三个信号: HOLD (不应该被记录)
print("\n[5] 信号 #3: HOLD 000001 (不应写入纸带)")
signal3 = TradingSignal(
    code='000001', name='平安银行', signal_type='HOLD',
    price=12.0, strength=10.0, reason='观望中',
    strategy='MA', confidence=0.15,
)
entry3 = bridge.record_signal(signal3, prev_close=11.8)
print(f"    结果: {entry3} (HOLD 被忽略)")

# ============================================================
# 6. 第四个信号: 卖出 招商银行 (止盈)
print("\n[6] 信号 #4: 卖出 600036 招商银行 (止盈)")
signal4 = TradingSignal(
    code='600036', name='招商银行', signal_type='SELL',
    price=41.0, strength=75.0, reason='接近目标价止盈',
    strategy='MA_MACD', confidence=0.7,
)

# 模拟买入成交价 (实际应由 tape 追踪)
bridge._entry_buy_fill_prices['600036'] = 36.5

entry4 = bridge.record_signal(signal4, prev_close=40.5)
print(f"    纸带记录: [{entry4.code}] {entry4.decision} @ {entry4.price}")

# 手动创建一笔卖出来模拟
from auto_trading import Trade, datetime as dt
trade4 = Trade(
    trade_id='T999', order_id='A999',
    code='600036', name='招商银行', side='sell',
    price=41.0, shares=500,
    amount=20500.0, commission=20.5,
    timestamp='2026-04-04 14:30:00',
)
fill4 = bridge.update_from_trade(trade4)
print(f"    卖出成交: {fill4.fill_price}")
print(f"    盈亏: {fill4.pnl:.2f} ({fill4.pnl_pct:.2%})")

# ============================================================
# 7. 查看纸带摘要
print("\n[7] 纸带摘要")
print("-" * 70)
bridge.print_tape()

# ============================================================
# 8. 统计摘要
print("\n[8] 统计摘要")
summary = bridge.get_tape_summary()
print(f"    总决策数: {summary.total_decisions}")
print(f"    买入数: {summary.buy_count}")
print(f"    卖出数: {summary.sell_count}")
print(f"    已成交: {summary.filled_count}")
print(f"    总盈亏: {summary.total_pnl:.2f}")

# ============================================================
# 9. 验证数据持久化
print("\n[9] 数据持久化验证")
bridge2 = TapeBridge(tape_path=tape_file)
print(f"    重新加载条目数: {len(bridge2.recorder.entries)}")
loaded = bridge2.recorder.entries[0]
print(f"    第一条: [{loaded.code}] {loaded.decision} filled={loaded.filled}")

# ============================================================
print("\n" + "=" * 70)
print("  演示完成! 信号→纸带→成交 闭环已验证")
print("=" * 70)

# Cleanup
try:
    os.unlink(tape_file)
except:
    pass
