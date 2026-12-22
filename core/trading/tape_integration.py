"""
纸带测试与信号通知集成模块 (Tape Integration / Paper Trading Bridge)

实现信号通知与纸带测试的自动对接：
1. 当 signal_notification 发出信号时 → 自动通过 TapeRecorder 记录决策
2. 当自动交易执行买入/卖出时 → 更新纸带记录的成交信息（滑点、佣金等）
3. 支持盘后回放和绩效分析

使用方式:
    # 方式1: 独立使用 TapeBridge
    bridge = TapeBridge()
    signal = TradingSignal(...)
    entry = bridge.record_signal(signal, prev_close=100.0)
    trade = Trade(...)
    bridge.update_from_trade(trade)

    # 方式2: 全局单例
    from core.trading.tape_integration import get_tape_bridge
    bridge = get_tape_bridge()
    bridge.record_signal(signal, ...)

    # 方式3: 工具函数
    entry = signal_to_tape_decision(signal, prev_close=100.0)
    trade_to_tape_fill(entry, trade)

集成到 AutoTrader:
    trader.tape_bridge = TapeBridge()
    # 在 execute_signal 后自动调用 bridge.record_signal()
    # 在 _simulate_fill 后自动调用 bridge.update_from_trade()
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from typing import Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

# ============================================================
# 核心桥接类
# ============================================================

class TapeBridge:
    """
    信号通知 ↔ 纸带测试 桥接器

    职责:
    1. 将 TradingSignal 转换为 TapeEntry 并记录
    2. 将 Trade 的成交信息同步到对应的 TapeEntry
    3. 维护信号与纸带条目的映射关系
    4. 为盈亏计算维护买入成交价映射

    典型使用场景:
    - 盘前: 策略生成信号 → bridge.record_signal() → 纸带记录
    - 盘中: 订单成交 → bridge.update_from_trade() → 更新滑点/佣金
    - 盘后: bridge.recorder.print_tape() → 查看全天记录
    """

    def __init__(self, tape_path: str = "logs/paper_tape.json",
                 batch_save: bool = False, batch_size: int = 50):
        """
        Args:
            tape_path: 纸带记录文件路径 (相对或绝对)
            batch_save: 是否启用批量保存模式 (默认False, 保持向后兼容)
                       启用后, 每 batch_size 条记录才调用一次 _save(),
                       显著减少文件I/O开销 (record_latency 可从 ~1.7ms 降至 ~0.01ms)
            batch_size: 批量保存阈值
        """
        from core.trading.tape_reader import TapeRecorder
        self.recorder = TapeRecorder(tape_path=tape_path)
        # 信号键 → TapeEntry 映射 (去重用)
        self._signal_to_entry: Dict[str, object] = {}
        # 股票代码 → 最近一次BUY成交价 (用于SELL时计算盈亏)
        self._entry_buy_fill_prices: Dict[str, float] = {}
        # 批量保存相关 (Optimization P10-27-2)
        self._batch_save = batch_save
        self._batch_size = batch_size
        self._pending_records = 0

    # --------------------------------------------------------
    # 公共 API
    # --------------------------------------------------------

    def record_signal(self, signal, prev_close: float = 0.0,
                      date: str = None, timestamp: str = None) -> object | None:
        """
        将交易信号记录到纸带

        Args:
            signal: TradingSignal 实例
            prev_close: 前收盘价 (用于计算涨跌幅)
            date: 交易日期 (YYYY-MM-DD)
            timestamp: 时间戳

        Returns:
            TapeEntry 实例, 如果是 HOLD 信号则返回 None
        """
        # HOLD 信号不记录（降低噪音）
        if signal.signal_type == "HOLD":
            logger.debug(f"[TAPE] Skipping HOLD signal for {signal.code}")
            return None

        # 去重: 同一信号的同一时间只记录一次
        sig_key = self._get_signal_key(signal)
        if sig_key in self._signal_to_entry:
            logger.debug(f"[TAPE] Signal already recorded: {sig_key}")
            return self._signal_to_entry[sig_key]

        # 转换为 TapeEntry
        entry = signal_to_tape_decision(signal, prev_close, date, timestamp)
        if entry is None:
            return None

        # 记录到纸带
        self.recorder.entries.append(entry)
        self._maybe_save()

        # 维护映射
        self._signal_to_entry[sig_key] = entry

        # 如果是BUY且已经成交，更新买入成交价映射
        if signal.signal_type == "BUY" and entry.filled:
            self._entry_buy_fill_prices[signal.code] = entry.fill_price

        logger.info(f"[TAPE] Recorded {signal.signal_type} signal for "
                    f"{signal.code} @ {signal.price} → entry #{len(self.recorder.entries)}")
        return entry

    def update_from_trade(self, trade) -> object | None:
        """
        根据成交记录更新对应的纸带条目

        Args:
            trade: Trade 实例 (来自 AutoTrader)

        Returns:
            更新后的 TapeEntry, 如果没有匹配的信号则返回 None
        """
        # 查找对应的 TapeEntry
        entry = self._find_matching_entry(trade)
        if entry is None:
            logger.warning(f"[TAPE] No matching tape entry for trade "
                          f"{trade.trade_id} ({trade.code} {trade.side})")
            return None

        # 更新成交信息
        trade_to_tape_fill(entry, trade)

        # 记录佣金和股数到 context
        entry.context['commission'] = trade.commission
        entry.context['shares'] = trade.shares
        entry.context['trade_id'] = trade.trade_id
        entry.context['order_id'] = trade.order_id

        # 如果是SELL，需要买入成交价来计算盈亏
        buy_fill_price = 0.0
        if trade.side == "sell":
            buy_fill_price = self._entry_buy_fill_prices.get(trade.code, 0.0)
            # 同时计算实际盈亏
            if buy_fill_price > 0 and trade.shares > 0:
                # 简化PnL: (卖出价 - 买入价) * 股数
                entry.pnl = (trade.price - buy_fill_price) * trade.shares - trade.commission
                entry.pnl_pct = (trade.price - buy_fill_price) / buy_fill_price

        # 如果是BUY，更新买入成交价映射
        if trade.side == "buy":
            self._entry_buy_fill_prices[trade.code] = trade.price

        # 保存
        self._maybe_save()

        logger.info(f"[TAPE] Updated tape entry for trade {trade.trade_id} "
                    f"({trade.code} {trade.side} @ {trade.price})")
        return entry

    # --------------------------------------------------------
    # 批量保存 (Optimization P10-27-2)
    # --------------------------------------------------------

    def _maybe_save(self):
        """按需保存: 批量模式下达到阈值才保存, 否则立即保存"""
        self._pending_records += 1
        if not self._batch_save:
            # 非批量模式: 立即保存 (向后兼容)
            self.recorder._save()
        elif self._pending_records >= self._batch_size:
            self.recorder._save()
            self._pending_records = 0

    def flush(self):
        """
        强制保存所有待写记录
        
        在批量模式下, 应在程序退出或关键节点调用,
        确保所有记录已持久化到磁盘.
        """
        if self._pending_records > 0:
            self.recorder._save()
            self._pending_records = 0

    @property
    def pending_count(self) -> int:
        """返回待保存记录数"""
        return self._pending_records

    def get_open_positions(self) -> Dict[str, object]:
        """获取未平仓的买入条目 (未配对SELL的BUY)"""
        open_positions = {}
        for entry in self.recorder.entries:
            if entry.decision == "BUY" and entry.filled:
                if entry.exit_price == 0.0:  # 未平仓
                    open_positions[entry.code] = entry
        return open_positions

    def get_tape_summary(self, start_date: str = None, end_date: str = None):
        """获取纸带摘要 (委托给 TapeRecorder)"""
        return self.recorder.get_summary(start_date, end_date)

    def replay(self, start_date: str = None, end_date: str = None, code: str = None):
        """回放纸带记录 (委托给 TapeRecorder)"""
        return self.recorder.replay(start_date, end_date, code)

    def print_tape(self, start_date: str = None, end_date: str = None, code: str = None):
        """打印纸带 (委托给 TapeRecorder)"""
        self.recorder.print_tape(start_date, end_date, code)

    # --------------------------------------------------------
    # 内部方法
    # --------------------------------------------------------

    def _get_signal_key(self, signal) -> str:
        """生成信号唯一键 (用于去重)"""
        return f"{signal.code}_{signal.signal_type}_{signal.timestamp}"

    def _find_matching_entry(self, trade) -> object | None:
        """
        查找与成交记录匹配的 TapeEntry

        匹配规则:
        1. 代码匹配
        2. 决策类型匹配 (buy→BUY, sell→SELL)
        3. 优先最近的未成交条目
        """
        side_to_decision = {"buy": "BUY", "sell": "SELL"}
        target_decision = side_to_decision.get(trade.side.lower(), trade.side.upper())

        # 反向查找 (优先最近的)
        for entry in reversed(self.recorder.entries):
            if (entry.code == trade.code and
                entry.decision == target_decision and
                not entry.filled):
                return entry

        # 如果没有找到未成交的，找任何匹配的
        for entry in reversed(self.recorder.entries):
            if entry.code == trade.code and entry.decision == target_decision:
                return entry

        return None


# ============================================================
# 工具函数 (可独立使用)
# ============================================================

def signal_to_tape_decision(signal, prev_close: float = 0.0,
                            date: str = None, timestamp: str = None) -> object | None:
    """
    将 TradingSignal 转换为 TapeEntry

    Args:
        signal: TradingSignal 实例
        prev_close: 前收盘价
        date: 交易日期
        timestamp: 时间戳

    Returns:
        TapeEntry 实例, 或 None (如果是HOLD)
    """
    from core.trading.tape_reader import TapeEntry

    # HOLD 不转换
    if signal.signal_type == "HOLD":
        return None

    now = timestamp or datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    trade_date = date or datetime.now().strftime('%Y-%m-%d')

    # 解析信号原因: "MACD金叉，RSI超卖" → ["MACD金叉", "RSI超卖"]
    signals_list = []
    if signal.reason:
        for sep in ['，', ',', ' + ', '、']:
            if sep in signal.reason:
                signals_list = [s.strip() for s in signal.reason.split(sep) if s.strip()]
                break
    if not signals_list:
        signals_list = [signal.reason] if signal.reason else []

    # 构建上下文字典
    context = {}
    if signal.confidence is not None:
        context['confidence'] = signal.confidence
    if signal.strategy:
        context['strategy'] = signal.strategy
    if signal.target_price is not None:
        context['target_price'] = signal.target_price
    if signal.stop_loss is not None:
        context['stop_loss'] = signal.stop_loss
    if signal.position_size is not None:
        context['position_size'] = signal.position_size
    if signal.risk_level:
        context['risk_level'] = signal.risk_level
    if signal.volume_ratio is not None:
        context['volume_ratio'] = signal.volume_ratio
    if signal.indicator_count is not None:
        context['indicator_count'] = signal.indicator_count
    if signal.momentum_20d is not None:
        context['momentum_20d'] = signal.momentum_20d

    return TapeEntry(
        timestamp=now,
        date=trade_date,
        code=signal.code,
        decision=signal.signal_type,
        price=signal.price,
        prev_close=prev_close,
        signals=signals_list,
        rationale=signal.reason or f"{signal.strategy} 信号",
        context=context,
        expected_price=signal.price,
    )


def trade_to_tape_fill(entry, trade) -> None:
    """
    将 Trade 信息更新到 TapeEntry

    Args:
        entry: TapeEntry 实例 (会被就地修改)
        trade: Trade 实例
    """
    # 计算滑点: 成交价 vs 期望价
    slippage = trade.price - entry.expected_price
    slippage_pct = slippage / entry.expected_price if entry.expected_price != 0 else 0

    # 如果是卖出，记录为出场信息
    if trade.side == "sell":
        entry.exit_price = trade.price
        entry.exit_time = trade.timestamp
        # 持仓天数
        if entry.fill_time and trade.timestamp:
            try:
                from datetime import datetime
                fill_date = datetime.strptime(entry.fill_time.split()[0], '%Y-%m-%d')
                exit_date = datetime.strptime(trade.timestamp.split()[0], '%Y-%m-%d')
                entry.held_days = (exit_date - fill_date).days
            except (ValueError, IndexError):
                entry.held_days = 0

    # 更新成交信息
    entry.filled = True
    entry.fill_price = trade.price
    entry.fill_time = trade.timestamp
    entry.slippage = slippage
    entry.slippage_pct = slippage_pct


# ============================================================
# 全局单例 (惰性初始化)
# ============================================================

_global_bridge: Optional[TapeBridge] = None

def get_tape_bridge(tape_path: str = "logs/paper_tape.json") -> TapeBridge:
    """
    获取全局 TapeBridge 单例

    首次调用时创建，之后返回同一实例。
    适用于在多个模块间共享同一个纸带记录。

    Args:
        tape_path: 纸带文件路径 (仅首次调用生效)

    Returns:
        TapeBridge 实例
    """
    global _global_bridge
    if _global_bridge is None:
        _global_bridge = TapeBridge(tape_path=tape_path)
    return _global_bridge


def reset_tape_bridge():
    """重置全局 TapeBridge (主要用于测试)"""
    global _global_bridge
    _global_bridge = None


# ============================================================
# 自动交易增强装饰器 (可选使用)
# ============================================================

class TapeDecoratedTrader:
    """
    自动交易装饰器: 在 AutoTrader 上自动集成 TapeBridge

    使用方法:
        trader = AutoTrader(...)
        decorated = TapeDecoratedTrader(trader)
        decorated.execute_signal_with_tape(signal, prices)
        # 信号自动记录到纸带，成交自动更新纸带
    """

    def __init__(self, trader, bridge: TapeBridge = None):
        self.trader = trader
        self.bridge = bridge or get_tape_bridge()

    def execute_signal_with_tape(self, signal, prices, **kwargs) -> tuple:
        """
        执行信号并自动同步到纸带

        Args:
            signal: TradingSignal
            prices: {code: price}
            **kwargs: 传递给 AutoTrader.execute_signal 的额外参数

        Returns:
            (success, message, order_id) — 同 AutoTrader.execute_signal
        """
        # Step 1: 记录信号到纸带
        prev_close = prices.get(signal.code, signal.price * 0.99)
        self.bridge.record_signal(signal, prev_close=prev_close)

        # Step 2: 执行信号
        ok, msg, order_id = self.trader.execute_signal(signal, prices, **kwargs)

        # Step 3: 如果执行成功且有成交，更新纸带
        if ok and self.trader.trades:
            latest_trade = self.trader.trades[-1]
            if latest_trade.code == signal.code:
                self.bridge.update_from_trade(latest_trade)

        return ok, msg, order_id
