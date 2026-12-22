"""
Test tape integration — 实盘信号通知与纸带测试集成

Tests the integration between:
- signal_notification.py (TradingSignal + SignalNotifier)
- auto_trading.py (AutoTrader + Order + Trade)
- core/trading/tape_reader.py (TapeRecorder + TapeEntry)

via the new tape_integration.py module (TapeBridge).
"""

import pytest
import json
import sys
import tempfile
import os
from pathlib import Path
from datetime import datetime
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

# Import all three components + the integration bridge
from signal_notification import TradingSignal, SignalNotifier, NotificationConfig
from auto_trading import AutoTrader, TradingHours, Order, Trade, OrderSide
from core.trading.tape_reader import TapeRecorder, TapeEntry
from core.trading.tape_integration import (
    TapeBridge,
    signal_to_tape_decision,
    trade_to_tape_fill,
    get_tape_bridge,
    reset_tape_bridge,
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def tmp_tape_path(tmp_path):
    """提供临时纸带文件路径"""
    return str(tmp_path / "integration_tape.json")


@pytest.fixture
def recorder(tmp_tape_path):
    """提供 TapeRecorder 实例"""
    return TapeRecorder(tape_path=tmp_tape_path)


@pytest.fixture
def bridge(tmp_tape_path):
    """提供 TapeBridge 实例"""
    return TapeBridge(tape_path=tmp_tape_path)


@pytest.fixture
def mock_notifier():
    """提供 mock SignalNotifier"""
    return MagicMock(spec=SignalNotifier)


@pytest.fixture
def mock_capital_manager():
    """提供 mock LiveCapitalManager"""
    cm = MagicMock()
    cm.cash = 100000.0
    cm.reserved_cash = 5000.0
    cm.positions = {}
    cm.account_status.value = "normal"
    cm.can_buy.return_value = (True, "OK")
    cm.execute_buy.return_value = (True, "买入成功")
    cm.execute_sell.return_value = (True, "卖出成功", 500.0)
    return cm


# ============================================================
# TestTapeBridge — core functionality
# ============================================================

class TestTapeBridge:
    """TapeBridge core functionality tests"""

    def test_init_creates_recorder(self, bridge, tmp_tape_path):
        """TapeBridge should create and own a TapeRecorder"""
        assert bridge.recorder is not None
        assert isinstance(bridge.recorder, TapeRecorder)

    def test_init_empty_tape(self, bridge):
        """New bridge should start with empty tape"""
        assert len(bridge.recorder.entries) == 0
        assert len(bridge._signal_to_entry) == 0

    def test_record_signal_buy(self, bridge):
        """Recording a BUY signal should create a BUY TapeEntry"""
        signal = TradingSignal(
            code='600519', name='贵州茅台', signal_type='BUY',
            price=1800.0, strength=85.0, reason='MACD金叉',
            strategy='MACD+RSI', confidence=0.75, position_size=0.15,
        )

        entry = bridge.record_signal(signal, prev_close=1780.0)

        assert entry is not None
        assert entry.code == '600519'
        assert entry.decision == 'BUY'
        assert entry.price == 1800.0
        assert 'MACD金叉' in entry.rationale
        assert len(bridge.recorder.entries) == 1
        # Signal-to-entry mapping
        sig_key = bridge._get_signal_key(signal)
        assert sig_key in bridge._signal_to_entry
        assert bridge._signal_to_entry[sig_key] is entry

    def test_record_signal_sell(self, bridge):
        """Recording a SELL signal should create a SELL TapeEntry"""
        signal = TradingSignal(
            code='000001', name='平安银行', signal_type='SELL',
            price=12.5, strength=70.0, reason='均线死叉',
            strategy='MA_Cross', confidence=0.6,
        )

        entry = bridge.record_signal(signal, prev_close=12.8)

        assert entry.decision == 'SELL'
        assert entry.code == '000001'
        assert entry.price == 12.5

    def test_record_signal_hold(self, bridge):
        """HOLD signal should NOT create a tape entry (noise reduction)"""
        signal = TradingSignal(
            code='600036', name='招商银行', signal_type='HOLD',
            price=35.0, strength=10.0, reason='观望',
            strategy='MA_Cross', confidence=0.2,
        )

        entry = bridge.record_signal(signal, prev_close=34.8)

        assert entry is None
        assert len(bridge.recorder.entries) == 0

    def test_record_signal_with_context(self, bridge):
        """Signal context (confidence, target_price, stop_loss) should be saved"""
        signal = TradingSignal(
            code='000858', name='五粮液', signal_type='BUY',
            price=150.0, strength=90.0, reason='底部放量突破',
            strategy='VolumeBreakout', confidence=0.85,
            target_price=180.0, stop_loss=140.0,
            position_size=0.2, risk_level='LOW',
        )

        entry = bridge.record_signal(signal, prev_close=145.0)

        assert entry is not None
        assert entry.context.get('confidence') == 0.85
        assert entry.context.get('target_price') == 180.0
        assert entry.context.get('stop_loss') == 140.0
        assert entry.context.get('position_size') == 0.2
        assert entry.context.get('risk_level') == 'LOW'
        assert entry.context.get('strategy') == 'VolumeBreakout'

    def test_signal_to_entry_idempotent(self, bridge):
        """Recording the same signal twice should only create one entry"""
        signal = TradingSignal(
            code='600519', name='贵州茅台', signal_type='BUY',
            price=1800.0, strength=85.0, reason='MACD金叉',
            strategy='MACD',
        )

        entry1 = bridge.record_signal(signal, prev_close=1780.0)
        entry2 = bridge.record_signal(signal, prev_close=1780.0)

        # Both calls should return the same entry object
        assert entry1 is entry2
        assert len(bridge.recorder.entries) == 1


class TestSignalToTapeDecision:
    """signal_to_tape_decision() standalone function tests"""

    def test_buy_signal(self):
        """signal_to_tape_decision() for BUY"""
        signal = TradingSignal(
            code='601318', name='中国平安', signal_type='BUY',
            price=50.0, strength=88.0, reason='政策利好',
            strategy='Policy', confidence=0.8,
        )

        entry = signal_to_tape_decision(signal, prev_close=49.0)

        assert entry.code == '601318'
        assert entry.decision == 'BUY'
        assert entry.price == 50.0
        assert entry.expected_price == 50.0
        assert entry.context['confidence'] == 0.8
        assert entry.context['strategy'] == 'Policy'

    def test_sell_signal(self):
        """signal_to_tape_decision() for SELL"""
        signal = TradingSignal(
            code='600030', name='中信证券', signal_type='SELL',
            price=22.0, strength=65.0, reason='高位放量',
            strategy='Volume', confidence=0.55,
        )

        entry = signal_to_tape_decision(signal, prev_close=23.0)

        assert entry.decision == 'SELL'
        assert entry.price == 22.0

    def test_hold_signal_returns_none(self):
        """signal_to_tape_decision() should return None for HOLD"""
        signal = TradingSignal(
            code='000001', name='平安银行', signal_type='HOLD',
            price=12.0, strength=5.0, reason='无信号',
            strategy='MA', confidence=0.1,
        )

        entry = signal_to_tape_decision(signal, prev_close=12.0)
        assert entry is None

    def test_no_confidence_defaults(self):
        """signal without confidence still works"""
        signal = TradingSignal(
            code='600519', name='贵州茅台', signal_type='BUY',
            price=1800.0, strength=85.0, reason='MACD',
            strategy='MACD',
        )

        entry = signal_to_tape_decision(signal, prev_close=1780.0)

        assert entry.decision == 'BUY'
        assert entry.expected_price == 1800.0
        assert entry.context.get('strategy') == 'MACD'


class TestTradeToTapeFill:
    """Trade execution → tape fill update tests"""

    def test_trade_to_tape_fill_buy(self, bridge):
        """A BUY Trade should update the corresponding TapeEntry with fill info"""
        # Step 1: Record signal first
        signal = TradingSignal(
            code='600519', name='贵州茅台', signal_type='BUY',
            price=1800.0, strength=85.0, reason='MACD金叉',
            strategy='MACD', confidence=0.75,
        )
        entry = bridge.record_signal(signal, prev_close=1780.0)
        assert entry.filled is False

        # Step 2: Simulate trade execution with slight slippage
        trade = Trade(
            trade_id='T001', order_id='A001',
            code='600519', name='贵州茅台', side='buy',
            price=1801.5, shares=100,
            amount=180150.0, commission=54.05,
            timestamp='2026-04-03 10:30:00',
        )

        fill_entry = bridge.update_from_trade(trade)

        assert fill_entry is not None
        assert fill_entry.filled is True
        assert fill_entry.fill_price == 1801.5
        assert fill_entry.fill_time == '2026-04-03 10:30:00'
        assert abs(fill_entry.slippage - 1.5) < 1e-9
        assert abs(fill_entry.slippage_pct - 1.5/1800.0) < 1e-6

    def test_trade_to_tape_fill_sell(self, bridge):
        """A SELL Trade should update the corresponding SELL TapeEntry"""
        signal = TradingSignal(
            code='000001', name='平安银行', signal_type='SELL',
            price=12.5, strength=70.0, reason='均线死叉',
            strategy='MA_Cross', confidence=0.6,
        )
        entry = bridge.record_signal(signal, prev_close=12.8)

        trade = Trade(
            trade_id='T002', order_id='A002',
            code='000001', name='平安银行', side='sell',
            price=12.4, shares=800,
            amount=9920.0, commission=29.76,
            timestamp='2026-04-03 14:00:00',
        )

        fill_entry = bridge.update_from_trade(trade)

        assert fill_entry is not None
        assert fill_entry.filled is True
        assert fill_entry.fill_price == 12.4

    def test_trade_no_matching_signal(self, bridge):
        """Trade with no matching signal should be skipped gracefully"""
        trade = Trade(
            trade_id='T999', order_id='A999',
            code='999999', name='Unknown', side='buy',
            price=10.0, shares=100,
            amount=1000.0, commission=3.0,
            timestamp='2026-04-03 10:00:00',
        )

        fill_entry = bridge.update_from_trade(trade)
        assert fill_entry is None

    def test_trade_fill_has_commission_and_shares(self, bridge):
        """Commission and shares should be recorded in entry context"""
        signal = TradingSignal(
            code='600519', name='贵州茅台', signal_type='BUY',
            price=1800.0, strength=85.0, reason='test',
            strategy='test', confidence=0.7,
        )
        bridge.record_signal(signal, prev_close=1780.0)

        trade = Trade(
            trade_id='T003', order_id='A003',
            code='600519', name='贵州茅台', side='buy',
            price=1800.0, shares=100,
            amount=180000.0, commission=54.0,
            timestamp='2026-04-03 10:00:00',
        )

        entry = bridge.update_from_trade(trade)
        assert entry is not None
        assert entry.context.get('commission', 0) == 54.0
        assert entry.context.get('shares', 0) == 100


class TestEndToEndFlow:
    """Full signal → tape → trade → tape flow"""

    def test_buy_signal_then_fill(self, bridge):
        """Full lifecycle: BUY signal → record → trade → fill update"""
        signal = TradingSignal(
            code='601398', name='工商银行', signal_type='BUY',
            price=5.5, strength=80.0, reason='估值修复',
            strategy='ValueInvest', confidence=0.7,
            target_price=6.2, stop_loss=5.0,
        )
        entry = bridge.record_signal(signal, prev_close=5.4)
        assert entry.decision == 'BUY'
        assert entry.filled is False
        assert entry.expected_price == 5.5

        # Trade executes 1 minute later with slippage
        trade = Trade(
            trade_id='T100', order_id='O100',
            code='601398', name='工商银行', side='buy',
            price=5.52, shares=1000,
            amount=5520.0, commission=16.56,
            timestamp='2026-04-03 10:01:00',
        )
        filled = bridge.update_from_trade(trade)

        assert filled.filled is True
        assert filled.fill_price == pytest.approx(5.52)
        assert filled.exit_price == 0.0  # not exited yet
        assert filled.slippage == pytest.approx(0.02)

    def test_buy_hold_sell_cycle(self, bridge):
        """
        Complete trading cycle: BUY → fill → SELL → fill
        Verifies pnl_pct calculation
        """
        # Buy
        buy_signal = TradingSignal(
            code='000858', name='五粮液', signal_type='BUY',
            price=150.0, strength=90.0, reason='放量突破',
            strategy='Breakout', confidence=0.85,
        )
        buy_entry = bridge.record_signal(buy_signal, prev_close=145.0)
        assert buy_entry.decision == 'BUY'

        buy_trade = Trade(
            trade_id='T200', order_id='O200',
            code='000858', name='五粮液', side='buy',
            price=150.2, shares=100,
            amount=15020.0, commission=45.06,
            timestamp='2026-04-03 10:00:00',
        )
        buy_filled = bridge.update_from_trade(buy_trade)
        assert buy_filled.fill_price == 150.2

        # Store buy fill price for later PnL calc
        bridge._entry_buy_fill_prices['000858'] = 150.2

        # Sell
        sell_signal = TradingSignal(
            code='000858', name='五粮液', signal_type='SELL',
            price=160.0, strength=75.0, reason='止盈',
            strategy='Breakout', confidence=0.7,
        )
        sell_entry = bridge.record_signal(sell_signal, prev_close=158.0)
        assert sell_entry.decision == 'SELL'

        sell_trade = Trade(
            trade_id='T201', order_id='O201',
            code='000858', name='五粮液', side='sell',
            price=160.5, shares=100,
            amount=16050.0, commission=48.15,
            timestamp='2026-04-05 14:30:00',
        )
        sell_filled = bridge.update_from_trade(sell_trade)

        assert sell_filled.filled is True
        assert sell_filled.exit_price == 160.5
        assert sell_filled.exit_time == '2026-04-05 14:30:00'
        assert sell_filled.fill_price == 160.5
        # PnL% should be positive: (160.5 - 150.2) / 150.2
        assert sell_filled.pnl_pct > 0

    def test_tape_replay_after_integration(self, bridge):
        """After recording multiple signals+trades, replay should return all"""
        for i, (code, sig_type, price) in enumerate([
            ('600519', 'BUY', 1800),
            ('000001', 'BUY', 12),
            ('600519', 'SELL', 1850),
        ]):
            signal = TradingSignal(
                code=code, name=code, signal_type=sig_type,
                price=price, strength=80.0, reason=f'test{i}',
                strategy='test', confidence=0.7,
            )
            bridge.record_signal(signal, prev_close=price - 1)
            trade = Trade(
                trade_id=f'T{i}', order_id=f'O{i}',
                code=code, name=code, side=sig_type.lower(),
                price=price, shares=100,
                amount=price * 100, commission=3.0,
                timestamp='2026-04-03 10:00:00',
            )
            bridge.update_from_trade(trade)

        replay = bridge.recorder.replay(code='600519')
        assert len(replay) == 2  # BUY + SELL

        all_replay = bridge.recorder.replay()
        assert len(all_replay) == 3

    def test_tape_summary_after_integration(self, bridge):
        """get_summary() should accurately reflect integrated tape data"""
        signal = TradingSignal(
            code='A', name='A', signal_type='BUY',
            price=100.0, strength=80.0, reason='test',
            strategy='test', confidence=0.7,
        )
        bridge.record_signal(signal, prev_close=99.0)
        trade = Trade(
            trade_id='T1', order_id='O1', code='A', name='A',
            side='buy', price=100.0, shares=100,
            amount=10000.0, commission=30.0,
            timestamp='2026-04-03 10:00:00',
        )
        bridge.update_from_trade(trade)

        summary = bridge.recorder.get_summary()
        assert summary.total_decisions == 1
        assert summary.buy_count == 1
        assert summary.filled_count == 1


class TestAutoTraderTapeIntegration:
    """Tests that TapeBridge can be used with AutoTrader"""

    def test_autotrader_with_bridge(self, mock_capital_manager, tmp_tape_path):
        """AutoTester can have TapeBridge injected"""
        bridge = TapeBridge(tape_path=tmp_tape_path)

        # Use 24h trading hours so tests work anytime
        always_on_hours = TradingHours(
            morning_start="00:00", morning_end="23:59",
            afternoon_start="00:00", afternoon_end="23:59"
        )

        trader = AutoTrader(
            capital_manager=mock_capital_manager,
            notifier=MagicMock(),
            trading_hours=always_on_hours,
        )
        trader.config['enable_trading'] = False  # simulation mode

        # Inject tape bridge
        trader.tape_bridge = bridge

        # Create and execute a signal
        signal = TradingSignal(
            code='600036', name='招商银行', signal_type='BUY',
            price=35.0, strength=80.0, reason='技术突破',
            strategy='MA_Cross', confidence=0.75, position_size=0.2,
        )

        ok, msg, order_id = trader.execute_signal(signal, {'600036': 35.0})
        assert ok is True

        # The bridge can record this signal
        entry = bridge.record_signal(signal, prev_close=34.5)
        assert entry is not None
        assert entry.decision == 'BUY'
        assert entry.code == '600036'

    def test_full_autotrader_to_tape_flow(self, mock_capital_manager, tmp_tape_path):
        """
        Full pipeline: Signal → AutoTrader.execute_signal → Trade → TapeBridge
        """
        bridge = TapeBridge(tape_path=tmp_tape_path)
        # Use 24h trading hours so tests work anytime
        always_on_hours = TradingHours(
            morning_start="00:00", morning_end="23:59",
            afternoon_start="00:00", afternoon_end="23:59"
        )
        trader = AutoTrader(
            capital_manager=mock_capital_manager,
            notifier=MagicMock(),
            trading_hours=always_on_hours,
        )

        signal = TradingSignal(
            code='000001', name='平安银行', signal_type='BUY',
            price=12.0, strength=85.0, reason='策略信号',
            strategy='MultiFactor', confidence=0.8, position_size=0.1,
        )

        # Step 1: Execute signal through AutoTrader
        ok, msg, order_id = trader.execute_signal(signal, {'000001': 12.0})
        assert ok is True, msg
        assert order_id != ''

        # Step 2: Record signal in tape
        entry = bridge.record_signal(signal, prev_close=11.8)

        # Step 3: Verify trade was created by AutoTrader
        assert len(trader.trades) == 1
        trade = trader.trades[0]
        assert trade.code == '000001'
        assert trade.price == 12.0

        # Step 4: Update tape from the trade
        fill_entry = bridge.update_from_trade(trade)
        assert fill_entry is not None
        assert fill_entry.filled is True
        assert fill_entry.fill_price == 12.0

        # Step 5: Verify summary
        summary = bridge.recorder.get_summary()
        assert summary.total_decisions == 1
        assert summary.buy_count == 1
        assert summary.filled_count == 1


class TestGlobalTapeBridge:
    """Test get_tape_bridge() singleton and reset_tape_bridge()"""

    def setup_method(self, method):
        """Ensure clean slate before each test"""
        reset_tape_bridge()

    def teardown_method(self, method):
        reset_tape_bridge()

    def test_get_bridge_creates_default(self, tmp_path):
        """get_tape_bridge() should create a bridge if none exists"""
        tape_file = str(tmp_path / "bridge1.json")
        bridge = get_tape_bridge(tape_path=tape_file)
        assert bridge is not None
        assert isinstance(bridge, TapeBridge)

    def test_get_bridge_returns_same_instance(self, tmp_path):
        """get_tape_bridge() should always return the same instance"""
        tape_file = str(tmp_path / "bridge2.json")
        b1 = get_tape_bridge(tape_path=tape_file)
        b2 = get_tape_bridge(tape_path=tape_file)
        assert b1 is b2

    def test_reset_creates_new_bridge(self, tmp_path):
        """reset_tape_bridge() should create a new bridge instance"""
        tape_file = str(tmp_path / "bridge3.json")
        b1 = get_tape_bridge(tape_path=tape_file)
        reset_tape_bridge()
        b2 = get_tape_bridge(tape_path=tape_file)
        assert b1 is not b2

    def test_bridge_persists_signal_across_get(self, tmp_path):
        """Signals recorded via get_tape_bridge() should persist"""
        tape_file = str(tmp_path / "bridge4.json")
        bridge = get_tape_bridge(tape_path=tape_file)
        signal = TradingSignal(
            code='600036', name='招商银行', signal_type='BUY',
            price=35.0, strength=80.0, reason='test',
            strategy='test',
        )
        bridge.record_signal(signal, prev_close=34.5)
        expected_count = len(bridge.recorder.entries)

        # Get same bridge again
        bridge2 = get_tape_bridge(tape_path=tape_file)
        assert bridge2 is bridge  # same singleton instance
        assert len(bridge2.recorder.entries) == expected_count


class TestTapeIntegrationPersistence:
    """Test that integrated tape data survives save/load cycles"""

    def test_signal_then_reload(self, tmp_tape_path):
        """Signal → save → reload → signal still there"""
        bridge = TapeBridge(tape_path=tmp_tape_path)

        signal = TradingSignal(
            code='600519', name='贵州茅台', signal_type='BUY',
            price=1800.0, strength=85.0, reason='MACD金叉',
            strategy='MACD', confidence=0.75,
        )
        entry = bridge.record_signal(signal, prev_close=1780.0)

        # Load new bridge pointing to same file
        bridge2 = TapeBridge(tape_path=tmp_tape_path)
        assert len(bridge2.recorder.entries) == 1
        loaded = bridge2.recorder.entries[0]
        assert loaded.code == '600519'
        assert loaded.decision == 'BUY'
        assert loaded.price == 1800.0
        assert loaded.context.get('confidence') == 0.75

    def test_signal_and_fill_then_reload(self, tmp_tape_path):
        """Signal → fill → save → reload → filled entry correct"""
        bridge = TapeBridge(tape_path=tmp_tape_path)

        signal = TradingSignal(
            code='000001', name='平安银行', signal_type='BUY',
            price=12.0, strength=70.0, reason='test',
            strategy='test',
        )
        bridge.record_signal(signal, prev_close=11.8)
        trade = Trade(
            trade_id='T1', order_id='O1',
            code='000001', name='平安银行', side='buy',
            price=12.05, shares=1000,
            amount=12050.0, commission=36.15,
            timestamp='2026-04-03 10:00:00',
        )
        bridge.update_from_trade(trade)

        # Reload
        bridge2 = TapeBridge(tape_path=tmp_tape_path)
        entry = bridge2.recorder.entries[0]
        assert entry.filled is True
        assert entry.fill_price == 12.05
        assert entry.slippage == pytest.approx(0.05)
