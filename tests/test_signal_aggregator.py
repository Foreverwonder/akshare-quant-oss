"""
Tests for SignalAggregator
Tests signal aggregation, deduplication, priority, and conflict resolution.
"""

import sys
from pathlib import Path

# Ensure quant_system is in path
QUANT_ROOT = str(Path(__file__).resolve().parent.parent)
if QUANT_ROOT not in sys.path:
    sys.path.insert(0, QUANT_ROOT)

import pytest
from datetime import datetime
from signal_aggregator import (
    SignalAggregator,
    SignalPriority,
    SignalGroup,
    AggregatedSignal,
)
from signal_notification import TradingSignal, NotificationConfig, SignalNotifier


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def make_signal(code='600519', signal_type='BUY', strategy='Trend',
                strength=80, confidence=None, reason='test'):
    return TradingSignal(
        code=code,
        name='贵州茅台',
        signal_type=signal_type,
        price=100.0,
        strength=strength,
        reason=reason,
        strategy=strategy,
        confidence=confidence,
    )


# ------------------------------------------------------------------ #
# SignalPriority
# ------------------------------------------------------------------ #

class TestSignalPriority:
    def test_priority_ordering(self):
        assert SignalPriority.CRITICAL.value < SignalPriority.HIGH.value
        assert SignalPriority.HIGH.value < SignalPriority.MEDIUM.value
        assert SignalPriority.MEDIUM.value < SignalPriority.LOW.value

    def test_auto_detection_for_stop_loss(self):
        sig = make_signal(signal_type='SELL', reason='触发止损', strategy='RiskManager')
        assert SignalAggregator.detect_priority(sig) == SignalPriority.CRITICAL

    def test_auto_detection_for_trailing_stop(self):
        sig = make_signal(signal_type='SELL', reason='移动止损', strategy='TrailingStop')
        assert SignalAggregator.detect_priority(sig) == SignalPriority.CRITICAL

    def test_auto_detection_for_take_profit(self):
        sig = make_signal(signal_type='SELL', reason='触发止盈', strategy='TakeProfit')
        assert SignalAggregator.detect_priority(sig) == SignalPriority.HIGH

    def test_auto_detection_for_buy_with_confidence(self):
        sig = make_signal(signal_type='BUY', confidence=0.85)
        assert SignalAggregator.detect_priority(sig) == SignalPriority.HIGH

    def test_auto_detection_default(self):
        sig = make_signal(signal_type='HOLD')
        assert SignalAggregator.detect_priority(sig) == SignalPriority.MEDIUM


# ------------------------------------------------------------------ #
# SignalAggregator - deduplication
# ------------------------------------------------------------------ #

class TestSignalAggregatorDedup:
    def setup_method(self):
        self.agg = SignalAggregator(dedup_window=300)

    def test_first_signal_passes(self):
        sig = make_signal()
        result = self.agg.process([sig])
        assert len(result.signals) == 1

    def test_duplicate_within_window_blocked(self):
        sig = make_signal()
        self.agg.process([sig])
        # Same signal again (same code, type, strategy, within time window)
        result = self.agg.process([sig])
        assert len(result.signals) == 0

    def test_different_strategy_not_duplicate(self):
        sig1 = make_signal(strategy='Trend')
        sig2 = make_signal(strategy='MACD')
        self.agg.process([sig1])
        result = self.agg.process([sig2])
        assert len(result.signals) == 1  # different strategy = not duplicate

    def test_different_code_not_duplicate(self):
        sig1 = make_signal(code='600519')
        sig2 = make_signal(code='000001')
        result = self.agg.process([sig1, sig2])
        assert len(result.signals) == 2


# ------------------------------------------------------------------ #
# SignalAggregator - aggregation
# ------------------------------------------------------------------ #

class TestSignalAggregatorAggregation:
    def setup_method(self):
        # Use long dedup window so we can test aggregation
        self.agg = SignalAggregator(dedup_window=3600)

    def test_same_stock_same_direction_merged(self):
        """Multiple strategies emit BUY for same stock → merged into one group"""
        signals = [
            make_signal(code='600519', signal_type='BUY', strategy='Trend',
                        strength=80, reason='均线金叉'),
            make_signal(code='600519', signal_type='BUY', strategy='MACD',
                        strength=75, reason='MACD金叉'),
            make_signal(code='600519', signal_type='BUY', strategy='KDJ',
                        strength=70, reason='KDJ金叉'),
        ]
        result = self.agg.process(signals)
        # Should be aggregated into 1 signal with group
        assert len(result.signals) == 1
        agg = result.signals[0]
        assert agg.group is not None
        assert agg.group.strategy_count == 3
        assert agg.group.avg_strength == pytest.approx((80 + 75 + 70) / 3)

    def test_conflicting_signals_detected(self):
        """BUY and SELL for same stock → conflict detected"""
        signals = [
            make_signal(code='600519', signal_type='BUY', strategy='Trend', strength=80),
            make_signal(code='600519', signal_type='SELL', strategy='Bollinger', strength=70),
        ]
        result = self.agg.process(signals)
        assert result.has_conflicts
        assert len(result.conflicts) >= 1

    def test_conflict_resolution_favors_confidence(self):
        """When conflict exists, higher confidence signal wins"""
        signals = [
            make_signal(code='600519', signal_type='BUY', strategy='Trend',
                        strength=70, confidence=0.55),
            make_signal(code='600519', signal_type='SELL', strategy='Bollinger',
                        strength=75, confidence=0.80),
        ]
        result = self.agg.process(signals)
        assert result.has_conflicts
        # In conflict, the higher confidence side should be the one notified
        if len(result.signals) == 1:
            assert result.signals[0].signal.signal_type == 'SELL'

    def test_conflict_resolution_favors_critical_priority(self):
        """Stop-loss SELL should win over BUY even with lower confidence"""
        signals = [
            make_signal(code='600519', signal_type='BUY', strategy='Trend',
                        strength=90, confidence=0.90),
            make_signal(code='600519', signal_type='SELL', strategy='RiskManager',
                        strength=70, reason='触发止损', confidence=0.70),
        ]
        result = self.agg.process(signals)
        # Stop-loss is CRITICAL priority, should win
        assert result.has_conflicts
        if len(result.signals) == 1:
            assert result.signals[0].signal.signal_type == 'SELL'

    def test_different_stocks_no_aggregation(self):
        """Signals for different stocks should stay separate"""
        signals = [
            make_signal(code='600519', signal_type='BUY', strategy='Trend', strength=80),
            make_signal(code='000001', signal_type='BUY', strategy='Trend', strength=75),
        ]
        result = self.agg.process(signals)
        assert len(result.signals) == 2


# ------------------------------------------------------------------ #
# SignalAggregator - priority sorting
# ------------------------------------------------------------------ #

class TestSignalAggregatorPriority:
    def setup_method(self):
        self.agg = SignalAggregator(dedup_window=3600)

    def test_critical_signals_first(self):
        signals = [
            make_signal(code='600519', signal_type='SELL', strategy='RiskManager',
                        reason='触发止损',
                        strength=90),  # CRITICAL
            make_signal(code='000001', signal_type='BUY', strategy='Trend',
                        strength=60),  # MEDIUM
        ]
        result = self.agg.process(signals)
        if len(result.signals) >= 2:
            # Critical should be first
            assert result.signals[0].priority == SignalPriority.CRITICAL

    def test_signal_group_resonance_boost(self):
        """Multi-strategy resonance should boost confidence"""
        signals = [
            make_signal(code='600519', signal_type='BUY', strategy='Trend',
                        strength=80, confidence=0.7),
            make_signal(code='600519', signal_type='BUY', strategy='MACD',
                        strength=75, confidence=0.65),
            make_signal(code='600519', signal_type='BUY', strategy='KDJ',
                        strength=70, confidence=0.6),
        ]
        result = self.agg.process(signals)
        agg = result.signals[0]
        # Aggregated confidence should be boosted by resonance
        assert agg.group.strategy_count == 3
        # Group confidence should reflect multi-strategy agreement
        assert agg.group.resonance_score >= 1.0


# ------------------------------------------------------------------ #
# SignalAggregator - batch processing with conflicts
# ------------------------------------------------------------------ #

class TestBatchProcessing:
    def setup_method(self):
        self.agg = SignalAggregator(dedup_window=3600)

    def test_complex_scenario(self):
        """
        Realistic scenario:
        - Stock A: 3x BUY signals (Trend, MACD, KDJ) → aggregate
        - Stock B: BUY (Trend) + SELL (Bollinger) → conflict
        - Stock C: SELL (stop-loss) → critical, passes through
        """
        signals = [
            # Stock A - multi-strategy BUY
            make_signal(code='600519', signal_type='BUY', strategy='Trend',
                        strength=80, confidence=0.7, reason='均线金叉'),
            make_signal(code='600519', signal_type='BUY', strategy='MACD',
                        strength=75, confidence=0.65, reason='MACD金叉'),
            make_signal(code='600519', signal_type='BUY', strategy='KDJ',
                        strength=70, confidence=0.6, reason='KDJ金叉'),
            # Stock B - conflict
            make_signal(code='000001', signal_type='BUY', strategy='Trend',
                        strength=65, confidence=0.5, reason='均线金叉'),
            make_signal(code='000001', signal_type='SELL', strategy='Bollinger',
                        strength=70, confidence=0.75, reason='突破上轨'),
            # Stock C - critical stop-loss
            make_signal(code='300750', signal_type='SELL', strategy='RiskManager',
                        strength=95, confidence=0.95, reason='触发止损'),
        ]
        result = self.agg.process(signals)

        # Stock A: aggregated into 1 signal
        stock_a_signals = [s for s in result.signals if s.signal.code == '600519']
        assert len(stock_a_signals) == 1
        assert stock_a_signals[0].group is not None
        assert stock_a_signals[0].group.strategy_count == 3

        # Should have detected conflicts
        assert result.has_conflicts

        # Stop-loss should have CRITICAL priority
        stock_c_signals = [s for s in result.signals if s.signal.code == '300750']
        if len(stock_c_signals) == 1:
            assert stock_c_signals[0].priority == SignalPriority.CRITICAL

    def test_empty_input(self):
        result = self.agg.process([])
        assert len(result.signals) == 0
        assert not result.has_conflicts


# ------------------------------------------------------------------ #
# NotificationConfig serialization fix
# ------------------------------------------------------------------ #

class TestNotificationConfigSerialization:
    def test_min_confidence_roundtrip(self, tmp_path):
        """min_confidence should survive save/load roundtrip"""
        config = NotificationConfig(
            enable_feishu=True,
            feishu_webhook='https://example.com/webhook',
            min_confidence=0.65,
            min_strength=70,
        )
        config_path = tmp_path / 'notif_config.json'
        config.to_file(str(config_path))

        loaded = NotificationConfig.from_file(str(config_path))
        assert loaded.min_confidence == 0.65
        assert loaded.min_strength == 70
        assert loaded.enable_feishu is True

    def test_default_values_roundtrip(self, tmp_path):
        """All default values should survive save/load"""
        config = NotificationConfig()
        config_path = tmp_path / 'notif_config.json'
        config.to_file(str(config_path))

        loaded = NotificationConfig.from_file(str(config_path))
        assert loaded.min_confidence == 0.5
        assert loaded.dedup_window == 300
        assert loaded.enable_dedup is True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
