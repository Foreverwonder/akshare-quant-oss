"""
Test tape reader / paper trading mechanism
"""
import pytest
import json
import os
import tempfile
from pathlib import Path
import sys
from datetime import datetime
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.trading.tape_reader import TapeRecorder, TapeEntry, TapeSummary, DecisionType


class TestTapeRecorder:
    """TapeRecorder basic tests"""

    @pytest.fixture
    def recorder(self, tmp_path):
        tape_file = str(tmp_path / "test_tape.json")
        return TapeRecorder(tape_path=tape_file)

    def test_init_empty(self, recorder):
        assert len(recorder.entries) == 0
        assert len(recorder.rejected) == 0

    def test_record_buy_decision(self, recorder):
        entry = recorder.record_decision(
            code="600519",
            decision="BUY",
            price=110.0,
            prev_close=108.0,
            signals=["MA_CROSS", "MOMENTUM"],
            rationale="均线金叉 + 动量增强"
        )
        assert entry.code == "600519"
        assert entry.decision == "BUY"
        assert entry.price == 110.0
        assert entry.filled is False
        assert len(recorder.entries) == 1

    def test_record_sell_decision(self, recorder):
        entry = recorder.record_decision(
            code="600519",
            decision="SELL",
            price=115.0,
            prev_close=110.0,
            signals=["RSI_OVERBOUGHT"],
            rationale="RSI超买卖出"
        )
        assert entry.decision == "SELL"
        assert len(recorder.entries) == 1

    def test_record_hold(self, recorder):
        entry = recorder.record_decision(
            code="000001",
            decision="HOLD",
            price=16.5,
            prev_close=16.3,
            signals=[],
            rationale="持续持有"
        )
        assert entry.decision == "HOLD"

    def test_update_fill(self, recorder):
        entry = recorder.record_decision(
            code="600519", decision="BUY", price=100.0,
            prev_close=99.0, signals=["MA_CROSS"], rationale="test"
        )
        recorder.update_fill(entry, fill_price=100.5, pnl=50.0,
                           exit_price=105.0, exit_time="2026-04-05")
        assert entry.filled is True
        assert entry.fill_price == 100.5
        assert entry.pnl == 50.0
        assert entry.exit_price == 105.0

    def test_slippage_calculation(self, recorder):
        entry = recorder.record_decision(
            code="600519", decision="BUY", price=100.0,
            prev_close=99.0, signals=["MA_CROSS"], rationale="test",
            expected_price=100.0
        )
        recorder.update_fill(entry, fill_price=100.3)
        assert entry.slippage == pytest.approx(0.3, abs=1e-9)
        assert entry.slippage_pct == pytest.approx(0.003, abs=1e-9)

    def test_replay_all(self, recorder):
        recorder.record_decision(
            code="A", decision="BUY", price=10.0,
            prev_close=9.0, signals=["S1"], rationale="r1", date="2026-04-01"
        )
        recorder.record_decision(
            code="B", decision="BUY", price=20.0,
            prev_close=19.0, signals=["S2"], rationale="r2", date="2026-04-02"
        )
        results = recorder.replay()
        assert len(results) == 2

    def test_replay_by_code(self, recorder):
        recorder.record_decision(
            code="600519", decision="BUY", price=110.0,
            prev_close=108.0, signals=["S1"], rationale="r1", date="2026-04-01"
        )
        recorder.record_decision(
            code="000001", decision="BUY", price=16.0,
            prev_close=15.0, signals=["S2"], rationale="r2", date="2026-04-01"
        )
        results = recorder.replay(code="600519")
        assert len(results) == 1
        assert results[0].code == "600519"

    def test_replay_by_date(self, recorder):
        recorder.record_decision(
            code="A", decision="BUY", price=10.0,
            prev_close=9.0, signals=[], rationale="r", date="2026-04-01"
        )
        recorder.record_decision(
            code="A", decision="BUY", price=11.0,
            prev_close=10.0, signals=[], rationale="r", date="2026-04-05"
        )
        recorder.record_decision(
            code="A", decision="SELL", price=12.0,
            prev_close=11.0, signals=[], rationale="r", date="2026-04-10"
        )
        results = recorder.replay(start_date="2026-04-03", end_date="2026-04-07")
        assert len(results) == 1
        assert results[0].date == "2026-04-05"

    def test_record_rejected(self, recorder):
        recorder.record_rejected("600519", "涨停，无法买入", price=11.0, date="2026-04-01")
        assert len(recorder.rejected) == 1
        assert recorder.rejected[0]["code"] == "600519"
        assert "涨停" in recorder.rejected[0]["reason"]

    def test_save_and_load(self, tmp_path):
        tape_file = str(tmp_path / "test_tape.json")
        rec = TapeRecorder(tape_path=tape_file)
        rec.record_decision(
            code="600519", decision="BUY", price=110.0,
            prev_close=108.0, signals=["S1"], rationale="r1"
        )
        rec.record_rejected("000001", "跌停", price=9.0)

        # Reload
        rec2 = TapeRecorder(tape_path=tape_file)
        assert len(rec2.entries) == 1
        assert len(rec2.rejected) == 1

    def test_invalid_json_load(self, tmp_path):
        tape_file = str(tmp_path / "test_tape.json")
        with open(tape_file, 'w') as f:
            f.write("{invalid json")

        rec = TapeRecorder(tape_path=tape_file)
        assert len(rec.entries) == 0
        assert len(rec.rejected) == 0

    def test_persistence_atomic_write(self, tmp_path):
        tape_file = str(tmp_path / "test_tape.json")
        rec = TapeRecorder(tape_path=tape_file)
        rec.record_decision(
            code="600519", decision="BUY", price=110.0,
            prev_close=108.0, signals=["S1"], rationale="r1"
        )
        # Temporary file should be cleaned up
        tmp_files = list(Path(tmp_path).glob("*.tmp"))
        assert len(tmp_files) == 0

    def test_summary_empty(self, recorder):
        summary = recorder.get_summary()
        assert summary.total_decisions == 0
        assert summary.win_rate == 0.0

    def test_summary_with_data(self, recorder):
        # BUY and SELL pair for pnl calculation
        buy1 = recorder.record_decision(
            code="600519", decision="BUY", price=100.0,
            prev_close=99.0, signals=["S1"], rationale="r1", date="2026-04-01"
        )
        recorder.update_fill(buy1, 100.0)
        
        sell1 = recorder.record_decision(
            code="600519", decision="SELL", price=105.0,
            prev_close=100.0, signals=["S1"], rationale="r1", date="2026-04-05"
        )
        recorder.update_fill(sell1, 105.0, pnl=500.0, exit_price=105.0, exit_time="2026-04-05")

        # HOLD
        recorder.record_decision(
            code="000001", decision="HOLD", price=16.0,
            prev_close=15.0, signals=[], rationale="hold", date="2026-04-01"
        )

        # Rejected
        recorder.record_rejected("300750", "跌停", price=8.0)

        summary = recorder.get_summary()
        assert summary.total_decisions == 3
        assert summary.buy_count == 1
        assert summary.sell_count == 1
        assert summary.hold_count == 1
        assert summary.rejected_count == 1

    def test_summary_win_rate(self, recorder):
        # Profitable trade
        buy1 = recorder.record_decision(
            code="A", decision="BUY", price=100.0,
            prev_close=99.0, signals=["S"], rationale="r", date="2026-04-01"
        )
        recorder.update_fill(buy1, 100.0)
        sell1 = recorder.record_decision(
            code="A", decision="SELL", price=110.0,
            prev_close=100.0, signals=["S"], rationale="r", date="2026-04-05"
        )
        recorder.update_fill(sell1, 110.0, pnl=1000.0, exit_price=110.0, exit_time="2026-04-05",
                           buy_fill_price=100.0)

        # Losing trade
        buy2 = recorder.record_decision(
            code="B", decision="BUY", price=50.0,
            prev_close=49.0, signals=["S"], rationale="r", date="2026-04-01"
        )
        recorder.update_fill(buy2, 50.0)
        sell2 = recorder.record_decision(
            code="B", decision="SELL", price=45.0,
            prev_close=50.0, signals=["S"], rationale="r", date="2026-04-05"
        )
        recorder.update_fill(sell2, 45.0, pnl=-500.0, exit_price=45.0, exit_time="2026-04-05",
                           buy_fill_price=50.0)

        summary = recorder.get_summary()
        assert summary.win_rate == 0.5
        assert summary.total_pnl == 500.0

    def test_rejected_reason_stats(self, recorder):
        recorder.record_rejected("A", "涨停 无法买入", date="2026-04-01")
        recorder.record_rejected("B", "涨停 无法买入", date="2026-04-01")
        recorder.record_rejected("C", "流动性不足", date="2026-04-01")

        summary = recorder.get_summary()
        assert summary.rejected_reasons.get("涨停", 0) == 2
        assert summary.rejected_reasons.get("流动性不足", 0) == 1


class TestTapeRecovery:
    """Tests for corrupted file recovery (ast.literal_eval fallback)"""

    def test_load_python_dict_format_single_quotes(self, tmp_path):
        """File written with str(dict) uses single quotes → should auto-repair"""
        tape_file = str(tmp_path / "paper_tape.json")
        # Simulate a file written with str(dict) — single quotes, invalid JSON
        bad_content = "{'entries': [], 'rejected': [], 'last_updated': '2026-04-04 10:00:00', 'total_entries': 0}"
        with open(tape_file, 'w', encoding='utf-8') as f:
            f.write(bad_content)

        recorder = TapeRecorder(tape_path=tape_file)
        # Should load successfully (empty but no crash)
        assert len(recorder.entries) == 0
        assert len(recorder.rejected) == 0

        # File should now be valid JSON
        with open(tape_file, 'r', encoding='utf-8') as f:
            repaired = f.read()
        # Should contain double quotes, not single quotes for keys
        assert '"entries"' in repaired
        json.loads(repaired)  # Should not raise

    def test_load_python_dict_format_with_entries(self, tmp_path):
        """File with actual entries written in Python dict format → recover data + repair"""
        tape_file = str(tmp_path / "paper_tape.json")
        bad_content = """{'entries': [
    {'timestamp': '2026-04-04 09:30:00', 'date': '2026-04-04', 'code': '600519',
     'decision': 'BUY', 'price': 180.5, 'prev_close': 178.0,
     'signals': ['MA_CROSS'], 'rationale': '均线金叉', 'context': {},
     'filled': False, 'fill_price': 0.0, 'fill_time': '', 'pnl': 0.0,
     'pnl_pct': 0.0, 'exit_price': 0.0, 'exit_time': '', 'held_days': 0,
     'expected_price': 180.5, 'slippage': 0.0, 'slippage_pct': 0.0,
     'was_liquid': True, 'near_limit': False, 'limit_issue': '', 'notes': ''}
], 'rejected': [], 'last_updated': '2026-04-04 10:00:00', 'total_entries': 1}"""
        with open(tape_file, 'w', encoding='utf-8') as f:
            f.write(bad_content)

        recorder = TapeRecorder(tape_path=tape_file)
        # Should recover the entry
        assert len(recorder.entries) == 1
        assert recorder.entries[0].code == "600519"
        assert recorder.entries[0].decision == "BUY"
        assert recorder.entries[0].price == 180.5

        # File should be repaired to valid JSON
        with open(tape_file, 'r', encoding='utf-8') as f:
            repaired = json.load(f)
        assert repaired['total_entries'] == 1

        # A second load should work normally (no more corruption)
        recorder2 = TapeRecorder(tape_path=tape_file)
        assert len(recorder2.entries) == 1

    def test_completely_corrupted_file_creates_fresh(self, tmp_path):
        """Completely garbled file should not crash — should create a fresh valid file"""
        tape_file = str(tmp_path / "paper_tape.json")
        with open(tape_file, 'w', encoding='utf-8') as f:
            f.write("this is not json at all {{{ garbage $$$")

        recorder = TapeRecorder(tape_path=tape_file)
        assert len(recorder.entries) == 0
        assert len(recorder.rejected) == 0

        # Should have created a valid empty JSON file
        with open(tape_file, 'r', encoding='utf-8') as f:
            data = json.load(f)  # Should not raise
        assert data['entries'] == []
        assert data['rejected'] == []

    def test_invalid_json_repaired_to_valid_file(self, tmp_path):
        """Random invalid JSON should not crash and should repair the file"""
        tape_file = str(tmp_path / "test_tape.json")
        with open(tape_file, 'w') as f:
            f.write("{invalid json")

        rec = TapeRecorder(tape_path=tape_file)
        assert len(rec.entries) == 0
        assert len(rec.rejected) == 0

        # File should now be valid JSON after repair
        with open(tape_file, 'r') as f:
            data = json.load(f)
        assert isinstance(data['entries'], list)

    def test_no_warning_on_valid_load(self, tmp_path, caplog):
        """Loading a valid JSON file should not produce any warning or error"""
        import logging
        tape_file = str(tmp_path / "paper_tape.json")
        rec = TapeRecorder(tape_path=tape_file)
        rec.record_decision(code="A", decision="BUY", price=10.0,
                          prev_close=9.0, signals=[], rationale="r")

        # Reload — should be clean
        with caplog.at_level(logging.WARNING):
            TapeRecorder(tape_path=tape_file)
        
        # No warnings should be logged
        for record in caplog.records:
            assert record.levelno < logging.WARNING, f"Unexpected warning: {record.message}"


class TestTapeEntry:
    """TapeEntry dataclass tests"""

    def test_defaults(self):
        entry = TapeEntry(
            timestamp="2026-04-01",
            date="2026-04-01",
            code="600519",
            decision="BUY",
            price=100.0,
            prev_close=99.0,
            signals=["MA_CROSS"],
            rationale="test"
        )
        assert entry.filled is False
        assert entry.pnl == 0.0
        assert entry.slippage == 0.0
        assert entry.expected_price == 0.0
        assert entry.notes == ""


class TestDecisionTypeEnum:
    """DecisionType tests"""

    def test_values(self):
        assert DecisionType.BUY.value == "BUY"
        assert DecisionType.SELL.value == "SELL"
        assert DecisionType.HOLD.value == "HOLD"
        assert DecisionType.CANCEL.value == "CANCEL"
