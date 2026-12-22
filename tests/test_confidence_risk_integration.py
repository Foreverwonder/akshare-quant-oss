"""
测试置信度与风控模块集成
"""

import sys
import os
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import MagicMock


class TestSignalConfidenceRiskIntegration:
    """测试信号置信度与风控集成"""

    def test_low_confidence_signal_triggers_risk_event(self, tmp_path):
        """低置信度信号应触发风险事件"""
        from core.risk.manager import RiskManager
        from core.risk.metrics import RiskEventType

        db_path = str(tmp_path / "test_risk.db")
        risk_mgr = RiskManager(db_path=db_path)

        # 低置信度信号列表
        signals = [
            {'code': '600519', 'signal_type': 'BUY', 'confidence': 0.45},  # 低置信度
            {'code': '000858', 'signal_type': 'BUY', 'confidence': 0.75},  # 高置信度
        ]

        events = risk_mgr.check_signal_confidence(signals, min_confidence=0.60)

        assert len(events) == 1  # 只有一个低置信度信号触发事件
        risk_events = risk_mgr.logger.get_risk_events(limit=10)
        event_types = [e['event_type'] for e in risk_events]
        assert 'low_confidence_signal' in event_types

    def test_high_confidence_signal_no_risk_event(self, tmp_path):
        """高置信度信号不应触发风险事件"""
        from core.risk.manager import RiskManager

        db_path = str(tmp_path / "test_risk.db")
        risk_mgr = RiskManager(db_path=db_path)

        # 高置信度信号列表
        signals = [
            {'code': '600519', 'signal_type': 'BUY', 'confidence': 0.80},
            {'code': '000858', 'signal_type': 'SELL', 'confidence': 0.75},
        ]

        events = risk_mgr.check_signal_confidence(signals, min_confidence=0.60)

        assert len(events) == 0  # 无风险事件

    def test_confidence_normalized_from_0_100(self, tmp_path):
        """置信度从0-100范围自动归一化"""
        from core.risk.manager import RiskManager

        db_path = str(tmp_path / "test_risk.db")
        risk_mgr = RiskManager(db_path=db_path)

        # 使用0-100范围的置信度
        signals = [
            {'code': '600519', 'signal_type': 'BUY', 'confidence': 45.0},  # 归一化为0.45
            {'code': '000858', 'signal_type': 'BUY', 'confidence': 80.0},  # 归一化为0.80
        ]

        events = risk_mgr.check_signal_confidence(signals, min_confidence=0.60)

        assert len(events) == 1  # 45% < 60%，触发事件

    def test_empty_signal_list_no_error(self, tmp_path):
        """空信号列表不应报错"""
        from core.risk.manager import RiskManager

        db_path = str(tmp_path / "test_risk.db")
        risk_mgr = RiskManager(db_path=db_path)

        events = risk_mgr.check_signal_confidence([], min_confidence=0.60)

        assert len(events) == 0

    def test_custom_min_confidence_threshold(self, tmp_path):
        """自定义最低置信度阈值"""
        from core.risk.manager import RiskManager

        db_path = str(tmp_path / "test_risk.db")
        risk_mgr = RiskManager(db_path=db_path)

        signals = [
            {'code': '600519', 'signal_type': 'BUY', 'confidence': 0.70},
            {'code': '000858', 'signal_type': 'BUY', 'confidence': 0.50},
        ]

        # 使用更高的阈值 0.80
        events = risk_mgr.check_signal_confidence(signals, min_confidence=0.80)

        assert len(events) == 2  # 两个信号都低于80%

    def test_risk_event_details_contain_signal_info(self, tmp_path):
        """风险事件详情包含信号信息"""
        from core.risk.manager import RiskManager

        db_path = str(tmp_path / "test_risk.db")
        risk_mgr = RiskManager(db_path=db_path)

        signals = [
            {'code': '600519', 'signal_type': 'BUY', 'confidence': 0.40},
        ]

        events = risk_mgr.check_signal_confidence(signals, min_confidence=0.60)
        risk_events = risk_mgr.logger.get_risk_events(limit=10)

        assert len(risk_events) == 1
        details = risk_events[0]['details']
        assert details['code'] == '600519'
        assert details['signal_type'] == 'BUY'
        assert details['confidence'] == 0.40
        assert details['threshold'] == 0.60


if __name__ == "__main__":
    pytest.main([__file__, "-v"])