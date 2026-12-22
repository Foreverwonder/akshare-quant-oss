"""
置信度加权仓位管理测试
"""

import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from live_trading import LiveCapitalManager


class TestConfidenceWeightedPosition:
    """置信度加权仓位测试"""

    @pytest.fixture
    def cm(self):
        """创建资金管理器实例"""
        return LiveCapitalManager(
            initial_cash=100000.0,
            reserved_cash=5000.0,
            max_position_pct=0.80,
            max_single_position_pct=0.20,  # 单只最大20%
        )

    def test_calculate_confidence_position_high_confidence(self, cm):
        """高置信度信号应获得接近满仓的仓位"""
        price = 100.0
        confidence = 1.0

        shares, effective_pct, reason = cm.calculate_confidence_position(
            price, confidence
        )

        # 置信度100%时应获得20%仓位
        assert effective_pct == pytest.approx(0.20, abs=0.001)
        assert shares > 0
        assert "置信度 100.0%" in reason

    def test_calculate_confidence_position_mid_confidence(self, cm):
        """中等置信度信号应获得按比例缩小的仓位"""
        price = 100.0
        confidence = 0.50

        shares, effective_pct, reason = cm.calculate_confidence_position(
            price, confidence
        )

        # 置信度50%时应获得10%仓位 (20% * 0.5)
        assert effective_pct == pytest.approx(0.10, abs=0.001)
        assert shares > 0
        assert "置信度 50.0%" in reason

    def test_calculate_confidence_position_low_confidence(self, cm):
        """低置信度信号应获得按比例缩小的仓位"""
        # price=100, confidence=0.55 → 目标110股 (满足最小100股)
        price = 100.0
        confidence = 0.55

        shares, effective_pct, reason = cm.calculate_confidence_position(
            price, confidence
        )

        # 置信度55%时应获得11%仓位 (20% * 0.55)
        assert effective_pct == pytest.approx(0.11, abs=0.001)
        assert shares > 0  # 目标110 >= 100，满足最小100股要求
        # 目标110股 → 100股（100的整数倍）
        assert shares == 100  # 100股

    def test_calculate_confidence_position_below_threshold(self, cm):
        """低于阈值的置信度不建仓"""
        price = 100.0
        confidence = 0.20  # 低于默认阈值0.30

        shares, effective_pct, reason = cm.calculate_confidence_position(
            price, confidence
        )

        assert shares == 0
        assert effective_pct == 0.0
        assert "不建仓" in reason

    def test_calculate_confidence_position_custom_threshold(self, cm):
        """自定义最低置信度阈值"""
        # price=50, confidence=0.25 → 目标100股 (满足最小100股)
        price = 50.0
        confidence = 0.25

        shares, effective_pct, reason = cm.calculate_confidence_position(
            price, confidence, min_confidence=0.20
        )

        # 置信度25%时应获得5%仓位 (20% * 0.25)
        assert effective_pct == pytest.approx(0.05, abs=0.001)
        # 目标100股刚好满足最小100股
        assert shares > 0
        assert shares == 100  # 100股

    def test_calculate_confidence_position_invalid_confidence(self, cm):
        """无效置信度返回0仓位"""
        price = 100.0

        shares, effective_pct, reason = cm.calculate_confidence_position(
            price, confidence=1.5
        )

        assert shares == 0
        assert effective_pct == 0.0
        assert "无效置信度" in reason

    def test_calculate_confidence_position_rounds_to_hundred(self, cm):
        """股数应取整到100的整数倍"""
        price = 33.5  # 会产生小数的单价
        confidence = 0.75

        shares, effective_pct, reason = cm.calculate_confidence_position(
            price, confidence
        )

        assert shares % 100 == 0

    def test_calculate_confidence_position_respects_cash_limit(self, cm):
        """仓位计算应受可用资金限制"""
        price = 50000.0  # 每股5万，最多只能买0.38手
        confidence = 1.0

        shares, effective_pct, reason = cm.calculate_confidence_position(
            price, confidence
        )

        # 目标0.38手 < 100股最小单位，不构成有效信号
        assert shares == 0
        assert "不构成有效信号" in reason

    def test_execute_buy_with_confidence_success(self, cm):
        """置信度加权买入成功"""
        # price=100, confidence=1.0 → 目标市值=20000 → 可买200股 (满足100股最小单位)
        success, msg, shares, effective_pct = cm.execute_buy_with_confidence(
            code='600519',
            name='贵州茅台',
            price=100.0,
            confidence=1.0,
        )

        assert success is True
        assert shares == 200  # 100000 * 0.2 * 1.0 / 100 = 200股
        assert shares % 100 == 0
        assert effective_pct == pytest.approx(0.20, abs=0.001)  # 20% * 1.0

    def test_execute_buy_with_confidence_low_confidence_rejected(self, cm):
        """低置信度信号被拒绝"""
        success, msg, shares, effective_pct = cm.execute_buy_with_confidence(
            code='600519',
            name='贵州茅台',
            price=1800.0,
            confidence=0.15,
        )

        assert success is False
        assert shares == 0
        assert effective_pct == 0.0

    def test_execute_buy_with_confidence_updates_position(self, cm):
        """执行置信度加权买入后持仓更新"""
        cm.execute_buy_with_confidence(
            code='600519',
            name='贵州茅台',
            price=100.0,
            confidence=0.50,
        )

        prices = {'600519': 100.0}
        balance = cm.get_account_balance(prices)
        positions = cm.get_positions(prices)

        assert len(positions) == 1
        assert positions[0].code == '600519'
        assert positions[0].shares > 0

    def test_confidence_position_after_existing_position(self, cm):
        """已有持仓时计算新仓位"""
        # 先买入一些
        cm.execute_buy('600519', '贵州茅台', 1800.0, 100)

        # 再次买入同股票（加仓）
        price = 1800.0
        confidence = 0.60

        shares, effective_pct, reason = cm.calculate_confidence_position(
            price, confidence
        )

        # 有效仓位 = 20% * 0.6 = 12%
        assert effective_pct == pytest.approx(0.12, abs=0.001)
        assert shares >= 0

    def test_zero_confidence(self, cm):
        """零置信度不建仓"""
        shares, effective_pct, reason = cm.calculate_confidence_position(
            price=100.0, confidence=0.0
        )

        assert shares == 0
        assert effective_pct == 0.0
