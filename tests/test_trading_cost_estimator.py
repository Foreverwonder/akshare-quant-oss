"""
Tests for Trading Cost Estimator

测试交易成本估算模块：
- 佣金计算
- 印花税（仅卖出）
- 滑点估算
- 冲击成本估算
- 完整交易往返成本
- 盈利阈值
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from core.risk.trading_cost_estimator import (
    CostComponent,
    TradingCostEstimate,
    TradingCostEstimator,
    create_default_estimator,
)


class TestCostComponent:
    def test_enum_values(self):
        assert CostComponent.COMMISSION.value == "commission"
        assert CostComponent.STAMP_TAX.value == "stamp_tax"
        assert CostComponent.SLIPPAGE.value == "slippage"
        assert CostComponent.IMPACT_COST.value == "impact_cost"


class TestTradingCostEstimate:
    def test_breakdown(self):
        est = TradingCostEstimate(
            commission=10.0, stamp_tax=5.0,
            slippage=2.0, impact_cost=1.0,
            total_cost=18.0, total_cost_pct=0.18,
        )
        b = est.breakdown()
        assert b["commission"] == 10.0
        assert b["stamp_tax"] == 5.0
        assert b["total_cost"] == 18.0


class TestTradingCostEstimator:
    def test_default_estimator(self):
        est = create_default_estimator()
        assert est.commission_rate == 0.0003
        assert est.min_commission == 5.0
        assert est.stamp_tax_rate == 0.001

    def test_invalid_commission_rate(self):
        with pytest.raises(ValueError):
            TradingCostEstimator(commission_rate=0.05)

    def test_invalid_stamp_tax_rate(self):
        with pytest.raises(ValueError):
            TradingCostEstimator(stamp_tax_rate=-0.1)

    def test_commission_calculation(self):
        """佣金：成交金额 * 佣金率，与最低佣金取最大值"""
        est = TradingCostEstimator(commission_rate=0.0003, min_commission=5.0)
        # 买入10元 * 1000股 = 10000元，佣金 = max(10000*0.0003, 5) = max(3, 5) = 5元
        cost = est.estimate_cost('buy', price=10.0, quantity=1000)
        assert cost.commission == 5.0

        # 大单：10元 * 100000股 = 1000000元，佣金 = 1000000*0.0003 = 300元
        cost2 = est.estimate_cost('buy', price=10.0, quantity=100000)
        assert cost2.commission == 300.0

    def test_stamp_tax_buy_vs_sell(self):
        """印花税：仅卖出收取"""
        est = create_default_estimator()
        cost_buy = est.estimate_cost('buy', price=10.0, quantity=10000)
        cost_sell = est.estimate_cost('sell', price=10.0, quantity=10000)
        assert cost_buy.stamp_tax == 0.0
        assert cost_sell.stamp_tax > 0.0
        # 印花税 = 10000 * 10.0 * 0.001 = 100元
        assert cost_sell.stamp_tax == 100.0

    def test_slippage_with_volatility(self):
        """滑点随波动率增加"""
        est = TradingCostEstimator(volatility_slippage_factor=0.1)
        cost_low_vol = est.estimate_cost('buy', price=10.0, quantity=10000, volatility=0.10)
        cost_high_vol = est.estimate_cost('buy', price=10.0, quantity=10000, volatility=0.30)
        assert cost_high_vol.slippage > cost_low_vol.slippage

    def test_slippage_with_quantity(self):
        """滑点随订单量增加（但有上限）"""
        est = TradingCostEstimator(volatility_slippage_factor=0.1)
        cost_small = est.estimate_cost('buy', price=10.0, quantity=1000, volatility=0.20)
        cost_large = est.estimate_cost('buy', price=10.0, quantity=100000, volatility=0.20)
        assert cost_large.slippage > cost_small.slippage

    def test_impact_cost_with_order_pct(self):
        """冲击成本随订单占比增加"""
        est = TradingCostEstimator()
        cost_low_pct = est.estimate_cost('buy', price=10.0, quantity=10000, order_pct_of_volume=0.001)
        cost_high_pct = est.estimate_cost('buy', price=10.0, quantity=10000, order_pct_of_volume=0.10)
        assert cost_high_pct.impact_cost > cost_low_pct.impact_cost

    def test_impact_cost_capped(self):
        """冲击成本有上限（最多2%）"""
        est = TradingCostEstimator()
        cost = est.estimate_cost('buy', price=10.0, quantity=100000, order_pct_of_volume=1.0)
        # impact_ratio = min(1.0^2 * 0.5, 0.02) = 0.02
        assert abs(cost.impact_cost - 10.0 * 100000 * 0.02) < 0.01

    def test_total_cost_positive(self):
        """所有成本组件都应为正数"""
        est = create_default_estimator()
        cost = est.estimate_cost('sell', price=10.0, quantity=10000, volatility=0.20)
        assert cost.total_cost > 0
        assert cost.total_cost_pct > 0

    def test_round_trip_cost(self):
        """完整买卖往返成本"""
        est = create_default_estimator()
        rt = est.estimate_round_trip_cost(buy_price=10.0, sell_price=11.0, quantity=10000)
        # 买入佣金：max(100000*0.0003, 5) = 30
        # 卖出佣金：max(110000*0.0003, 5) = 33
        # 印花税：110000 * 0.001 = 110
        assert rt.commission == pytest.approx(63.0, abs=0.1)
        assert rt.stamp_tax == 110.0
        assert rt.slippage > 0
        assert rt.impact_cost > 0
        assert rt.total_cost > 0

    def test_profitability_threshold(self):
        """盈利阈值计算"""
        est = create_default_estimator()
        threshold = est.profitability_threshold(10.0, 11.0)
        # 佣金双遍：0.0003*2=0.0006，印花税：0.001，滑点：0.002
        # total_rate ≈ 0.0036，threshold ≈ 0.36%
        assert 0.3 < threshold < 0.8

    def test_invalid_price(self):
        est = create_default_estimator()
        with pytest.raises(ValueError):
            est.estimate_cost('buy', price=0, quantity=100)
        with pytest.raises(ValueError):
            est.estimate_cost('buy', price=-1, quantity=100)

    def test_invalid_side(self):
        est = create_default_estimator()
        with pytest.raises(ValueError):
            est.estimate_cost('hold', price=10.0, quantity=100)
