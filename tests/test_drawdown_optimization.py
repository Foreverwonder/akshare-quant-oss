# -*- coding: utf-8 -*-
"""
回撤优化测试 - 测试新的风控功能

测试项:
1. DynamicDrawdownSizer - 动态仓位控制
2. ATR-based stop loss in RiskManager
3. 组合层面的最大回撤限制
4. 集成测试: 优化后策略 vs 基线
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from strategy_framework import (
    RiskManager, AdvancedRiskManager, TrendFollowingStrategy,
    calculate_max_drawdown, calculate_sharpe_ratio
)
from core.backtest.engine import BacktestEngine


# ============================================================
# 1. DynamicDrawdownSizer 测试
# ============================================================

class DynamicDrawdownSizer:
    """
    动态仓位管理器 - 根据当前回撤调整仓位

    回撤越小，仓位越满；回撤越大，仓位越小。
    公式: position_multiplier = 1 - (drawdown / max_allowed_dd) ^ power
    """

    def __init__(
        self,
        max_allowed_dd: float = 0.20,
        power: float = 1.5,
        min_position_pct: float = 0.25,
    ):
        """
        Args:
            max_allowed_dd: 允许的最大回撤 (0.20 = 20%)
            power: 衰减指数 (越大衰减越快)
            min_position_pct: 最小仓位比例 (0.25 = 25%)
        """
        if not (0.0 < max_allowed_dd < 1.0):
            raise ValueError("max_allowed_dd must be between 0 and 1")
        if power <= 0:
            raise ValueError("power must be positive")
        if not (0.0 < min_position_pct < 1.0):
            raise ValueError("min_position_pct must be between 0 and 1")
        self.max_allowed_dd = max_allowed_dd
        self.power = power
        self.min_position_pct = min_position_pct

    def get_position_multiplier(self, current_drawdown: float) -> float:
        """
        根据当前回撤计算仓位乘数

        Args:
            current_drawdown: 当前回撤 (0-1)

        Returns:
            仓位乘数 (0-1)，用于乘以基准仓位
        """
        if current_drawdown <= 0:
            return 1.0

        if current_drawdown >= self.max_allowed_dd:
            return self.min_position_pct

        ratio = current_drawdown / self.max_allowed_dd
        multiplier = 1.0 - ratio ** self.power
        return max(multiplier, self.min_position_pct)


class TestDynamicDrawdownSizer:
    """动态仓位管理器测试"""

    def test_no_drawdown_full_position(self):
        """零回撤时满仓"""
        sizer = DynamicDrawdownSizer(max_allowed_dd=0.20)
        assert sizer.get_position_multiplier(0.0) == 1.0

    def test_small_drawdown_slight_reduction(self):
        """小回撤时轻微减仓"""
        sizer = DynamicDrawdownSizer(max_allowed_dd=0.20, power=1.0)
        # 5% drawdown / 20% max = 0.25 ratio → multiplier = 0.75
        mult = sizer.get_position_multiplier(0.05)
        assert mult == pytest.approx(0.75, abs=0.01)

    def test_half_drawdown(self):
        """回撤到一半时"""
        sizer = DynamicDrawdownSizer(max_allowed_dd=0.20, power=1.5)
        # ratio = 0.10/0.20 = 0.5 → multiplier = 1 - 0.5^1.5 = 1 - 0.354 = 0.646
        mult = sizer.get_position_multiplier(0.10)
        assert 0.60 < mult < 0.70

    def test_max_drawdown_min_position(self):
        """达到最大回撤时最小仓位"""
        sizer = DynamicDrawdownSizer(max_allowed_dd=0.20, min_position_pct=0.10)
        mult = sizer.get_position_multiplier(0.25)
        assert mult == pytest.approx(0.10, abs=0.01)

    def test_negative_drawdown_treated_as_zero(self):
        """负回撤(新高)视为零回撤"""
        sizer = DynamicDrawdownSizer(max_allowed_dd=0.20)
        mult = sizer.get_position_multiplier(-0.05)
        assert mult >= 0.99

    def test_power_affects_curve(self):
        """power影响衰减曲线形状
        
        power > 1: 小回撤时减得慢，大回撤时减得快
        power < 1: 小回撤时就快速减少
        """
        sizer_high = DynamicDrawdownSizer(max_allowed_dd=0.20, power=2.0)
        sizer_low = DynamicDrawdownSizer(max_allowed_dd=0.20, power=0.5)

        # 小回撤(5%, ratio=0.25): high power=1-0.0625=0.9375, low power=1-0.5=0.5
        low_dd_high = sizer_high.get_position_multiplier(0.05)
        low_dd_low = sizer_low.get_position_multiplier(0.05)
        assert low_dd_high > low_dd_low  # high power is gentler at small drawdowns

        # 两种power在达到max_allowed_dd时都降至min_position_pct
        assert sizer_high.get_position_multiplier(0.20) == sizer_low.get_position_multiplier(0.20)

    def test_min_position_respected(self):
        """最小仓位不被突破"""
        sizer = DynamicDrawdownSizer(max_allowed_dd=0.20, min_position_pct=0.30)
        mult = sizer.get_position_multiplier(0.30)  # way over max
        assert mult == pytest.approx(0.30, abs=0.01)

    def test_invalid_params(self):
        """无效参数应抛出异常"""
        with pytest.raises(ValueError):
            DynamicDrawdownSizer(max_allowed_dd=1.5)
        with pytest.raises(ValueError):
            DynamicDrawdownSizer(max_allowed_dd=0.20, power=-1)
        with pytest.raises(ValueError):
            DynamicDrawdownSizer(max_allowed_dd=0.20, min_position_pct=1.5)


# ============================================================
# 2. ATR-based Stop Loss 测试
# ============================================================

class TestATRStopLoss:
    """ATR止损测试"""

    def test_atr_calculation(self):
        """ATR计算正确性"""
        rm = AdvancedRiskManager(stop_loss_type='atr', stop_loss_atr_multiplier=2.0)

        high = pd.Series([10.5, 11.0, 10.8, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5,
                           15.0, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0, 19.5])
        low = pd.Series([10.0, 10.5, 10.3, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0,
                          14.5, 15.0, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0])
        close = pd.Series([10.3, 10.8, 10.5, 11.3, 11.8, 12.3, 12.8, 13.3, 13.8, 14.3,
                            14.8, 15.3, 15.8, 16.3, 16.8, 17.3, 17.8, 18.3, 18.8, 19.3])

        atr = rm.calculate_atr(high, low, close, period=14)
        # calculate_atr returns a scalar (numpy.float64), not a Series
        assert atr > 0  # ATR should be positive
        assert not np.isnan(atr)

    def test_atr_stop_price_below_entry(self):
        """ATR止损价应在入场价下方"""
        rm = AdvancedRiskManager(
            stop_loss_type='atr',
            stop_loss_atr_multiplier=2.0
        )

        high = pd.Series([10.5, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0,
                           20.0, 21.0, 22.0, 23.0, 24.0, 25.0])
        low = pd.Series([10.0, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5, 17.5, 18.5,
                          19.5, 20.5, 21.5, 22.5, 23.5, 24.5])
        close = pd.Series([10.2, 10.8, 11.8, 12.8, 13.8, 14.8, 15.8, 16.8, 17.8, 18.8,
                            19.8, 20.8, 21.8, 22.8, 23.8, 24.8])

        entry_price = 24.0

        # Need a position registered
        rm.positions['TEST'] = {'entry_price': entry_price, 'peak_price': entry_price,
                                 'shares': 1000, 'date': '2024-01-01',
                                 'executed_levels': [], 'cost_basis': 24000}

        stop_price = rm.get_stop_loss_price('TEST', entry_price, high, low, close)
        assert stop_price < entry_price  # Stop must be below entry

    def test_atr_stop_wider_for_volatile(self):
        """高波动率时ATR止损更宽"""
        rm = AdvancedRiskManager(
            stop_loss_type='atr',
            stop_loss_atr_multiplier=2.0
        )
        rm.positions['TEST'] = {'entry_price': 100, 'peak_price': 100,
                                 'shares': 1000, 'date': '2024-01-01',
                                 'executed_levels': [], 'cost_basis': 100000}

        # High volatility data
        high_hv = pd.Series([110, 115, 105, 120, 95, 125, 90, 130, 85, 135,
                              80, 140, 75, 145, 70, 150, 65, 155, 60, 160])
        low_hv = pd.Series([90, 85, 75, 80, 65, 85, 60, 90, 55, 95,
                             50, 100, 45, 105, 40, 110, 35, 115, 30, 120])
        close_hv = pd.Series([100, 95, 90, 95, 85, 100, 80, 105, 75, 110,
                               70, 115, 65, 120, 60, 125, 55, 130, 50, 135])

        # Low volatility data
        high_lv = pd.Series([101, 102, 101.5, 102.5, 101, 103, 101.5, 103.5, 102, 104,
                              102.5, 104.5, 103, 105, 103.5, 105.5, 104, 106, 104.5, 106.5])
        low_lv = pd.Series([99, 98, 99.5, 98.5, 99, 98, 99.5, 98.5, 99, 98.5,
                             99.5, 98.5, 99.5, 98.5, 99.5, 98.5, 99.5, 98.5, 99.5, 98.5])
        close_lv = pd.Series([100, 100.5, 100.2, 100.8, 100.3, 101, 100.5, 101.2, 100.8, 101.5,
                               101, 101.8, 101.5, 102, 101.8, 102.5, 102.2, 103, 102.8, 103.5])

        stop_hv = rm.get_stop_loss_price('TEST', 100, high_hv, low_hv, close_hv)
        stop_lv = rm.get_stop_loss_price('TEST', 100, high_lv, low_lv, close_lv)

        # HV stop is wider (further below entry) due to higher ATR
        assert (100 - stop_hv) > (100 - stop_lv)


# ============================================================
# 3. Portfolio Drawdown Limit 测试
# ============================================================

class TestPortfolioDrawdownLimit:
    """组合层面最大回撤限制测试"""

    def test_drawdown_detection(self):
        """正确检测组合回撤"""
        rm = AdvancedRiskManager(max_drawdown_pct=0.15)

        # No drawdown
        triggered, reason = rm.check_portfolio_drawdown(100000, 100000)
        assert not triggered

        # 10% drawdown (below 15% threshold)
        triggered, reason = rm.check_portfolio_drawdown(90000, 100000)
        # 10% is below 15% but above 15%*0.7=10.5% warning threshold
        # 10% < 10.5% → not triggered
        assert not triggered

        # 11% drawdown (above 15%*0.7=10.5% warning)
        triggered, reason = rm.check_portfolio_drawdown(89000, 100000)
        assert "预警" in reason or "超过限制" in reason

        # 20% drawdown (above 15% limit)
        triggered, reason = rm.check_portfolio_drawdown(80000, 100000)
        assert triggered
        assert "超过限制" in reason

    def test_position_reduction_on_drawdown(self):
        """回撤时减仓功能"""
        rm = AdvancedRiskManager(max_drawdown_pct=0.15)

        rm.positions['A'] = {'entry_price': 10, 'shares': 1000, 'peak_price': 10,
                              'date': '2024-01-01', 'executed_levels': [], 'cost_basis': 10000}
        rm.positions['B'] = {'entry_price': 20, 'shares': 500, 'peak_price': 20,
                              'date': '2024-01-01', 'executed_levels': [], 'cost_basis': 10000}

        # 18% drawdown triggers max_drawdown_pct
        triggered, reason = rm.check_portfolio_drawdown(82000, 100000)
        assert triggered

        # Reduce position
        rm.reduce_position('A', 500)
        pos_a = rm.get_position_info('A')
        assert pos_a['shares'] == 500

    def test_trailing_stop_protection(self):
        """移动止损保护利润"""
        rm = AdvancedRiskManager(
            trailing_stop_type='percent',
            trailing_stop_pct=0.05
        )

        rm.positions['X'] = {'entry_price': 100, 'peak_price': 120,
                              'shares': 1000, 'date': '2024-01-01',
                              'executed_levels': [], 'cost_basis': 100000}

        # Trailing stop = 120 * (1 - 0.05) = 114
        should_stop = rm.should_trailing_stop('X', 113.0)
        assert should_stop

        # Still above trailing stop
        should_stop = rm.should_trailing_stop('X', 115.0)
        assert not should_stop


# ============================================================
# 4. Integration Tests: Backtest with Optimization
# ============================================================

class TestDrawdownOptimizationIntegration:
    """集成测试：回撤优化策略 vs 基线策略"""

    CODES = ["600519", "000001", "300750", "000002", "601318"]
    START = "20240601"
    END = "20260325"

    def test_risk_manager_integration(self):
        """RiskManager应集成到BacktestEngine"""
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)

        risk_mgr = RiskManager(
            stop_loss_pct=0.07,
            take_profit_pct=0.15,
            trailing_stop_pct=0.05,
            max_position_pct=0.20,
            max_total_position_pct=0.80,
            risk_per_trade_pct=0.02,
        )

        engine = BacktestEngine(
            initial_cash=100000.0,
            enable_limit_filter=True,
            risk_manager=risk_mgr
        )

        result = engine.run_backtest(strategy, self.CODES, self.START, self.END)
        assert result is not None
        assert result.total_return is not None
        assert result.max_drawdown is not None

    def test_dynamic_position_sizer_basic(self):
        """DynamicDrawdownSizer基本功能"""
        sizer = DynamicDrawdownSizer(max_allowed_dd=0.20, power=1.5)

        # Simulate a drawdown sequence
        drawdowns = [0.0, 0.05, 0.10, 0.15, 0.18, 0.20, 0.25]
        multipliers = [sizer.get_position_multiplier(dd) for dd in drawdowns]

        # Should be monotonically decreasing
        for i in range(1, len(multipliers)):
            assert multipliers[i] <= multipliers[i - 1]

        # At peak (0 dd), full position
        assert multipliers[0] == 1.0

        # At max (0.20) and beyond, min position
        assert multipliers[-1] == sizer.min_position_pct
        assert multipliers[-2] == sizer.min_position_pct
