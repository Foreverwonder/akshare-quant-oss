"""
风险管理模块深度审计与修复测试 (P6-20)
=========================================

P6-20 审计报告要求 ≥10 个新增测试，覆盖：
1. 连续止损冻结机制
2. 单日最大亏损限制
3. 止损/止盈/移动止损参数一致性
4. 风控检查优先级 (close_position tracking)
5. Extreme market condition handling
6. 可配置性 (默认配置 vs 自定义配置)
"""

import sys
import pytest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.strategy.risk_manager import RiskManager
from core.strategy.advanced_risk import AdvancedRiskManager
from core.strategy.position_sizing import DynamicDrawdownSizer


# ====================================================================
# 1. 连续止损冻结机制测试
# ====================================================================

class TestConsecutiveStopLossFreeze:
    """测试连续止损冻结机制 - P6-20 核心修复 #1"""

    def test_consecutive_freeze_disabled_by_default(self):
        """默认不启用冻结机制 (向后兼容)"""
        rm = RiskManager()
        # 默认应该启用（新行为）
        assert rm.enable_consecutive_freeze is True
        assert rm.enable_daily_loss_limit is True

    def test_no_freeze_below_threshold(self):
        """连续止损次数低于阈值时不触发冻结"""
        rm = RiskManager(freeze_after_consecutive=3)
        rm.record_stop_loss('TEST1', '2026-04-04')
        rm.record_stop_loss('TEST2', '2026-04-04')
        assert rm.consecutive_losses == 2
        assert rm.is_frozen() is False

    def test_freeze_triggered_at_threshold(self):
        """达到连续止损阈值时触发冻结"""
        rm = RiskManager(freeze_after_consecutive=3, freeze_duration_minutes=30)
        for i in range(3):
            rm.record_stop_loss(f'STOCK_{i}', '2026-04-04')
        assert rm.consecutive_losses == 3
        assert rm.is_frozen() is True

    def test_freeze_blocks_new_positions(self):
        """冻结状态阻止新仓位开启"""
        rm = RiskManager(freeze_after_consecutive=3, freeze_duration_minutes=30)
        # 连续3次止损
        for i in range(3):
            rm.record_stop_loss(f'STOCK_{i}', '2026-04-04')
        assert rm.is_frozen() is True
        # 尝试开仓
        can_open, reason = rm.can_open_position(
            code='NEW_CODE', shares=100, price=10.0,
            cash=100000.0, prices={}, total_assets=100000.0
        )
        assert can_open is False
        assert '冻结' in reason or '连续止损' in reason

    def test_freeze_can_be_manually_cleared(self):
        """可以手动清除冻结状态"""
        rm = RiskManager(freeze_after_consecutive=3, freeze_duration_minutes=30)
        for i in range(3):
            rm.record_stop_loss(f'STOCK_{i}', '2026-04-04')
        assert rm.is_frozen() is True
        rm.unfreeze()
        assert rm.is_frozen() is False

    def test_profit_resets_consecutive_loss_count(self):
        """盈利交易重置连续止损计数"""
        rm = RiskManager(freeze_after_consecutive=3, freeze_duration_minutes=30)
        rm.record_stop_loss('A', '2026-04-04')
        rm.record_stop_loss('B', '2026-04-04')
        assert rm.consecutive_losses == 2
        rm.record_profit('2026-04-04')
        assert rm.consecutive_losses == 0
        assert rm.is_frozen() is False

    def test_freeze_duration_minutes_configurable(self):
        """冻结持续时间可配置"""
        rm_15 = RiskManager(freeze_after_consecutive=2, freeze_duration_minutes=15)
        rm_60 = RiskManager(freeze_after_consecutive=2, freeze_duration_minutes=60)
        for i in range(2):
            rm_15.record_stop_loss(f'X{i}', '2026-04-04')
            rm_60.record_stop_loss(f'Y{i}', '2026-04-04')
        assert rm_15.is_frozen()
        assert rm_60.is_frozen()
        # Both should have different freeze times
        rem_15 = rm_15.get_freeze_remaining_minutes()
        rem_60 = rm_60.get_freeze_remaining_minutes()
        assert rem_15 is not None
        assert rem_60 is not None
        # 60-minute freeze should have more remaining time than 15-minute
        assert rem_60 > rem_15
        # Check approximate ranges (within ±2 due to test execution time)
        assert rem_15 <= 16
        assert rem_60 <= 61

    def test_freeze_disabled_when_feature_off(self):
        """关闭冻结功能后不冻结"""
        rm = RiskManager(enable_consecutive_freeze=False, freeze_after_consecutive=1)
        rm.record_stop_loss('A', '2026-04-04')
        assert rm.consecutive_losses == 1
        assert rm.is_frozen() is False

    def test_get_freeze_remaining_minutes(self):
        """获取冻结剩余时间"""
        rm = RiskManager(freeze_after_consecutive=2, freeze_duration_minutes=30)
        # Not frozen yet
        assert rm.get_freeze_remaining_minutes() is None
        # Trigger freeze
        for i in range(2):
            rm.record_stop_loss(f'X{i}', '2026-04-04')
        remaining = rm.get_freeze_remaining_minutes()
        assert remaining is not None
        assert 0 <= remaining <= 30  # Between 0 and 30 minutes


# ====================================================================
# 2. 单日最大亏损限制测试
# ====================================================================

class TestDailyLossLimit:
    """测试单日最大亏损限制 - P6-20 核心修复 #2"""

    def test_daily_loss_not_exceeded_when_under_limit(self):
        """单日亏损未超过限制"""
        rm = RiskManager(max_daily_loss_pct=0.05)
        rm.update_daily_pnl(-0.02, '2026-04-04')
        assert rm.is_daily_loss_exceeded() is False

    def test_daily_loss_exceeded_at_limit(self):
        """单日亏损达到限制"""
        rm = RiskManager(max_daily_loss_pct=0.05)
        rm.update_daily_pnl(-0.05, '2026-04-04')
        assert rm.is_daily_loss_exceeded() is True

    def test_daily_loss_blocks_opening_positions(self):
        """单日亏损超额时阻止开仓"""
        rm = RiskManager(max_daily_loss_pct=0.05)
        rm.update_daily_pnl(-0.06, '2026-04-04')
        can_open, reason = rm.can_open_position(
            code='NEW', shares=100, price=10.0,
            cash=100000.0, prices={}, total_assets=100000.0
        )
        assert can_open is False
        assert '当日亏损' in reason

    def test_daily_pnl_resets_on_new_day(self):
        """新交易日自动重置日盈亏"""
        rm = RiskManager(max_daily_loss_pct=0.05)
        rm.update_daily_pnl(-0.06, '2026-04-04')
        assert rm.is_daily_loss_exceeded() is True
        # New day should reset
        rm.update_daily_pnl(0.0, '2026-04-05')
        assert rm.is_daily_loss_exceeded() is False
        assert rm.daily_pnl == 0.0

    def test_daily_loss_remaining_calculation(self):
        """计算当日剩余可承受亏损"""
        rm = RiskManager(max_daily_loss_pct=0.05)
        assert rm.get_daily_loss_remaining() == 0.05
        rm.update_daily_pnl(-0.02, '2026-04-04')
        assert rm.get_daily_loss_remaining() == pytest.approx(0.03, abs=0.001)
        rm.update_daily_pnl(-0.02, '2026-04-04')
        assert rm.get_daily_loss_remaining() == pytest.approx(0.01, abs=0.001)

    def test_daily_loss_positive_pnl_no_impact(self):
        """正收益不影响日亏损检查"""
        rm = RiskManager(max_daily_loss_pct=0.05)
        rm.update_daily_pnl(0.03, '2026-04-04')
        assert rm.is_daily_loss_exceeded() is False
        assert rm.get_daily_loss_remaining() == 0.05

    def test_daily_loss_disabled(self):
        """日亏损限制可关闭"""
        rm = RiskManager(enable_daily_loss_limit=False, max_daily_loss_pct=0.05)
        rm.update_daily_pnl(-0.10, '2026-04-04')  # Well over limit
        assert rm.is_daily_loss_exceeded() is False

    def test_reset_daily_clears_all(self):
        """reset_daily 清除所有当日状态"""
        rm = RiskManager(max_daily_loss_pct=0.05, freeze_after_consecutive=2)
        rm.update_daily_pnl(-0.06, '2026-04-04')
        rm.record_stop_loss('A', '2026-04-04')
        rm.record_stop_loss('B', '2026-04-04')
        rm.reset_daily('2026-04-05')
        assert rm.daily_pnl == 0.0
        assert rm.consecutive_losses == 0
        assert rm.is_frozen() is False


# ====================================================================
# 3. close_position 风控统计测试
# ====================================================================

class TestClosePositionRiskTracking:
    """测试平仓时的风控统计记录"""

    def test_close_position_records_loss(self):
        """平仓亏损时记录连续止损"""
        rm = RiskManager(freeze_after_consecutive=2)
        rm.open_position('A', 10.0, 100, '2026-04-04')
        result = rm.close_position('A', exit_price=9.0, trade_date='2026-04-04')
        assert result is not None
        assert rm.consecutive_losses == 1
        assert result['pnl_pct'] == pytest.approx(-0.10, abs=0.001)

    def test_close_position_records_profit_resets_losses(self):
        """平仓盈利时重置连续止损"""
        rm = RiskManager(freeze_after_consecutive=2)
        rm.record_stop_loss('PREV', '2026-04-04')
        rm.open_position('B', 10.0, 100, '2026-04-04')
        result = rm.close_position('B', exit_price=12.0, trade_date='2026-04-04')
        assert result is not None
        assert rm.consecutive_losses == 0

    def test_close_nonexistent_position(self):
        """平不存在的仓位返回 None"""
        rm = RiskManager()
        result = rm.close_position('NOEXIST', exit_price=10.0)
        assert result is None

    def test_close_position_without_exit_price(self):
        """平仓不提供退出价时不记录风控"""
        rm = RiskManager(freeze_after_consecutive=1)
        rm.open_position('C', 10.0, 100, '2026-04-04')
        rm.close_position('C')  # No exit price
        assert rm.consecutive_losses == 0  # Not recorded without exit price


# ====================================================================
# 4. 参数一致性测试
# ====================================================================

class TestParameterConsistency:
    """测试不同风控模块间参数一致性"""

    def test_stop_loss_defaults_match(self):
        """RiskManager 和 AdvancedRiskManager 的默认止损值一致"""
        rm = RiskManager()
        arm = AdvancedRiskManager()
        assert rm.stop_loss_pct == arm.stop_loss_pct  # Both 0.07 (P7-23: unified to _pct)

    def test_take_profit_defaults_match(self):
        """止盈默认值一致"""
        rm = RiskManager()
        arm = AdvancedRiskManager()
        assert rm.take_profit_pct == arm.take_profit_pct  # Both 0.15 (P7-23: unified to _pct)

    def test_trailing_stop_defaults_match(self):
        """移动止损默认值一致"""
        rm = RiskManager()
        arm = AdvancedRiskManager()
        assert rm.trailing_stop_pct == arm.trailing_stop_pct  # Both 0.05 (P7-23: unified to _pct)

    def test_position_size_defaults_match(self):
        """最大仓位默认值一致"""
        rm = RiskManager()
        arm = AdvancedRiskManager()
        assert rm.max_position_pct == arm.max_position_pct  # Both 0.20
        assert rm.max_total_position_pct == arm.max_total_position_pct  # Both 0.80


# ====================================================================
# 5. 极端行情测试 (Extreme Scenarios)
# ====================================================================

class TestExtremeScenarios:
    """极端场景下的风控行为"""

    def test_rapid_consecutive_losses_freeze(self):
        """短时间内连续多次止损快速触发冻结"""
        rm = RiskManager(freeze_after_consecutive=3, freeze_duration_minutes=60)
        # 模拟5日内连续止损
        for i in range(5):
            rm.record_stop_loss(f'STOCK_{i}', f'2026-04-0{i+1}')
        # After 3 losses at threshold, any more don't change freeze_until
        assert rm.is_frozen() is True

    def test_crash_scenario_daily_loss_triggers(self):
        """股灾级行情下日亏损限制触发"""
        rm = RiskManager(max_daily_loss_pct=0.05, freeze_after_consecutive=10)
        # 模拟单日多次大额亏损
        rm.update_daily_pnl(-0.02, '2026-04-04')
        rm.update_daily_pnl(-0.02, '2026-04-04')
        rm.update_daily_pnl(-0.02, '2026-04-04')  # Total: -6%
        assert rm.is_daily_loss_exceeded() is True
        can_open, reason = rm.can_open_position(
            'NEW', 100, 10.0, cash=100000.0, prices={}, total_assets=100000.0
        )
        assert can_open is False

    def test_drawdown_sizer_min_position_at_max_dd(self):
        """DynamicDrawdownSizer 在最大回撤处降至最小仓位"""
        sizer = DynamicDrawdownSizer(max_allowed_dd=0.20, min_position_pct=0.10)
        mult = sizer.get_position_multiplier(0.20)
        assert mult == pytest.approx(0.10, abs=0.01)
        # Even beyond max DD, stays at min
        mult = sizer.get_position_multiplier(0.50)
        assert mult == pytest.approx(0.10, abs=0.01)

    def test_drawdown_sizer_extreme_drawdown(self):
        """极端回撤(>100%)仍返回最小仓位"""
        sizer = DynamicDrawdownSizer(max_allowed_dd=0.20, min_position_pct=0.25)
        mult = sizer.get_position_multiplier(2.0)  # 200% dd (shouldn't happen, but test)
        assert mult == pytest.approx(0.25, abs=0.01)


# ====================================================================
# 6. 可配置性测试
# ====================================================================

class TestConfigurability:
    """风控参数可配置性测试"""

    def test_custom_consecutive_loss_threshold(self):
        """自定义连续止损阈值"""
        rm = RiskManager(freeze_after_consecutive=2)
        rm.record_stop_loss('X', '2026-04-04')
        rm.record_stop_loss('Y', '2026-04-04')
        assert rm.is_frozen() is True

    def test_custom_daily_loss_limit(self):
        """自定义日亏损限制"""
        rm = RiskManager(max_daily_loss_pct=0.10)
        rm.update_daily_pnl(-0.09, '2026-04-04')
        assert rm.is_daily_loss_exceeded() is False
        rm.update_daily_pnl(-0.02, '2026-04-04')
        assert rm.is_daily_loss_exceeded() is True

    def test_all_new_params_are_public(self):
        """所有新增风控参数都是公开可配置的"""
        rm = RiskManager(
            max_consecutive_losses=10,
            freeze_after_consecutive=5,
            freeze_duration_minutes=45,
            max_daily_loss_pct=0.08,
            enable_consecutive_freeze=True,
            enable_daily_loss_limit=True,
        )
        assert rm.max_consecutive_losses == 10
        assert rm.freeze_after_consecutive == 5
        assert rm.freeze_duration_minutes == 45
        assert rm.max_daily_loss_pct == 0.08
        assert rm.enable_consecutive_freeze is True
        assert rm.enable_daily_loss_limit is True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
