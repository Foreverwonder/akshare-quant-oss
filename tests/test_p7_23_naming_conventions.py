"""
P7-23 Tests: 止损参数命名统一 + 向后兼容 + 命名冲突检查
===========================================================
验证:
1. 所有 _pct 参数正常工作
2. 旧 _percent 参数向后兼容（带 DeprecationWarning）
3. RiskManager / AdvancedRiskManager 属性命名一致
4. 模块间无意外命名冲突
"""

import sys
import warnings
import pytest

import pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from core.strategy.risk_manager import RiskManager
from core.strategy.advanced_risk import AdvancedRiskManager, _DEPRECATED_PARAMS, _resolve_pct_param


# ══════════════════════════════════════════════
#  1. _pct 命名约定正常工作
# ══════════════════════════════════════════════

class TestPctNaming:
    """验证 _pct 后缀参数在两个风控类中一致可用"""

    def test_risk_manager_uses_pct(self):
        """RiskManager 使用 _pct 参数名"""
        rm = RiskManager(
            stop_loss_pct=0.06,
            take_profit_pct=0.12,
            trailing_stop_pct=0.04,
        )
        assert rm.stop_loss_pct == 0.06
        assert rm.take_profit_pct == 0.12
        assert rm.trailing_stop_pct == 0.04

    def test_advanced_risk_manager_uses_pct(self):
        """AdvancedRiskManager 也支持 _pct 参数名"""
        arm = AdvancedRiskManager(
            stop_loss_pct=0.06,
            take_profit_pct=0.12,
            trailing_stop_pct=0.04,
        )
        assert arm.stop_loss_pct == 0.06
        assert arm.take_profit_pct == 0.12
        assert arm.trailing_stop_pct == 0.04

    def test_both_defaults_match(self):
        """两个风控类的默认值完全一致"""
        rm = RiskManager()
        arm = AdvancedRiskManager()
        assert rm.stop_loss_pct == arm.stop_loss_pct == 0.07
        assert rm.take_profit_pct == arm.take_profit_pct == 0.15
        assert rm.trailing_stop_pct == arm.trailing_stop_pct == 0.05

    def test_pct_attributes_are_direct(self):
        """_pct 属性是直接属性（不触发 __getattribute__ fallback）"""
        arm = AdvancedRiskManager()
        # 直接通过 object.__getattribute__ 检查——不应抛 AttributeError
        assert object.__getattribute__(arm, 'stop_loss_pct') == 0.07
        assert object.__getattribute__(arm, 'take_profit_pct') == 0.15
        assert object.__getattribute__(arm, 'trailing_stop_pct') == 0.05


# ══════════════════════════════════════════════
#  2. 向后兼容：旧 _percent 参数可用但发警告
# ══════════════════════════════════════════════

class TestBackwardCompat:
    """验证旧参数名仍然可用，但会发出 DeprecationWarning"""

    def test_deprecated_param_map_exists(self):
        """_DEPRECATED_PARAMS 正确定义了三个映射"""
        assert _DEPRECATED_PARAMS == {
            'stop_loss_percent': 'stop_loss_pct',
            'take_profit_percent': 'take_profit_pct',
            'trailing_stop_percent': 'trailing_stop_pct',
        }

    def test_deprecated_init_param_emits_warning(self):
        """使用旧参数名实例化时发出 DeprecationWarning"""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            arm = AdvancedRiskManager(
                stop_loss_percent=0.08,
                take_profit_percent=0.18,
                trailing_stop_percent=0.03,
            )
            dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(dep_warnings) == 3
            # 旧名参数值被正确传递
            assert arm.stop_loss_pct == 0.08
            assert arm.take_profit_pct == 0.18
            assert arm.trailing_stop_pct == 0.03

    def test_deprecated_attribute_emits_warning(self):
        """读取旧属性名时发出 DeprecationWarning"""
        arm = AdvancedRiskManager()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            _ = arm.stop_loss_percent
            _ = arm.take_profit_percent
            _ = arm.trailing_stop_percent
            dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(dep_warnings) == 3

    def test_deprecated_attribute_returns_correct_value(self):
        """读取旧属性名返回与 _pct 相同的值"""
        arm = AdvancedRiskManager(
            stop_loss_pct=0.09,
            take_profit_pct=0.19,
            trailing_stop_pct=0.03,
        )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert arm.stop_loss_percent == arm.stop_loss_pct == 0.09
            assert arm.take_profit_percent == arm.take_profit_pct == 0.19
            assert arm.trailing_stop_percent == arm.trailing_stop_pct == 0.03

    def test_new_param_overrides_deprecated(self):
        """当新旧参数同时传入时，新名优先"""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            arm = AdvancedRiskManager(
                stop_loss_pct=0.05,
                stop_loss_percent=0.99,  # 应该被忽略
            )
            assert arm.stop_loss_pct == 0.05
            # 应该有 "同时传入了" 的警告
            dual_warnings = [x for x in w if '同时传入了' in str(x.message)]
            assert len(dual_warnings) == 1

    def test_no_warn_when_only_new_name_used(self):
        """只使用新参数名不应发出任何 DeprecationWarning"""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            arm = AdvancedRiskManager(
                stop_loss_pct=0.05,
                take_profit_pct=0.10,
                trailing_stop_pct=0.03,
            )
            dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(dep_warnings) == 0


# ══════════════════════════════════════════════
#  3. 核心功能不受影响
# ══════════════════════════════════════════════

class TestFunctionality:
    """验证改名不破坏实际功能"""

    def test_risk_manager_stop_loss_check(self):
        """RiskManager.check_stop_loss 使用 _pct 值正确工作"""
        rm = RiskManager(stop_loss_pct=0.10)
        rm.open_position('000001', entry_price=100.0, shares=100)
        # 止损价 = 100 * (1 - 0.10) = 90.0
        assert rm.check_stop_loss('000001', 89.0) is True
        assert rm.check_stop_loss('000001', 90.0) is True
        assert rm.check_stop_loss('000001', 91.0) is False

    def test_risk_manager_take_profit_check(self):
        """RiskManager.check_take_profit 使用 _pct 值正确工作"""
        rm = RiskManager(take_profit_pct=0.20)
        rm.open_position('000001', entry_price=100.0, shares=100)
        # 止盈价 = 100 * (1 + 0.20) = 120.0
        assert rm.check_take_profit('000001', 120.0) is True
        assert rm.check_take_profit('000001', 119.0) is False

    def test_advanced_risk_stop_loss_price(self):
        """AdvancedRiskManager 止损价计算使用 _pct"""
        arm = AdvancedRiskManager(stop_loss_pct=0.10)
        assert arm.get_stop_loss_price('000001', 100.0) == 90.0

    def test_advanced_risk_take_profit_price(self):
        """AdvancedRiskManager 止盈价计算使用 _pct"""
        arm = AdvancedRiskManager(take_profit_pct=0.25)
        assert arm.get_take_profit_price('000001', 100.0) == 125.0

    def test_advanced_risk_trailing_stop_price(self):
        """AdvancedRiskManager 移动止损价计算使用 _pct（基于 peak_price）"""
        arm = AdvancedRiskManager(trailing_stop_pct=0.05)
        arm.open_position('000001', entry_price=100.0, shares=100)
        # peak_price = entry_price = 100; trailing = 100 * 0.95 = 95.0
        assert arm.get_trailing_stop_price('000001', 110.0) == 95.0


# ══════════════════════════════════════════════
#  4. _resolve_pct_param 辅助函数测试
# ══════════════════════════════════════════════

class TestResolvePctParam:
    """测试 _resolve_pct_param 辅助函数的各种组合"""

    def test_only_new_name(self):
        kwargs = {'stop_loss_pct': 0.05}
        result = _resolve_pct_param(kwargs, 'stop_loss_percent', 'stop_loss_pct', 0.07)
        assert result == 0.05

    def test_only_old_name(self):
        kwargs = {'stop_loss_percent': 0.08}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            result = _resolve_pct_param(kwargs, 'stop_loss_percent', 'stop_loss_pct', 0.07)
            assert result == 0.08
            assert len([x for x in w if issubclass(x.category, DeprecationWarning)]) == 1

    def test_both_names(self):
        kwargs = {'stop_loss_pct': 0.05, 'stop_loss_percent': 0.99}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            result = _resolve_pct_param(kwargs, 'stop_loss_percent', 'stop_loss_pct', 0.07)
            assert result == 0.05  # 新名优先
            assert len([x for x in w if issubclass(x.category, DeprecationWarning)]) == 2

    def test_neither_name(self):
        kwargs = {'other': True}
        result = _resolve_pct_param(kwargs, 'stop_loss_percent', 'stop_loss_pct', 0.07)
        assert result == 0.07  # 使用默认值


# ══════════════════════════════════════════════
#  5. 命名冲突检查（跨模块类/属性一致性）
# ══════════════════════════════════════════════

class TestNamingConsistency:
    """跨模块命名一致性检查"""

    def test_no_mixed_naming_in_core(self):
        """core.strategy 模块中不应有 _percent 参数名（除了 deprecated 兼容层）"""
        import inspect
        sig = inspect.signature(AdvancedRiskManager.__init__)
        params = list(sig.parameters.keys())
        # 除了显式的兼容参数，不应再有 _percent 作为主参数
        main_params = [p for p in params if not p.startswith('_')
                       and p not in ('stop_loss_percent', 'take_profit_percent', 'trailing_stop_percent')]
        percent_params = [p for p in main_params if p.endswith('_percent')]
        assert percent_params == [], f"发现仍使用 _percent 的参数: {percent_params}"

    def test_risk_manager_no_percent_params(self):
        """RiskManager 不应有任何 _percent 参数"""
        import inspect
        sig = inspect.signature(RiskManager.__init__)
        params = list(sig.parameters.keys())
        percent_params = [p for p in params if p.endswith('_percent')]
        assert percent_params == [], f"RiskManager 仍有 _percent 参数: {percent_params}"

    def test_both_managers_have_same_pct_attrs(self):
        """两个风控模块暴露相同的 _pct 属性集合"""
        rm = RiskManager()
        arm = AdvancedRiskManager()
        rm_pct_attrs = {a for a in dir(rm) if a.endswith('_pct') and not a.startswith('_')}
        arm_pct_attrs = {a for a in dir(arm) if a.endswith('_pct') and not a.startswith('_')}
        # arm 至少应有 rm 的所有 _pct 属性
        common = {'stop_loss_pct', 'take_profit_pct', 'trailing_stop_pct'}
        assert common.issubset(rm_pct_attrs), f"RiskManager 缺少: {common - rm_pct_attrs}"
        assert common.issubset(arm_pct_attrs), f"AdvancedRiskManager 缺少: {common - arm_pct_attrs}"

    def test_advanced_risk_additional_pct_attrs(self):
        """AdvancedRiskManager 独有的 _pct 属性也应正确存在"""
        arm = AdvancedRiskManager()
        assert hasattr(arm, 'max_drawdown_pct')
        assert hasattr(arm, 'max_position_pct')
        assert hasattr(arm, 'max_total_position_pct')

    def test_deprecated_attrs_undeletable(self):
        """旧属性名（通过 __getattribute__ 提供）不应被误删"""
        arm = AdvancedRiskManager()
        # 验证旧属性名不是真实存在的实例属性
        assert 'stop_loss_percent' not in vars(arm)
        assert 'take_profit_percent' not in vars(arm)


# ══════════════════════════════════════════════
#  6. 集成测试：两个风控模块协同工作
# ══════════════════════════════════════════════

class TestIntegration:
    """集成测试：两个模块同时使用"""

    def test_both_use_pct_together(self):
        """RiskManager 和 AdvancedRiskManager 可以同时使用 _pct 配置"""
        rm = RiskManager(stop_loss_pct=0.07, take_profit_pct=0.15)
        arm = AdvancedRiskManager(stop_loss_pct=0.07, take_profit_pct=0.15)

        assert rm.stop_loss_pct == arm.stop_loss_pct
        assert rm.take_profit_pct == arm.take_profit_pct

    def test_stop_loss_price_consistency(self):
        """两个模块计算的止损价一致（相同输入）"""
        rm = RiskManager(stop_loss_pct=0.10)
        arm = AdvancedRiskManager(stop_loss_pct=0.10, stop_loss_type='percent')

        entry = 100.0
        rm.open_position('000001', entry_price=entry, shares=100)
        arm.open_position('000001', entry_price=entry, shares=100)

        rm_check = rm.check_stop_loss('000001', 89.0)
        arm_price = arm.get_stop_loss_price('000001', entry)
        arm_check = arm.should_stop_loss('000001', 89.0)

        assert rm_check is True
        assert arm_check is True
        assert arm_price == 90.0

    def test_old_code_still_works(self):
        """使用旧 _percent 参数的代码仍然有效（向后兼容）"""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            arm = AdvancedRiskManager(
                stop_loss_percent=0.07,
                take_profit_percent=0.15,
                trailing_stop_percent=0.05,
            )
            # 功能正常
            arm.open_position('000001', entry_price=100.0, shares=100)
            assert arm.should_stop_loss('000001', 92.0) is True
            assert arm.should_stop_loss('000001', 94.0) is False
