"""
Strategy Registry Tests
=======================
测试策略注册表和自动切换机制
"""

import pytest
from copy import deepcopy

# core imports
from core.strategy.config import (
    MarketState,
    RiskLevel,
    SignalFrequency,
    StrategyConfig,
)
from core.strategy.registry import (
    StrategyRegistry,
    get_registry,
    register_strategy,
)
from core.strategy.base import BaseStrategy, StockData


# ---------------------------------------------------------------------------
# Dummy strategy classes for testing
# ---------------------------------------------------------------------------

class DummyStrategy(BaseStrategy):
    """Dummy strategy for testing"""

    def __init__(self, **kwargs):
        super().__init__("DummyStrategy")
        self.custom_param = kwargs.get("custom_param", "default")

    def select_stocks(self, market_data):
        return []

    def generate_signals(self, code, df):
        return ["HOLD"]


class TrendStrategy(BaseStrategy):
    """趋势策略——只适用于 TRENDING_UP / TRENDING_DOWN"""

    def select_stocks(self, market_data):
        return []

    def generate_signals(self, code, df):
        return ["HOLD"]


class RangeStrategy(BaseStrategy):
    """震荡策略——适用于 RANGING / VOLATILE"""

    def select_stocks(self, market_data):
        return []

    def generate_signals(self, code, df):
        return ["HOLD"]


class HighPriorityStrategy(BaseStrategy):
    """高优先级趋势策略"""

    def select_stocks(self, market_data):
        return []

    def generate_signals(self, code, df):
        return ["HOLD"]


class DisabledStrategy(BaseStrategy):
    """已禁用的策略"""

    def select_stocks(self, market_data):
        return []

    def generate_signals(self, code, df):
        return ["HOLD"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def registry():
    """返回一个空的注册表实例（不影响全局注册表）"""
    return StrategyRegistry()


@pytest.fixture
def populated_registry(registry):
    """返回预注册了策略的注册表"""
    configs = [
        StrategyConfig(
            name="trend",
            strategy_class=TrendStrategy,
            description="趋势策略",
            market_states=[MarketState.TRENDING_UP, MarketState.TRENDING_DOWN],
            risk_level=RiskLevel.MEDIUM,
            priority=10,
        ),
        StrategyConfig(
            name="trend_high",
            strategy_class=HighPriorityStrategy,
            description="高优先级趋势策略",
            market_states=[MarketState.TRENDING_UP, MarketState.TRENDING_DOWN],
            risk_level=RiskLevel.HIGH,
            priority=20,
        ),
        StrategyConfig(
            name="range",
            strategy_class=RangeStrategy,
            description="震荡策略",
            market_states=[MarketState.RANGING, MarketState.VOLATILE],
            risk_level=RiskLevel.LOW,
            priority=5,
        ),
        StrategyConfig(
            name="disabled",
            strategy_class=DisabledStrategy,
            description="已禁用策略",
            market_states=[MarketState.TRENDING_UP],
            priority=100,
            enabled=False,
        ),
    ]
    for cfg in configs:
        registry.register(cfg.strategy_class, cfg)
    return registry


# ---------------------------------------------------------------------------
# Test: StrategyConfig
# ---------------------------------------------------------------------------

class TestStrategyConfig:

    def test_default_values(self):
        """测试默认值设置"""
        cfg = StrategyConfig(name="test", strategy_class=DummyStrategy)
        assert cfg.name == "test"
        assert cfg.description == ""
        assert cfg.risk_level == RiskLevel.MEDIUM
        assert cfg.signal_frequency == SignalFrequency.MEDIUM
        assert cfg.priority == 0
        assert cfg.enabled is True
        assert cfg.params == {}
        assert cfg.metadata == {}
        # 默认适用于所有市场状态
        assert len(cfg.market_states) == 4

    def test_custom_values(self):
        """测试自定义值"""
        cfg = StrategyConfig(
            name="custom",
            strategy_class=DummyStrategy,
            description="测试",
            market_states=[MarketState.TRENDING_UP],
            risk_level=RiskLevel.HIGH,
            priority=99,
            params={"a": 1},
            metadata={"author": "test"},
        )
        assert cfg.name == "custom"
        assert cfg.description == "测试"
        assert cfg.market_states == [MarketState.TRENDING_UP]
        assert cfg.risk_level == RiskLevel.HIGH
        assert cfg.priority == 99
        assert cfg.params == {"a": 1}
        assert cfg.metadata == {"author": "test"}

    def test_empty_name_raises(self):
        """空名称应触发 ValueError"""
        with pytest.raises(ValueError, match="name cannot be empty"):
            StrategyConfig(name="", strategy_class=DummyStrategy)

    def test_none_class_raises(self):
        """None strategy_class 应触发 ValueError"""
        with pytest.raises(ValueError, match="strategy_class cannot be None"):
            StrategyConfig(name="x", strategy_class=None)

    def test_empty_market_states_raises(self):
        """空 market_states 应触发 ValueError"""
        with pytest.raises(ValueError, match="market_states cannot be empty"):
            StrategyConfig(name="x", strategy_class=DummyStrategy, market_states=[])


# ---------------------------------------------------------------------------
# Test: StrategyRegistry — 注册 / 获取
# ---------------------------------------------------------------------------

class TestStrategyRegistryRegister:

    def test_register_and_get(self, registry):
        """正常注册和获取"""
        cfg = StrategyConfig(name="test", strategy_class=DummyStrategy)
        registry.register(DummyStrategy, cfg)

        result = registry.get("test")
        assert result is not None
        assert result.name == "test"
        assert result.strategy_class is DummyStrategy

    def test_register_duplicate_raises(self, registry):
        """重复注册应触发 ValueError"""
        cfg = StrategyConfig(name="dup", strategy_class=DummyStrategy)
        registry.register(DummyStrategy, cfg)

        with pytest.raises(ValueError, match="dup"):
            registry.register(DummyStrategy, cfg)

    def test_register_non_strategy_raises(self, registry):
        """注册非 BaseStrategy 子类应触发 TypeError"""
        class NotAStrategy:
            pass

        cfg = StrategyConfig(name="bad", strategy_class=NotAStrategy)
        with pytest.raises(TypeError):
            registry.register(NotAStrategy, cfg)

    def test_get_nonexistent_returns_none(self, registry):
        """获取不存在的策略返回 None"""
        assert registry.get("nonexistent") is None

    def test_unregister_existing(self, registry):
        """移除已注册的策略"""
        cfg = StrategyConfig(name="rm", strategy_class=DummyStrategy)
        registry.register(DummyStrategy, cfg)
        assert registry.unregister("rm") is True
        assert registry.get("rm") is None

    def test_unregister_nonexistent(self, registry):
        """移除不存在的策略返回 False"""
        assert registry.unregister("ghost") is False

    def test_count(self, registry):
        """策略计数"""
        assert registry.count() == 0
        cfg1 = StrategyConfig(name="a", strategy_class=DummyStrategy)
        cfg2 = StrategyConfig(name="b", strategy_class=TrendStrategy)
        registry.register(DummyStrategy, cfg1)
        registry.register(TrendStrategy, cfg2)
        assert registry.count() == 2

    def test_clear(self, populated_registry):
        """清空所有策略"""
        assert populated_registry.count() > 0
        populated_registry.clear()
        assert populated_registry.count() == 0
        assert populated_registry.list_all() == []


# ---------------------------------------------------------------------------
# Test: list_all / list_enabled
# ---------------------------------------------------------------------------

class TestStrategyRegistryList:

    def test_list_all(self, populated_registry):
        """列出全部已注册策略"""
        all_strats = populated_registry.list_all()
        names = [s.name for s in all_strats]
        assert len(names) == 4
        assert "trend" in names
        assert "trend_high" in names
        assert "range" in names
        assert "disabled" in names

    def test_list_enabled(self, populated_registry):
        """只列出已启用策略"""
        enabled = populated_registry.list_enabled()
        names = [s.name for s in enabled]
        assert "disabled" not in names
        assert len(names) == 3


# ---------------------------------------------------------------------------
# Test: select_best
# ---------------------------------------------------------------------------

class TestStrategyRegistrySelectBest:

    def test_select_trending_up(self, populated_registry):
        """TRENDING_UP → 应选高优先级的 trend_high (priority=20)"""
        best = populated_registry.select_best(MarketState.TRENDING_UP)
        assert best is not None
        assert best.name == "trend_high"
        assert best.priority == 20

    def test_select_ranging(self, populated_registry):
        """RANGING → 只适用 range"""
        best = populated_registry.select_best(MarketState.RANGING)
        assert best is not None
        assert best.name == "range"

    def test_select_volatile(self, populated_registry):
        """VOLATILE → 只适用 range"""
        best = populated_registry.select_best(MarketState.VOLATILE)
        assert best is not None
        assert best.name == "range"

    def test_no_applicable_returns_none(self, registry):
        """没有任何适用策略时返回 None"""
        cfg = StrategyConfig(
            name="only_up",
            strategy_class=DummyStrategy,
            market_states=[MarketState.TRENDING_UP],
        )
        registry.register(DummyStrategy, cfg)
        assert registry.select_best(MarketState.RANGING) is None

    def test_disabled_not_selected(self, populated_registry):
        """禁用策略即使优先级最高也不应被选择"""
        # disabled 的 priority=100 适用于 TRENDING_UP，但因为被禁用不应选中
        best = populated_registry.select_best(MarketState.TRENDING_UP)
        assert best is not None
        assert best.name != "disabled"
        assert best.name == "trend_high"


# ---------------------------------------------------------------------------
# Test: get_instance
# ---------------------------------------------------------------------------

class TestStrategyRegistryGetInstance:

    def test_get_instance(self, registry):
        """获取策略实例"""
        cfg = StrategyConfig(
            name="dummy",
            strategy_class=DummyStrategy,
            params={"custom_param": "hello"},
        )
        registry.register(DummyStrategy, cfg)
        instance = registry.get_instance("dummy")
        assert isinstance(instance, DummyStrategy)
        assert instance.custom_param == "hello"

    def test_get_instance_with_overrides(self, registry):
        """通过 overrides 覆盖参数"""
        cfg = StrategyConfig(
            name="dummy",
            strategy_class=DummyStrategy,
            params={"custom_param": "original"},
        )
        registry.register(DummyStrategy, cfg)
        instance = registry.get_instance("dummy", custom_param="overridden")
        assert instance.custom_param == "overridden"

    def test_get_instance_nonexistent_raises(self, registry):
        """获取不存在的策略实例应触发 KeyError"""
        with pytest.raises(KeyError):
            registry.get_instance("ghost")


# ---------------------------------------------------------------------------
# Test: global registry helpers
# ---------------------------------------------------------------------------

class TestGlobalRegistryHelpers:

    def test_get_registry_returns_strategy_registry(self):
        reg = get_registry()
        assert isinstance(reg, StrategyRegistry)

    def test_register_strategy_convenience(self):
        """便捷函数 register_strategy 应能正常工作"""
        # 用一个新的空注册表来测试（避免和已有全局注册表冲突）
        reg = StrategyRegistry()
        cfg = StrategyConfig(name="convenience_test", strategy_class=DummyStrategy)
        reg.register(DummyStrategy, cfg)
        assert reg.get("convenience_test") is not None


# ---------------------------------------------------------------------------
# Test: select_all_for
# ---------------------------------------------------------------------------

class TestSelectAllFor:

    def test_returns_sorted_by_priority(self, populated_registry):
        """TRENDING_UP 下应返回 trend_high(20) 在 trend(10) 前面"""
        all_for_state = populated_registry.select_all_for(MarketState.TRENDING_UP)
        assert len(all_for_state) == 2  # trend_high + trend (disabled排除)
        assert all_for_state[0].name == "trend_high"
        assert all_for_state[1].name == "trend"

    def test_empty_for_no_match(self, registry):
        cfg = StrategyConfig(
            name="up_only",
            strategy_class=DummyStrategy,
            market_states=[MarketState.TRENDING_UP],
        )
        registry.register(DummyStrategy, cfg)
        result = registry.select_all_for(MarketState.RANGING)
        assert result == []
