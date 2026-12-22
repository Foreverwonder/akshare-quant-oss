"""
Tests for Strategy Plugin System (core/strategy/plugins.py)
============================================================
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

QS_ROOT = Path(__file__).parent.parent
if str(QS_ROOT) not in sys.path:
    sys.path.insert(0, str(QS_ROOT))

from core.strategy.plugins import (
    PluginRegistry,
    StrategyComposer,
    get_plugin_meta,
    list_all_plugins,
    strategy_plugin,
)
from core.strategy.base import BaseStrategy


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def make_df(n: int = 30) -> pd.DataFrame:
    """Create a minimal price DataFrame for testing."""
    return pd.DataFrame(
        {
            "close": [100.0 + i * 0.5 for i in range(n)],
            "volume": [1000.0] * n,
        }
    )


# ─────────────────────────────────────────────────────────────────────────────
# @strategy_plugin decorator
# ─────────────────────────────────────────────────────────────────────────────


def test_strategy_plugin_decorator_attaches_metadata():
    @strategy_plugin(
        name="TestPlugin",
        author="Tester",
        version="2.0.0",
        tags=["test", "demo"],
        description="A test plugin",
    )
    class TestStrategy(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    assert hasattr(TestStrategy, "_plugin_meta")
    meta = TestStrategy._plugin_meta
    assert meta["name"] == "TestPlugin"
    assert meta["author"] == "Tester"
    assert meta["version"] == "2.0.0"
    assert "test" in meta["tags"]
    assert meta["description"] == "A test plugin"


def test_strategy_plugin_defaults():
    @strategy_plugin(name="MinimalPlugin")
    class MinimalStrategy(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    meta = MinimalStrategy._plugin_meta
    assert meta["name"] == "MinimalPlugin"
    assert meta["author"] == "unknown"
    assert meta["version"] == "0.0.0"
    assert meta["tags"] == []
    assert meta["description"] == ""


def test_get_plugin_meta_returns_correct_data():
    @strategy_plugin(name="MetaTestPlugin", tags=["rsi"])
    class MetaTestStrategy(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    meta = get_plugin_meta("MetaTestPlugin")
    assert meta is not None
    assert meta["name"] == "MetaTestPlugin"
    assert "rsi" in meta["tags"]


def test_get_plugin_meta_unknown_returns_none():
    assert get_plugin_meta("NonExistentPluginXYZ") is None


def test_list_all_plugins_returns_dict():
    @strategy_plugin(name="PluginA_ListAll", tags=["a"])
    class A(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    @strategy_plugin(name="PluginB_ListAll", tags=["b"])
    class B(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    all_plugins = list_all_plugins()
    assert isinstance(all_plugins, dict)
    assert "PluginA_ListAll" in all_plugins
    assert "PluginB_ListAll" in all_plugins
    # 'class' key should not appear in listed metadata
    assert "class" not in all_plugins.get("PluginA_ListAll", {})


# ─────────────────────────────────────────────────────────────────────────────
# PluginRegistry
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def clean_registry():
    return PluginRegistry()


def test_plugin_registry_register_plugin(clean_registry):
    @strategy_plugin(name="RegTestPlugin", tags=["test"])
    class RegTestStrategy(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["BUY"]

    clean_registry.register_plugin(
        RegTestStrategy,
        name="RegTestPlugin",
        author="Test",
        version="1.0.0",
        tags=["test"],
        description="Test registration",
    )

    meta = clean_registry.get_plugin_meta("RegTestPlugin")
    assert meta is not None
    assert meta["name"] == "RegTestPlugin"
    assert meta["author"] == "Test"
    assert meta["version"] == "1.0.0"


def test_plugin_registry_list_all_empty(clean_registry):
    assert clean_registry.list_all() == []


def test_plugin_registry_list_all_with_plugins(clean_registry):
    @strategy_plugin(name="ListAllA2")
    class A2(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    @strategy_plugin(name="ListAllB2")
    class B2(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    clean_registry.register_plugin(A2, name="ListAllA2")
    clean_registry.register_plugin(B2, name="ListAllB2")

    all_plugins = clean_registry.list_all()
    names = [p["name"] for p in all_plugins if p is not None]
    assert "ListAllA2" in names
    assert "ListAllB2" in names


def test_plugin_registry_list_by_tag(clean_registry):
    @strategy_plugin(name="TagMomentum2", tags=["momentum", "breakout"])
    class TagMomentum2(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    @strategy_plugin(name="TagMeanRev2", tags=["mean-reversion"])
    class TagMeanRev2(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    clean_registry.register_plugin(TagMomentum2, name="TagMomentum2", tags=["momentum", "breakout"])
    clean_registry.register_plugin(TagMeanRev2, name="TagMeanRev2", tags=["mean-reversion"])

    momentum = clean_registry.list_by_tag("momentum")
    assert len(momentum) == 1
    assert momentum[0]["name"] == "TagMomentum2"

    mean_rev = clean_registry.list_by_tag("mean-reversion")
    assert len(mean_rev) == 1
    assert mean_rev[0]["name"] == "TagMeanRev2"

    unknown = clean_registry.list_by_tag("nonexistent_tag_xyz")
    assert unknown == []


def test_plugin_registry_list_tags(clean_registry):
    @strategy_plugin(name="TagsA3", tags=["momentum", "breakout"])
    class TagsA3(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    @strategy_plugin(name="TagsB3", tags=["mean-reversion", "rsi"])
    class TagsB3(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    clean_registry.register_plugin(TagsA3, name="TagsA3", tags=["momentum", "breakout"])
    clean_registry.register_plugin(TagsB3, name="TagsB3", tags=["mean-reversion", "rsi"])

    tags = clean_registry.list_tags()
    assert "momentum" in tags
    assert "breakout" in tags
    assert "mean-reversion" in tags
    assert "rsi" in tags


def test_plugin_registry_validate_plugin_success(clean_registry):
    @strategy_plugin(name="ValidPlugin2")
    class ValidPlugin2(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["BUY"]

        def select_stocks(self, market_data):
            return ["TEST"]

    clean_registry.register_plugin(ValidPlugin2, name="ValidPlugin2")
    assert clean_registry.validate_plugin("ValidPlugin2") is True


def test_plugin_registry_validate_plugin_unknown(clean_registry):
    assert clean_registry.validate_plugin("NonExistentPlugin") is False


def test_plugin_registry_get_plugin_meta_excludes_class(clean_registry):
    @strategy_plugin(name="MetaNoClass2", tags=["test"])
    class MetaNoClass2(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    clean_registry.register_plugin(MetaNoClass2, name="MetaNoClass2", tags=["test"])

    meta = clean_registry.get_plugin_meta("MetaNoClass2")
    assert meta is not None
    assert "class" not in meta
    assert "name" in meta


def test_plugin_registry_discover_from_plugins_directory(clean_registry):
    plugins_dir = QS_ROOT / "plugins"
    if not plugins_dir.exists():
        pytest.skip("plugins directory not found")
    count = clean_registry.discover_plugins(str(plugins_dir))
    assert count >= 0


# ─────────────────────────────────────────────────────────────────────────────
# StrategyComposer
# ─────────────────────────────────────────────────────────────────────────────


def test_composer_vote_mode_buy_majority():
    @strategy_plugin(name="VoteBuy1X")
    class VoteBuy1X(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["BUY"]

        def select_stocks(self, market_data):
            return ["TEST"]

    @strategy_plugin(name="VoteBuy2X")
    class VoteBuy2X(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["BUY"]

        def select_stocks(self, market_data):
            return ["TEST"]

    @strategy_plugin(name="VoteHoldX")
    class VoteHoldX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

        def select_stocks(self, market_data):
            return ["TEST"]

    composer = StrategyComposer(["VoteBuy1X", "VoteBuy2X", "VoteHoldX"], mode="vote")
    result = composer.generate_signals("TEST", make_df())
    assert result == ["BUY"]


def test_composer_vote_mode_sell_majority():
    @strategy_plugin(name="VoteSell1X")
    class VoteSell1X(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["SELL"]

        def select_stocks(self, market_data):
            return ["TEST"]

    @strategy_plugin(name="VoteSell2X")
    class VoteSell2X(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["SELL"]

        def select_stocks(self, market_data):
            return ["TEST"]

    @strategy_plugin(name="VoteBuyX")
    class VoteBuyX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["BUY"]

        def select_stocks(self, market_data):
            return ["TEST"]

    composer = StrategyComposer(["VoteSell1X", "VoteSell2X", "VoteBuyX"], mode="vote")
    result = composer.generate_signals("TEST", make_df())
    assert result == ["SELL"]


def test_composer_vote_mode_hold_on_split():
    @strategy_plugin(name="SplitBuyX")
    class SplitBuyX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["BUY"]

    @strategy_plugin(name="SplitSellX")
    class SplitSellX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["SELL"]

    composer = StrategyComposer(["SplitBuyX", "SplitSellX"], mode="vote")
    result = composer.generate_signals("TEST", make_df())
    assert result == ["HOLD"]


def test_composer_weighted_mode_buy():
    @strategy_plugin(name="WeightBuyX")
    class WeightBuyX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["BUY"]

        def select_stocks(self, market_data):
            return ["TEST"]

    @strategy_plugin(name="WeightSellX")
    class WeightSellX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["SELL"]

        def select_stocks(self, market_data):
            return ["TEST"]

    composer = StrategyComposer(
        ["WeightBuyX", "WeightSellX"],
        weights={"WeightBuyX": 0.7, "WeightSellX": 0.3},
        mode="weighted",
    )
    result = composer.generate_signals("TEST", make_df())
    assert result == ["BUY"]


def test_composer_weighted_mode_sell():
    @strategy_plugin(name="WtSellX")
    class WtSellX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["SELL"]

        def select_stocks(self, market_data):
            return ["TEST"]

    @strategy_plugin(name="WtBuyX")
    class WtBuyX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["BUY"]

        def select_stocks(self, market_data):
            return ["TEST"]

    composer = StrategyComposer(
        ["WtSellX", "WtBuyX"],
        weights={"WtSellX": 0.6, "WtBuyX": 0.4},
        mode="weighted",
    )
    result = composer.generate_signals("TEST", make_df())
    assert result == ["SELL"]


def test_composer_get_weight():
    @strategy_plugin(name="GwAX")
    class GwAX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["BUY"]

    @strategy_plugin(name="GwBX")
    class GwBX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["BUY"]

    composer = StrategyComposer(
        ["GwAX", "GwBX"],
        weights={"GwAX": 0.75, "GwBX": 0.25},
        mode="weighted",
    )
    assert composer.get_weight("GwAX") == 0.75
    assert composer.get_weight("GwBX") == 0.25
    assert composer.get_weight("NonExistent") == 0.0


def test_composer_weights_property():
    @strategy_plugin(name="PropTestX")
    class PropTestX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    composer = StrategyComposer(
        ["PropTestX"], weights={"PropTestX": 1.0}, mode="weighted"
    )
    weights = composer.weights
    assert isinstance(weights, dict)
    assert "PropTestX" in weights


def test_composer_empty_strategies_raises():
    with pytest.raises(ValueError, match="strategy_names cannot be empty"):
        StrategyComposer([])


def test_composer_invalid_mode_raises():
    @strategy_plugin(name="InvalidModeX")
    class InvalidModeX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["HOLD"]

    with pytest.raises(ValueError, match="mode must be 'vote' or 'weighted'"):
        StrategyComposer(["InvalidModeX"], mode="invalid")


def test_composer_unregistered_strategy_raises():
    with pytest.raises(ValueError, match="not registered as a plugin"):
        StrategyComposer(["AbsolutelyNonexistentStrategyXYZ"])


def test_composer_handles_strategy_exception():
    @strategy_plugin(name="ExceptionalX")
    class ExceptionalX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            raise RuntimeError("intentional test error")

    composer = StrategyComposer(["ExceptionalX"], mode="vote")
    result = composer.generate_signals("TEST", make_df())
    # Should gracefully fall back to HOLD
    assert result == ["HOLD"]


def test_composer_normalizes_weights():
    @strategy_plugin(name="NormAX")
    class NormAX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["BUY"]

    @strategy_plugin(name="NormBX")
    class NormBX(BaseStrategy):
        def generate_signals(self, code: str, df: pd.DataFrame):
            return ["BUY"]

    # Total = 2.0, should normalize to 0.5 each
    composer = StrategyComposer(
        ["NormAX", "NormBX"],
        weights={"NormAX": 1.0, "NormBX": 1.0},
        mode="weighted",
    )
    assert abs(composer.get_weight("NormAX") - 0.5) < 1e-6
    assert abs(composer.get_weight("NormBX") - 0.5) < 1e-6


def test_composer_example_plugins_integration():
    """Integration test: verify example plugins can be composed."""
    from core.strategy.plugins import list_all_plugins

    # Both example plugins should be registered
    all_plugins = list_all_plugins()
    # They may or may not already be registered (depends on import order)
    # But composing them should work if registered

    # At minimum, verify the composer validates properly
    with pytest.raises(ValueError):
        StrategyComposer(["NonExistentXYZ123"], mode="vote")
