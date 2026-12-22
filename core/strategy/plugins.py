"""
Strategy Plugin System
=======================

Provides a plugin-based architecture for easy strategy extension.

Features:
- @strategy_plugin decorator for plugin registration
- Auto-discovery of plugins from directory
- PluginRegistry with tag-based filtering
- StrategyComposer for combining multiple strategies

Usage:
    from core.strategy.plugins import strategy_plugin, PluginRegistry

    @strategy_plugin(
        name="MyStrategy",
        author="Author",
        version="1.0.0",
        tags=["momentum", "breakout"],
        description="My custom strategy"
    )
    class MyStrategy(BaseStrategy):
        def generate_signals(self, code, df):
            return ["BUY"]
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Optional, Type

# ─────────────────────────────────────────────────────────────────────────────
# Decorator
# ─────────────────────────────────────────────────────────────────────────────

_PLUGIN_METADATA: Dict[str, Dict[str, Any]] = {}


def strategy_plugin(
    *,
    name: str,
    author: str = "unknown",
    version: str = "0.0.0",
    tags: Optional[List[str]] = None,
    description: str = "",
) -> Callable[[Type], Type]:
    """Decorator to register a strategy as a plugin.

    Args:
        name: Unique plugin name
        author: Plugin author
        version: Plugin version string
        tags: List of category tags for filtering (e.g. ["momentum", "breakout"])
        description: Human-readable plugin description

    Returns:
        Decorated class with plugin metadata attached
    """

    def decorator(cls: Type) -> Type:
        meta = {
            "name": name,
            "author": author,
            "version": version,
            "tags": tags or [],
            "description": description,
            "class": cls,
        }
        cls._plugin_meta = meta
        _PLUGIN_METADATA[name] = meta
        return cls

    return decorator


def get_plugin_meta(name: str) -> Optional[Dict[str, Any]]:
    """Return plugin metadata by name, or None if not registered."""
    return _PLUGIN_METADATA.get(name)


def list_all_plugins() -> Dict[str, Dict[str, Any]]:
    """Return all registered plugin metadata (copies, no 'class' key)."""
    return {
        name: {k: v for k, v in meta.items() if k != "class"}
        for name, meta in _PLUGIN_METADATA.items()
    }


# ─────────────────────────────────────────────────────────────────────────────
# PluginRegistry
# ─────────────────────────────────────────────────────────────────────────────


class PluginRegistry:
    """Strategy plugin registry with auto-discovery and tag-based filtering."""

    def __init__(self):
        self._meta: Dict[str, Dict[str, Any]] = {}

    def register_plugin(
        self,
        strategy_class: Type,
        *,
        name: str,
        author: str = "unknown",
        version: str = "0.0.0",
        tags: Optional[List[str]] = None,
        description: str = "",
    ) -> None:
        """Register a strategy as a plugin."""
        meta = {
            "name": name,
            "author": author,
            "version": version,
            "tags": tags or [],
            "description": description,
            "class": strategy_class,
        }
        self._meta[name] = meta
        # Also register in global _PLUGIN_METADATA so get_plugin_meta / StrategyComposer can find the class
        _PLUGIN_METADATA[name] = meta

    def discover_plugins(self, directory: str) -> int:
        """Auto-discover and load plugin modules from a directory.

        Imports each *.py file (not __*) and registers classes decorated
        with @strategy_plugin.

        Args:
            directory: Path to the plugins directory

        Returns:
            Number of plugins discovered and registered
        """
        discovered = 0
        directory_path = Path(directory)

        if not directory_path.is_dir():
            return 0

        for file_path in directory_path.iterdir():
            if file_path.suffix != ".py" or file_path.name.startswith("_"):
                continue

            module_name = file_path.stem
            spec = importlib.util.spec_from_file_location(module_name, file_path)
            if spec is None or spec.loader is None:
                continue

            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module

            try:
                spec.loader.exec_module(module)
            except Exception:
                continue

            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if not isinstance(attr, type):
                    continue
                if not hasattr(attr, "_plugin_meta"):
                    continue

                meta = attr._plugin_meta
                self.register_plugin(
                    attr,
                    name=meta["name"],
                    author=meta["author"],
                    version=meta["version"],
                    tags=meta["tags"],
                    description=meta["description"],
                )
                discovered += 1

        return discovered

    def list_by_tag(self, tag: str) -> List[Dict[str, Any]]:
        """Return all plugins that have the given tag."""
        return [
            {k: v for k, v in meta.items() if k != "class"}
            for meta in self._meta.values()
            if tag in meta.get("tags", [])
        ]

    def list_tags(self) -> List[str]:
        """Return a sorted list of all unique tags across registered plugins."""
        tags: set = set()
        for meta in self._meta.values():
            tags.update(meta.get("tags", []))
        return sorted(tags)

    def validate_plugin(self, name: str) -> bool:
        """Sanity-check a registered plugin by instantiating it.

        Creates a minimal DataFrame and verifies the strategy can be called
        without error.
        """
        meta = self._meta.get(name)
        if meta is None:
            return False
        strategy_class = meta.get("class")
        if strategy_class is None:
            return False

        try:
            import pandas as pd

            instance = strategy_class()
            test_df = pd.DataFrame(
                {"close": [100.0, 101.0, 102.0] * 10, "volume": [1000.0] * 30}
            )
            result = instance.generate_signals("TEST", test_df)
            return isinstance(result, list) and all(
                s in ("BUY", "SELL", "HOLD") for s in result
            )
        except Exception:
            return False

    def get_plugin_meta(self, name: str) -> Optional[Dict[str, Any]]:
        """Return metadata for a plugin (excludes the class object)."""
        meta = self._meta.get(name)
        if meta is None:
            return None
        return {k: v for k, v in meta.items() if k != "class"}

    def list_all(self) -> List[Dict[str, Any]]:
        """Return metadata for all registered plugins."""
        return [self.get_plugin_meta(name) for name in self._meta]


# ─────────────────────────────────────────────────────────────────────────────
# StrategyComposer
# ─────────────────────────────────────────────────────────────────────────────


class StrategyComposer:
    """Combines multiple strategies into a meta-strategy.

    Supports two combination modes:
    - 'vote': Equal-weight voting (majority decides)
    - 'weighted': Weighted signal aggregation (weights sum to 1.0)

    The standard generate_signals(code, df) interface is used.
    """

    def __init__(
        self,
        strategy_names: List[str],
        *,
        weights: Optional[Dict[str, float]] = None,
        mode: str = "vote",
    ):
        if mode not in ("vote", "weighted"):
            raise ValueError("mode must be 'vote' or 'weighted'")
        if not strategy_names:
            raise ValueError("strategy_names cannot be empty")

        self.strategy_names = list(strategy_names)
        self.mode = mode
        self._weights: Dict[str, float] = {}

        if mode == "weighted":
            if weights is None:
                w = 1.0 / len(strategy_names)
                self._weights = {name: w for name in strategy_names}
            else:
                self._weights = dict(weights)
                total = sum(self._weights.values())
                if abs(total - 1.0) > 1e-6:
                    self._weights = {k: v / total for k, v in self._weights.items()}
        else:
            self._weights = {name: 1.0 for name in strategy_names}

        # Validate all strategy names are known plugins
        registered = list_all_plugins()
        for name in self.strategy_names:
            if name not in registered:
                raise ValueError(
                    f"Strategy '{name}' is not registered as a plugin. "
                    f"Available: {list(registered.keys())}"
                )

    def get_weight(self, name: str) -> float:
        """Return the weight for a constituent strategy."""
        return self._weights.get(name, 0.0)

    @property
    def weights(self) -> Dict[str, float]:
        """Return a copy of the weight map."""
        return dict(self._weights)

    def generate_signals(self, code: str, df) -> List[str]:
        """Generate combined signals from all constituent strategies.

        Args:
            code: Stock code
            df: Price/volume DataFrame

        Returns:
            A list with the composite signal, e.g. ["BUY"]
        """
        signals: Dict[str, str] = {}
        numeric_scores: Dict[str, float] = {}
        signal_map = {"BUY": 1, "SELL": -1, "HOLD": 0}

        for name in self.strategy_names:
            meta = get_plugin_meta(name)
            if meta is None:
                continue
            strategy_class = meta.get("class")
            if strategy_class is None:
                continue

            try:
                instance = strategy_class()
                raw = instance.generate_signals(code, df)
                sig = raw[0] if raw else "HOLD"
            except Exception:
                sig = "HOLD"

            signals[name] = sig
            numeric_scores[name] = signal_map.get(sig, 0)

        if self.mode == "vote":
            buy_votes = sum(1 for s in signals.values() if s == "BUY")
            sell_votes = sum(1 for s in signals.values() if s == "SELL")
            n = max(len(signals), 1)

            if buy_votes > n / 2:
                return ["BUY"]
            elif sell_votes > n / 2:
                return ["SELL"]
            else:
                return ["HOLD"]
        else:
            # weighted
            total = sum(
                numeric_scores.get(n, 0) * self._weights.get(n, 0)
                for n in self.strategy_names
            )
            if total > 0.1:
                return ["BUY"]
            elif total < -0.1:
                return ["SELL"]
            else:
                return ["HOLD"]
