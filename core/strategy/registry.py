"""
Strategy Registry
=================
策略注册表和自动切换机制。

功能：
- 注册策略：将策略类及其配置注册到系统中
- 获取策略：按名称获取已注册策略
- 列出策略：列出所有已注册策略
- 自动切换：根据市场状态自动选择最优策略
"""

from enum import Enum
from typing import Any, Dict, List, Optional, Type

from .config import MarketState, StrategyConfig
from .base import BaseStrategy


class StrategyRegistry:
    """策略注册表

    集中管理所有可用策略，支持根据市场状态自动选择最优策略。
    """

    def __init__(self):
        self._strategies: Dict[str, StrategyConfig] = {}

    def register(self, strategy_class: Type[BaseStrategy], config: StrategyConfig) -> None:
        """注册策略

        Args:
            strategy_class: 策略类，必须是 BaseStrategy 的子类
            config: 策略配置

        Raises:
            ValueError: 策略名已存在 或 策略类不是 BaseStrategy 的子类
        """
        if config.name in self._strategies:
            raise ValueError(
                f"策略 '{config.name}' 已注册，不能重复注册。"
                f"请先调用 unregister() 或使用不同的名称。"
            )

        # 验证策略类继承关系
        try:
            if not issubclass(strategy_class, BaseStrategy):
                raise TypeError(
                    f"策略类 {strategy_class.__name__} 必须继承自 BaseStrategy"
                )
        except TypeError:
            if not isinstance(strategy_class, type) or not issubclass(strategy_class, BaseStrategy):
                raise TypeError(
                    f"strategy_class 必须是继承 BaseStrategy 的类"
                )

        self._strategies[config.name] = config

    def unregister(self, name: str) -> bool:
        """移除已注册的策略

        Args:
            name: 策略名称

        Returns:
            True 如果成功移除，False 如果策略不存在
        """
        if name in self._strategies:
            del self._strategies[name]
            return True
        return False

    def get(self, name: str) -> Optional[StrategyConfig]:
        """获取指定策略配置

        Args:
            name: 策略名称

        Returns:
            策略配置，不存在则返回 None
        """
        return self._strategies.get(name)

    def get_instance(self, name: str, **overrides: Any) -> BaseStrategy:
        """获取策略实例

        根据注册配置创建策略实例，并可通过 overrides 覆盖参数。

        Args:
            name: 策略名称
            **overrides: 覆盖策略构造参数的关键字参数

        Returns:
            策略实例

        Raises:
            KeyError: 策略不存在
        """
        if name not in self._strategies:
            raise KeyError(f"策略 '{name}' 未注册")

        config = self._strategies[name]
        strategy = config.strategy_class(**{**config.params, **overrides})
        return strategy

    def list_all(self) -> List[StrategyConfig]:
        """列出所有已注册的策略

        Returns:
            策略配置列表（按注册顺序）
        """
        return list(self._strategies.values())

    def list_enabled(self) -> List[StrategyConfig]:
        """列出所有已启用的策略

        Returns:
            已启用的策略配置列表
        """
        return [cfg for cfg in self._strategies.values() if cfg.enabled]

    def select_best(self, market_state: MarketState) -> Optional[StrategyConfig]:
        """根据市场状态选择最优策略

        选择逻辑：
        1. 筛选适用于该市场状态的已启用策略
        2. 按优先级排序（priority 高的优先）
        3. 返回优先级最高的策略

        Args:
            market_state: 当前市场状态

        Returns:
            最优策略配置，若无适用策略则返回 None
        """
        candidates = [
            cfg for cfg in self._strategies.values()
            if cfg.enabled and market_state in cfg.market_states
        ]

        if not candidates:
            return None

        # 按优先级排序（高优先级在前）
        candidates.sort(key=lambda c: c.priority, reverse=True)
        return candidates[0]

    def select_all_for(self, market_state: MarketState) -> List[StrategyConfig]:
        """获取适用于某市场状态的所有策略（按优先级排序）

        Args:
            market_state: 市场状态

        Returns:
            适用的策略配置列表
        """
        candidates = [
            cfg for cfg in self._strategies.values()
            if cfg.enabled and market_state in cfg.market_states
        ]
        candidates.sort(key=lambda c: c.priority, reverse=True)
        return candidates

    def count(self) -> int:
        """返回已注册策略数量"""
        return len(self._strategies)

    def clear(self) -> None:
        """清空所有已注册策略"""
        self._strategies.clear()


# ---------------------------------------------------------------------------
# 全局单例 —— 方便直接导入使用
# ---------------------------------------------------------------------------

_default_registry = StrategyRegistry()


def get_registry() -> StrategyRegistry:
    """获取全局默认策略注册表"""
    return _default_registry


def register_strategy(strategy_class: Type[BaseStrategy], config: StrategyConfig) -> None:
    """便捷函数：注册策略到全局注册表"""
    _default_registry.register(strategy_class, config)


# ---------------------------------------------------------------------------
# 自动注册已存在的策略（示例注册）
# ---------------------------------------------------------------------------

def initialize_default_registry():
    """Initialize default built-in strategies into the global registry.

    This is idempotent: if default strategies are already registered,
    subsequent calls are safe (they skip already-registered names).
    """
    _auto_register_defaults()


def _auto_register_defaults():
    """将系统已有的策略注册到全局注册表中
    
    幂等：已注册的同名策略会被跳过，不会报错。
    """
    from .macd import MACDStrategy
    from .bollinger import BollingerBandsStrategy
    from .momentum import MomentumStrategy
    from .trend import TrendFollowingStrategy

    from .config import RiskLevel

    def _safe_register(strategy_class, config):
        """尝试注册，若已存在则跳过"""
        try:
            _default_registry.register(strategy_class, config)
        except ValueError:
            pass  # Already registered, skip

    # MACD 策略 — 适合趋势行情
    _safe_register(MACDStrategy, StrategyConfig(
        name="macd",
        strategy_class=MACDStrategy,
        description="MACD金叉/死叉策略",
        market_states=[MarketState.TRENDING_UP, MarketState.TRENDING_DOWN],
        risk_level=RiskLevel.MEDIUM,
        priority=10,
        params={"fast": 12, "slow": 26, "signal": 9},
    ))

    # 布林带策略 — 适合震荡行情
    _safe_register(BollingerBandsStrategy, StrategyConfig(
        name="bollinger",
        strategy_class=BollingerBandsStrategy,
        description="布林带均值回归策略",
        market_states=[MarketState.RANGING, MarketState.VOLATILE],
        risk_level=RiskLevel.LOW,
        priority=8,
        params={"period": 20, "std_dev": 2.0},
    ))

    # 动量(RSI)策略 — 适合高波动行情
    _safe_register(MomentumStrategy, StrategyConfig(
        name="momentum",
        strategy_class=MomentumStrategy,
        description="RSI动量策略",
        market_states=[MarketState.VOLATILE, MarketState.TRENDING_UP],
        risk_level=RiskLevel.HIGH,
        priority=5,
        params={"rsi_period": 14},
    ))

    # 趋势跟踪策略 — 适合趋势行情
    _safe_register(TrendFollowingStrategy, StrategyConfig(
        name="trend",
        strategy_class=TrendFollowingStrategy,
        description="均线趋势跟踪策略",
        market_states=[MarketState.TRENDING_UP, MarketState.TRENDING_DOWN],
        risk_level=RiskLevel.MEDIUM,
        priority=12,
        params={"short_ma": 5, "long_ma": 20},
    ))

