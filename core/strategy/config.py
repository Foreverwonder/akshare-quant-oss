"""
Strategy Configuration
======================
策略配置模块，定义策略注册所需的配置数据结构。
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class MarketState(Enum):
    """市场状态枚举"""
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    RANGING = "ranging"
    VOLATILE = "volatile"


class RiskLevel(Enum):
    """风险等级"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SignalFrequency(Enum):
    """信号频率"""
    HIGH = "high"       # 频繁交易
    MEDIUM = "medium"   # 适量交易
    LOW = "low"         # 低频交易


@dataclass
class StrategyConfig:
    """策略配置数据类

    Attributes:
        name: 策略名称（唯一标识）
        strategy_class: 策略类（继承 BaseStrategy）
        description: 策略描述
        market_states: 适用的市场状态列表
        risk_level: 风险等级
        signal_frequency: 信号频率
        priority: 优先级（数值越大优先级越高，默认 0）
        params: 传给策略构造函数的参数
        enabled: 是否启用该策略
        metadata: 额外元数据
    """
    name: str
    strategy_class: Any  # Type[BaseStrategy]
    description: str = ""
    market_states: List[MarketState] = field(default_factory=lambda: [
        MarketState.TRENDING_UP,
        MarketState.TRENDING_DOWN,
        MarketState.RANGING,
        MarketState.VOLATILE,
    ])
    risk_level: RiskLevel = RiskLevel.MEDIUM
    signal_frequency: SignalFrequency = SignalFrequency.MEDIUM
    priority: int = 0
    params: Dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """验证配置的有效性"""
        if not self.name or not self.name.strip():
            raise ValueError("strategy name cannot be empty")
        if self.strategy_class is None:
            raise ValueError("strategy_class cannot be None")
        if not self.market_states:
            raise ValueError("market_states cannot be empty")
