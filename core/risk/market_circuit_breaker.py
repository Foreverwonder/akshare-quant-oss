"""
市场熔断器 - 向后兼容模块

⚠️ 此模块已合并到 circuit_breaker.py，此处仅为兼容性垫片。
所有功能已保留在新模块中，旧导入路径无需修改即可正常工作。

新代码应直接从 circuit_breaker 导入:
    from core.risk.circuit_breaker import MarketCircuitBreaker

旧导入仍然可用:
    from core.risk.market_circuit_breaker import MarketCircuitBreaker
"""

from .circuit_breaker import (
    MarketCircuitBreaker,
    MarketState,
    CircuitBreakerType,
    CircuitBreakerConfig,
    CircuitBreakerEvent,
    get_market_circuit_breaker,
    reset_market_circuit_breaker,
    MarketCircuitState,
    PriceData,
    MarketCircuitStatus,
    MarketCircuitBreakerManager,
    DataSourceCircuitBreaker,
    DataSourceCircuitState,
    CircuitState,
)

__all__ = [
    'MarketCircuitBreaker',
    'MarketState',
    'MarketCircuitState',
    'CircuitBreakerType',
    'CircuitBreakerConfig',
    'CircuitBreakerEvent',
    'get_market_circuit_breaker',
    'reset_market_circuit_breaker',
    'PriceData',
    'MarketCircuitStatus',
    'MarketCircuitBreakerManager',
    'DataSourceCircuitBreaker',
    'DataSourceCircuitState',
    'CircuitState',
]
