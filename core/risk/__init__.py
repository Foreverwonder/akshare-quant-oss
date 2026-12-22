"""
Core Risk Module

风控模块，包含风险指标计算和风控管理

⚠️ P7-21: market_circuit_breaker.py 已合并到 circuit_breaker.py
通过 backward compatibility shim 保持旧导入路径可用
"""

from .metrics import (
    LogLevel,
    RiskEventType,
    RiskEvent,
    TradeLog,
    PositionSnapshot,
    CapitalSnapshot,
    RiskMetrics,
    RiskMetricsSnapshot,
    StrategyPerformance,
    calculate_var,
    calculate_cvar,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_max_drawdown,
    calculate_win_loss_ratio,
    calculate_profit_factor,
    calculate_calmar_ratio,
)

from .manager import (
    StrategyRiskManager,
    EnhancedRiskControlLogger,
    RealTimeRiskMonitor,
)

# ── 向后兼容别名 ──
# core/risk/manager.py 中的 RiskManager 已重命名为 StrategyRiskManager
# 以区分于 core/strategy/risk_manager.py 中的 TradingRiskManager
# 旧代码仍可使用 RiskManager，会自动指向 StrategyRiskManager
RiskManager = StrategyRiskManager

# ── 统一熔断器模块 (P7-21 合并后) ──
# 主导入路径
from .circuit_breaker import (
    # Enums
    MarketCircuitState,
    MarketState,               # 别名 (旧 market_circuit_breaker.py)
    CircuitBreakerType,
    DataSourceCircuitState,
    CircuitState,              # 别名 (旧 akshare_data.py)
    # Data classes
    PriceData,
    MarketCircuitStatus,
    CircuitBreakerEvent,
    CircuitBreakerConfig,
    # 主核心类
    MarketCircuitBreaker,
    MarketCircuitBreakerManager,
    CircuitBreakerMixin,
    CircuitBreakerExecutor,
    DataSourceCircuitBreaker,
    # 便捷函数
    get_market_circuit_breaker,
    reset_market_circuit_breaker,
    get_data_source_breaker_status,
    reset_data_source_breakers,
)

__all__ = [
    # Enums
    'LogLevel',
    'RiskEventType',
    'MarketCircuitState',
    'MarketState',
    'CircuitBreakerType',
    'DataSourceCircuitState',
    'CircuitState',
    # Data classes
    'RiskEvent',
    'TradeLog',
    'PositionSnapshot',
    'CapitalSnapshot',
    'RiskMetrics',
    'RiskMetricsSnapshot',
    'StrategyPerformance',
    'MarketCircuitStatus',
    'CircuitBreakerConfig',
    'PriceData',
    'CircuitBreakerEvent',
    # Functions
    'calculate_var',
    'calculate_cvar',
    'calculate_sharpe_ratio',
    'calculate_sortino_ratio',
    'calculate_max_drawdown',
    'calculate_win_loss_ratio',
    'calculate_profit_factor',
    'calculate_calmar_ratio',
    # Managers
    'StrategyRiskManager',
    'RiskManager',  # 向后兼容别名
    'EnhancedRiskControlLogger',
    'RealTimeRiskMonitor',
    'MarketCircuitBreaker',
    'MarketCircuitBreakerManager',
    'CircuitBreakerMixin',
    'CircuitBreakerExecutor',
    'DataSourceCircuitBreaker',
    'get_market_circuit_breaker',
    'reset_market_circuit_breaker',
    'get_data_source_breaker_status',
    'reset_data_source_breakers',
]
