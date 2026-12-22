"""
Strategy Module
===============
策略模块：包含所有策略实现、风控、指标计算、注册表和切换机制
"""

from .base import BaseStrategy, StockData
from .trend import TrendFollowingStrategy
from .macd import MACDStrategy
from .momentum import MomentumStrategy
from .bollinger import BollingerBandsStrategy
from .kdj import KDJStrategy
from .multi_factor import MultiFactorStrategy
from .combined import CombinedIndicatorStrategy
from .config import MarketState, RiskLevel, SignalFrequency, StrategyConfig
from .registry import (
    StrategyRegistry,
    get_registry,
    register_strategy,
    initialize_default_registry,
)
from .data_models import BacktestTrade, BacktestResult, RiskMetrics, MonthlyReturn
from .metrics import (
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_calmar_ratio,
    calculate_volatility,
    calculate_var,
    calculate_cvar,
    calculate_information_ratio,
    calculate_max_consecutive_losses,
    calculate_win_loss_ratio,
    calculate_profit_factor,
    calculate_risk_metrics,
    calculate_monthly_returns,
    calculate_annual_returns,
)
from .position_sizing import DynamicDrawdownSizer, calculate_kelly_position
from .risk_manager import TradingRiskManager, RiskManager
from .advanced_risk import AdvancedRiskManager
from .plugins import (
    PluginRegistry,
    StrategyComposer,
    strategy_plugin,
    get_plugin_meta,
    list_all_plugins,
)
from .decorators import (
    cache_signals,
    validate_data,
    log_signal,
    safe_signal,
    require_indicator,
)
from .mean_reversion import MeanReversionStrategy
from .volume_price_divergence import VolumePriceDivergenceStrategy, DivergenceType, DivergenceSignal
from .strategy_benchmark import StrategyBenchmark, StrategyResult
from .multi_timeframe import MultiTimeframeConfirm, TimeframeAnalysis, MultiTimeframeResult, ConfirmationLevel
from .helpers import (
    normalize_signal,
    signal_to_int,
    int_to_signal,
    validate_market_data,
    validate_price_data,
    safe_rolling_mean,
    safe_pct_change,
    truncate_signals_for_display,
    count_signal_types,
    merge_signals,
    validate_strategy_params,
)

__all__ = [
    "BaseStrategy",
    "StockData",
    "TrendFollowingStrategy",
    "MACDStrategy",
    "MomentumStrategy",
    "BollingerBandsStrategy",
    "KDJStrategy",
    "MultiFactorStrategy",
    "CombinedIndicatorStrategy",
    # Registry
    "StrategyRegistry",
    "get_registry",
    "register_strategy",
    # Config
    "MarketState",
    "RiskLevel",
    "SignalFrequency",
    "StrategyConfig",
    # Data Models
    "BacktestTrade",
    "BacktestResult",
    "RiskMetrics",
    "MonthlyReturn",
    # Metrics
    "calculate_max_drawdown",
    "calculate_sharpe_ratio",
    "calculate_sortino_ratio",
    "calculate_calmar_ratio",
    "calculate_volatility",
    "calculate_var",
    "calculate_cvar",
    "calculate_information_ratio",
    "calculate_max_consecutive_losses",
    "calculate_win_loss_ratio",
    "calculate_profit_factor",
    "calculate_risk_metrics",
    "calculate_monthly_returns",
    "calculate_annual_returns",
    # Risk
    "DynamicDrawdownSizer",
    "TradingRiskManager",
    "RiskManager",  # 向后兼容别名，指向 TradingRiskManager
    "AdvancedRiskManager",
    "calculate_kelly_position",
    # Decorators
    "cache_signals",
    "validate_data",
    "log_signal",
    "safe_signal",
    "require_indicator",
    # Helpers
    "normalize_signal",
    "signal_to_int",
    "int_to_signal",
    "validate_market_data",
    "validate_price_data",
    "safe_rolling_mean",
    "safe_pct_change",
    "truncate_signals_for_display",
    "count_signal_types",
    "merge_signals",
    "validate_strategy_params",
    # New strategies (ECC迭代 - 策略竞争力提升)
    "MeanReversionStrategy",
    "VolumePriceDivergenceStrategy",
    "DivergenceType",
    "DivergenceSignal",
    "StrategyBenchmark",
    "StrategyResult",
    "MultiTimeframeConfirm",
    "TimeframeAnalysis",
    "MultiTimeframeResult",
    "ConfirmationLevel",
    # Plugin System (ECC迭代 - 可扩展性提升)
    "PluginRegistry",
    "StrategyComposer",
    "strategy_plugin",
    "get_plugin_meta",
    "list_all_plugins",
]
