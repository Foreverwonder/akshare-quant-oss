"""
量化交易系统 - 策略框架
向后兼容层：所有类/函数实际定义在 core.strategy 的子模块中
"""

# ── Data Classes & Data Models ──
from core.strategy.base import BaseStrategy, StockData
from core.strategy.data_models import BacktestTrade, BacktestResult, RiskMetrics, MonthlyReturn

# ── Strategy Implementations ──
from core.strategy.trend import TrendFollowingStrategy
from core.strategy.momentum import MomentumStrategy
from core.strategy.macd import MACDStrategy
from core.strategy.bollinger import BollingerBandsStrategy
from core.strategy.kdj import KDJStrategy
from core.strategy.multi_factor import MultiFactorStrategy
from core.strategy.combined import CombinedIndicatorStrategy

# ── Performance Metrics ──
from core.strategy.metrics import (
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

# ── Risk Management ──
from core.strategy.position_sizing import DynamicDrawdownSizer, calculate_kelly_position
from core.strategy.risk_manager import TradingRiskManager, RiskManager
from core.strategy.advanced_risk import AdvancedRiskManager

# ── Decorators ──
from core.strategy.decorators import (
    cache_signals,
    validate_data,
    log_signal,
    safe_signal,
    require_indicator,
)

# ── Helpers ──
from core.strategy.helpers import (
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

# ── Re-export common __all__ for backwards compatibility ──
__all__ = [
    # Data
    "StockData",
    "BacktestTrade",
    "BacktestResult",
    "RiskMetrics",
    "MonthlyReturn",
    # Strategies
    "BaseStrategy",
    "TrendFollowingStrategy",
    "MomentumStrategy",
    "MACDStrategy",
    "BollingerBandsStrategy",
    "KDJStrategy",
    "MultiFactorStrategy",
    "CombinedIndicatorStrategy",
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
    "RiskManager",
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
]
