"""
Unified Technical Indicators Library
=====================================
Central module for all technical indicators used across the quant system.

All indicator functions follow the same signature:
    - Input:  pd.DataFrame or pd.Series
    - Output: pd.Series or pd.DataFrame

Usage:
    from core.indicators import sma, ema, rsi, macd, kdj, bollinger_bands, atr, adx
    from core.indicators.trend import sma, ema, macd, adx
    from core.indicators.momentum import rsi, kdj, stoch
    from core.indicators.volatility import bollinger_bands, atr
    from core.indicators.volume import obv, vwma
"""

from .trend import sma, ema, macd, adx
from .momentum import rsi, kdj, stoch
from .volatility import bollinger_bands, atr
from .volume import obv, vwma

__all__ = [
    # Trend
    "sma",
    "ema", 
    "macd",
    "adx",
    # Momentum
    "rsi",
    "kdj",
    "stoch",
    # Volatility
    "bollinger_bands",
    "atr",
    # Volume
    "obv",
    "vwma",
]
