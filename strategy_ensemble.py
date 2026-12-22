"""
Strategy Ensemble Engine - Part 1: Core Components
多策略集成引擎核心组件
"""
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
import pandas as pd

from strategy_framework import BaseStrategy, StockData


class MarketRegime(str, Enum):
    STRONG_UPTREND = "strong_uptrend"
    WEAK_UPTREND = "weak_uptrend"
    RANGING = "ranging"
    WEAK_DOWNTREND = "weak_downtrend"
    STRONG_DOWNTREND = "strong_downtrend"
    HIGH_VOLATILITY = "high_volatility"


@dataclass
class RegimeConfig:
    regime: MarketRegime
    trend_weight: float
    momentum_weight: float
    reversal_weight: float
    volatility_weight: float
    max_position_pct: float
    min_signal_threshold: float
    @property
    def weights(self) -> Dict[str, float]:
        return {"trend": self.trend_weight, "momentum": self.momentum_weight,
                "reversal": self.reversal_weight, "volatility": self.volatility_weight}


REGIME_CONFIGS: Dict[MarketRegime, RegimeConfig] = {
    MarketRegime.STRONG_UPTREND: RegimeConfig(MarketRegime.STRONG_UPTREND, 0.40, 0.30, 0.10, 0.20, 0.80, 0.30),
    MarketRegime.WEAK_UPTREND: RegimeConfig(MarketRegime.WEAK_UPTREND, 0.35, 0.30, 0.15, 0.20, 0.60, 0.25),
    MarketRegime.RANGING: RegimeConfig(MarketRegime.RANGING, 0.10, 0.15, 0.50, 0.25, 0.40, 0.35),
    MarketRegime.WEAK_DOWNTREND: RegimeConfig(MarketRegime.WEAK_DOWNTREND, 0.15, 0.15, 0.40, 0.30, 0.30, 0.40),
    MarketRegime.STRONG_DOWNTREND: RegimeConfig(MarketRegime.STRONG_DOWNTREND, 0.05, 0.10, 0.30, 0.55, 0.15, 0.50),
    MarketRegime.HIGH_VOLATILITY: RegimeConfig(MarketRegime.HIGH_VOLATILITY, 0.10, 0.10, 0.20, 0.60, 0.20, 0.55),
}


class RegimeDetector:
    def __init__(self, ma_period=60, high_vol_mult=2.0, adx_strong=35, adx_weak=20):
        self.ma_period, self.high_vol_mult = ma_period, high_vol_mult
        self.adx_strong, self.adx_weak = adx_strong, adx_weak

    def detect(self, df: pd.DataFrame) -> MarketRegime:
        adx = self._calc_adx(df)
        slope = self._calc_ma_slope(df)
        vr = self._calc_vol_ratio(df)
        if vr > self.high_vol_mult: return MarketRegime.HIGH_VOLATILITY
        if adx > self.adx_strong:
            return MarketRegime.STRONG_UPTREND if slope > 0.02 else (MarketRegime.STRONG_DOWNTREND if slope < -0.02 else MarketRegime.RANGING)
        elif adx > self.adx_weak:
            return MarketRegime.WEAK_UPTREND if slope > 0.005 else (MarketRegime.WEAK_DOWNTREND if slope < -0.005 else MarketRegime.RANGING)
        return MarketRegime.RANGING

    def _calc_adx(self, df, period=14):
        if len(df) < period+1: return 0.0
        h,l,c = df['high'],df['low'],df['close']
        tr = pd.concat([h-l,abs(h-c.shift(1)),abs(l-c.shift(1))],axis=1).max(axis=1)
        pdm,mdm = h.diff().clip(lower=0),(-l.diff()).clip(lower=0)
        atr = tr.rolling(period).mean()
        pdi,mdi = 100*pdm.rolling(period).mean()/atr, 100*mdm.rolling(period).mean()/atr
        dx = 100*abs(pdi-mdi)/(pdi+mdi)
        adx = dx.rolling(period).mean()
        return adx.iloc[-1] if not adx.empty else 0.0

    def _calc_ma_slope(self, df):
        if len(df) < self.ma_period+5: return 0.0
        ma = df['close'].rolling(self.ma_period).mean().dropna()
        if len(ma) < 10: return 0.0
        coeffs = np.polyfit(np.arange(len(ma)), ma.values, 1)
        return coeffs[0]/ma.iloc[-1]

    def _calc_vol_ratio(self, df, s=10, lp=60):
        if len(df) < lp+1: return 1.0
        ret = df['close'].pct_change().dropna()
        sv,lv = ret.tail(s).std()*np.sqrt(252), ret.tail(lp).std()*np.sqrt(252)
        return sv/lv if lv > 0 and not np.isnan(lv) else 1.0


class StrategyType(str, Enum):
    TREND = "trend"
    MOMENTUM = "momentum"
    REVERSAL = "reversal"
    VOLATILITY = "volatility"


@dataclass
class SubStrategyScore:
    strategy_type: StrategyType
    strategy_name: str
    score: float
    confidence: float
    signal: str
    metadata: Dict = field(default_factory=dict)
