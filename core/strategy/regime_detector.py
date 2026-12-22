"""
Market Regime Detector
======================
Detects market regime (trending/up, trending/down, ranging, high-vol, low-vol)
and provides adaptive strategy recommendations.

This addresses the strategy competitiveness gap: instead of running one static
strategy, the system adapts to current market conditions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class MarketRegime(str, Enum):
    BULL_TREND = "bull_trend"          # 上涨趋势
    BEAR_TREND = "bear_trend"          # 下跌趋势
    BULL_RANGE = "bull_range"          # 高位震荡
    BEAR_RANGE = "bear_range"          # 低位震荡
    HIGH_VOL = "high_vol"              # 高波动
    TRANSITION = "transition"          # 转换期(方向不明)


@dataclass
class RegimeState:
    """Current regime state with confidence scores."""
    regime: MarketRegime
    confidence: float                  # 0-1 confidence in classification
    trend_strength: float              # 0-100, ADX-like measure
    trend_direction: float             # -1 to +1
    volatility_level: float            # 0-1 normalized
    recommended_strategies: List[str]  # strategy names best suited for this regime


class MarketRegimeDetector:
    """
    Multi-factor regime detection using:
    - Trend: MA slope + ADX
    - Volatility: ATR ratio + Bollinger Band width
    - Momentum: RSI + rate of change
    - Market breadth proxy: advance/decline approximation via volume
    """

    def __init__(
        self,
        lookback: int = 60,
        adx_period: int = 14,
        atr_period: int = 14,
        vol_lookback: int = 120,
    ):
        self.lookback = lookback
        self.adx_period = adx_period
        self.atr_period = atr_period
        self.vol_lookback = vol_lookback
        self._vol_history: List[float] = []

    def detect(self, df: pd.DataFrame) -> RegimeState:
        """
        Detect current market regime from OHLCV data.

        Args:
            df: DataFrame with columns ['open', 'high', 'low', 'close', 'volume']

        Returns:
            RegimeState with classification and recommendations
        """
        if len(df) < self.vol_lookback:
            return RegimeState(
                regime=MarketRegime.TRANSITION,
                confidence=0.0,
                trend_strength=0.0,
                trend_direction=0.0,
                volatility_level=0.0,
                recommended_strategies=["HOLD"],
            )

        close = df['close'].values.astype(float)
        high = df['high'].values.astype(float)
        low = df['low'].values.astype(float)
        volume = df.get('volume', pd.Series([1] * len(close))).values.astype(float)

        # ── 1. Trend Analysis ──
        trend_strength, trend_direction = self._analyze_trend(close)

        # ── 2. Volatility Analysis ──
        vol_level = self._analyze_volatility(high, low, close)

        # ── 3. Momentum Analysis ──
        momentum = self._analyze_momentum(close)

        # ── 4. Volume Analysis ──
        vol_trend = self._analyze_volume_trend(volume, close)

        # ── 5. Classify ──
        regime, confidence = self._classify(
            trend_strength, trend_direction, vol_level, momentum, vol_trend
        )

        # ── 6. Recommendations ──
        recommendations = self._recommend_strategies(regime, trend_direction, vol_level)

        return RegimeState(
            regime=regime,
            confidence=confidence,
            trend_strength=trend_strength,
            trend_direction=trend_direction,
            volatility_level=vol_level,
            recommended_strategies=recommendations,
        )

    def detect_multi(self, dfs: Dict[str, pd.DataFrame]) -> Dict[str, RegimeState]:
        """Detect regimes across multiple stocks, return per-stock + aggregate."""
        results = {}
        for code, df in dfs.items():
            results[code] = self.detect(df)
        return results

    # ── Analysis Methods ──

    def _analyze_trend(self, close: np.ndarray) -> Tuple[float, float]:
        """
        Returns (trend_strength 0-100, trend_direction -1 to +1).

        Combines:
        - MA slope (20-period linear regression)
        - ADX (Average Directional Index)
        """
        n = len(close)
        if n < self.lookback:
            return 0.0, 0.0

        recent = close[-self.lookback:]

        # MA slope via linear regression
        x = np.arange(len(recent), dtype=float)
        ma20 = pd.Series(recent).rolling(20).mean().dropna().values
        if len(ma20) < 10:
            slope_strength = 0.0
            slope_dir = 0.0
        else:
            coeffs = np.polyfit(np.arange(len(ma20), dtype=float), ma20, 1)
            slope = coeffs[0]
            avg_price = np.mean(ma20)
            slope_strength = min(abs(slope) / avg_price * 1000, 10.0) * 10  # normalize to 0-100
            slope_dir = np.sign(slope)

        # ADX
        adx = self._calculate_adx(high=close, low=close, close=close, period=self.adx_period)
        # ADX direction uses price change over lookback
        price_change = (recent[-1] - recent[0]) / recent[0] if recent[0] != 0 else 0
        direction = np.sign(price_change)

        # Combined: ADX gives strength, price change gives direction
        combined_strength = min(adx * 0.6 + slope_strength * 0.4, 100.0)
        combined_direction = direction if combined_strength > 15 else 0.0

        # If trend is weak, also factor in slope direction
        if combined_strength < 20:
            combined_direction = slope_dir * 0.3

        return float(combined_strength), float(combined_direction)

    def _analyze_volatility(self, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> float:
        """
        Returns volatility level 0-1 (normalized).

        Uses:
        - ATR (Average True Range) ratio
        - Bollinger Band width percentile
        """
        n = len(close)
        if n < self.vol_lookback:
            return 0.5

        # ATR
        atr = self._calculate_atr(high, low, close, self.atr_period)
        atr_pct = atr / close[-1] if close[-1] != 0 else 0

        # Historical ATR percentile
        atr_history = []
        for i in range(self.atr_period, n):
            window_high = high[max(0, i - self.atr_period):i]
            window_low = low[max(0, i - self.atr_period):i]
            window_close = close[max(0, i - self.atr_period):i]
            if len(window_high) == self.atr_period:
                a = self._calculate_atr(window_high, window_low, window_close, self.atr_period)
                atr_history.append(a / close[i] if close[i] != 0 else 0)

        if len(atr_history) < 10:
            return 0.5

        # Percentile rank of current ATR in history
        pctile = np.searchsorted(np.sort(atr_history), atr_pct) / len(atr_history)
        return float(np.clip(pctile, 0.0, 1.0))

    def _analyze_momentum(self, close: np.ndarray) -> float:
        """
        Returns momentum score -1 to +1.

        Combines:
        - RSI deviation from 50
        - Rate of change (ROC) over lookback
        """
        n = len(close)
        if n < 20:
            return 0.0

        # RSI
        rsi = self._calculate_rsi(close, period=14)
        rsi_momentum = (rsi - 50) / 50  # -1 to +1

        # ROC
        roc = (close[-1] - close[-min(20, n)]) / close[-min(20, n)] if close[-min(20, n)] != 0 else 0
        roc_momentum = np.clip(roc * 5, -1, 1)

        return float(rsi_momentum * 0.6 + roc_momentum * 0.4)

    def _analyze_volume_trend(self, volume: np.ndarray, close: np.ndarray) -> float:
        """
        Returns volume trend strength -1 to +1.
        Positive = volume confirming price moves, negative = volume diverging.
        """
        if len(volume) < 40:
            return 0.0

        vol_ma5 = pd.Series(volume).rolling(5).mean().values
        vol_ma20 = pd.Series(volume).rolling(20).mean().values

        # Price trend direction
        price_trend = np.sign(close[-1] - close[-min(20, len(close))])

        # Volume trend: is volume increasing?
        if len(vol_ma5) >= 2 and len(vol_ma20) >= 1:
            vol_above_avg = vol_ma5[-1] > vol_ma20[-1] if not np.isnan(vol_ma20[-1]) else False
            if vol_above_avg:
                return float(price_trend)  # Volume confirms
            else:
                return float(-price_trend * 0.5)  # Volume diverging

        return 0.0

    # ── Classification ──

    def _classify(
        self,
        trend_strength: float,
        trend_direction: float,
        vol_level: float,
        momentum: float,
        vol_trend: float,
    ) -> Tuple[MarketRegime, float]:
        """Classify market regime from computed factors."""

        # High volatility regime (overrides others when extreme)
        if vol_level > 0.85:
            confidence = min((vol_level - 0.85) * 5, 1.0)
            return MarketRegime.HIGH_VOL, confidence

        # Strong trends
        if trend_strength > 30:
            if trend_direction > 0.3:
                regime = MarketRegime.BULL_TREND
                confidence = min(trend_strength / 100, 0.9)
            else:
                regime = MarketRegime.BEAR_TREND
                confidence = min(trend_strength / 100, 0.9)

            # Upgrade confidence if momentum confirms
            if np.sign(momentum) == trend_direction and momentum != 0:
                confidence = min(confidence + 0.1, 0.95)

            # Downgrade if volume diverges
            if np.sign(vol_trend) != trend_direction:
                confidence = max(confidence - 0.15, 0.2)

            return regime, confidence

        # Ranging markets
        if trend_direction > 0:
            regime = MarketRegime.BULL_RANGE if vol_level < 0.5 else MarketRegime.HIGH_VOL
        elif trend_direction < 0:
            regime = MarketRegime.BEAR_RANGE if vol_level < 0.5 else MarketRegime.HIGH_VOL
        else:
            regime = MarketRegime.TRANSITION

        confidence = max(0.2, 1.0 - trend_strength / 100)

        return regime, confidence

    # ── Strategy Recommendations ──

    def _recommend_strategies(
        self,
        regime: MarketRegime,
        direction: float,
        vol_level: float,
    ) -> List[str]:
        """Return list of strategy names best suited for the regime."""
        map_ = {
            MarketRegime.BULL_TREND: [
                "TrendFollowingStrategy",
                "MomentumStrategy",
                "MACDStrategy",
            ],
            MarketRegime.BEAR_TREND: [
                "CombinedIndicatorStrategy",  # conservative
            ],
            MarketRegime.BULL_RANGE: [
                "BollingerBandsStrategy",
                "KDJStrategy",
                "MACDStrategy",
            ],
            MarketRegime.BEAR_RANGE: [
                "CombinedIndicatorStrategy",
            ],
            MarketRegime.HIGH_VOL: [
                "CombinedIndicatorStrategy",
            ],
            MarketRegime.TRANSITION: [
                "CombinedIndicatorStrategy",
            ],
        }
        return map_.get(regime, ["CombinedIndicatorStrategy"])

    # ── Indicator Calculations (standalone for reusability) ──

    @staticmethod
    def _calculate_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
        """Calculate ADX value."""
        n = len(close)
        if n < period + 1:
            return 0.0

        plus_dm = np.zeros(n - 1)
        minus_dm = np.zeros(n - 1)

        for i in range(1, n):
            up_move = high[i] - high[i - 1]
            down_move = low[i - 1] - low[i]
            if up_move > down_move and up_move > 0:
                plus_dm[i - 1] = up_move
            if down_move > up_move and down_move > 0:
                minus_dm[i - 1] = down_move

        tr = np.maximum(
            high[1:] - low[1:],
            np.maximum(
                np.abs(high[1:] - close[:-1]),
                np.abs(low[1:] - close[:-1]),
            ),
        )

        m = len(tr)
        smoothed_tr = np.zeros(m)
        smoothed_plus = np.zeros(m)
        smoothed_minus = np.zeros(m)

        smoothed_tr[period - 1] = tr[:period].mean()
        smoothed_plus[period - 1] = plus_dm[:period].mean()
        smoothed_minus[period - 1] = minus_dm[:period].mean()

        for i in range(period, m):
            smoothed_tr[i] = (smoothed_tr[i - 1] * (period - 1) + tr[i]) / period
            smoothed_plus[i] = (smoothed_plus[i - 1] * (period - 1) + plus_dm[i]) / period
            smoothed_minus[i] = (smoothed_minus[i - 1] * (period - 1) + minus_dm[i]) / period

        with np.errstate(divide='ignore', invalid='ignore'):
            plus_di = np.where(smoothed_tr > 0, 100 * smoothed_plus / smoothed_tr, 0.0)
            minus_di = np.where(smoothed_tr > 0, 100 * smoothed_minus / smoothed_tr, 0.0)

            di_sum = np.abs(plus_di) + np.abs(minus_di)
            di_diff = np.abs(plus_di - minus_di)
            dx = np.where(di_sum > 0, 100 * di_diff / di_sum, 0.0)
            dx = np.nan_to_num(dx, nan=0.0)

        adx_m = m - period + 1
        if adx_m <= 0:
            return 0.0

        adx = np.zeros(adx_m)
        adx[0] = dx[:period].mean()
        for i in range(1, adx_m):
            adx[i] = (adx[i - 1] * (period - 1) + dx[period - 1 + i]) / period

        return float(adx[-1]) if adx_m > 0 else 0.0

    @staticmethod
    def _calculate_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
        """Calculate current ATR value."""
        n = len(close)
        if n < period:
            return 0.0

        tr = np.maximum(
            high[1:] - low[1:],
            np.maximum(
                np.abs(high[1:] - close[:-1]),
                np.abs(low[1:] - close[:-1]),
            ),
        )

        if len(tr) >= period:
            return float(np.mean(tr[-period:]))
        return float(np.mean(tr)) if len(tr) > 0 else 0.0

    @staticmethod
    def _calculate_rsi(close: np.ndarray, period: int = 14) -> float:
        """Calculate RSI value."""
        if len(close) < period + 1:
            return 50.0

        deltas = np.diff(close)
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)

        avg_gain = np.mean(gains[:period])
        avg_loss = np.mean(losses[:period])

        for i in range(period, len(gains)):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period

        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))
