"""
Trend Following Strategy
=======================
趋势跟踪策略 - 均线多头排列 + ADX/RSI/Volume 增强过滤
"""

from typing import List, Dict, Tuple, Optional
import pandas as pd
import numpy as np

from .base import BaseStrategy, StockData


class TrendFollowingStrategy(BaseStrategy):
    """趋势跟踪策略 - 均线金叉/死叉 + ADX/RSI/Volume 增强过滤"""

    def __init__(
        self,
        short_ma: int = 5,
        long_ma: int = 20,
        adx_threshold: float = 25.0,
        enable_adx_filter: bool = True,
        enable_volume_filter: bool = True,
        enable_rsi_filter: bool = True,
        rsi_period: int = 14,
        adx_period: int = 14,
    ):
        name = f"趋势跟踪(MA{short_ma}/{long_ma})"
        has_filters = enable_adx_filter or enable_volume_filter or enable_rsi_filter
        if has_filters:
            name = f"增强{name}"
        super().__init__(name)
        self.short_ma = short_ma
        self.long_ma = long_ma
        self.adx_threshold = adx_threshold
        self.enable_adx_filter = enable_adx_filter
        self.enable_volume_filter = enable_volume_filter
        self.enable_rsi_filter = enable_rsi_filter
        self.rsi_period = rsi_period
        self.adx_period = adx_period

    # ── Indicator Calculations (class methods for test accessibility) ──

    @classmethod
    def _calculate_rsi(cls, prices: pd.Series, period: int = 14) -> float:
        """计算RSI指标，返回当前值"""
        if len(prices) < period + 1:
            return 50.0
        deltas = prices.diff()
        gains = deltas.where(deltas > 0, 0.0)
        losses = -deltas.where(deltas < 0, 0.0)
        avg_gain = gains.rolling(window=period).mean()
        avg_loss = losses.rolling(window=period).mean()
        # Use exponential smoothing for more stable results
        for i in range(period, len(avg_gain)):
            if i == period:
                continue
            avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * (period - 1) + gains.iloc[i]) / period
            avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * (period - 1) + losses.iloc[i]) / period
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1] if not rsi.empty and not np.isnan(rsi.iloc[-1]) else 50.0

    @classmethod
    def _calculate_adx(cls, df: pd.DataFrame, period: int = 14) -> float:
        """
        计算ADX指标 (Average Directional Index)
        返回当前ADX值 (0-100)
        """
        n = len(df)
        if n < period + 1:
            return 0.0

        # Work with pure numpy arrays to avoid pandas indexing issues
        high = df['high'].values.astype(float)
        low = df['low'].values.astype(float)
        close = df['close'].values.astype(float)

        # +DM and -DM
        up_move = np.diff(high)
        down_move = -np.diff(low)  # -(low[i] - low[i-1]) = low[i-1] - low[i]

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        # True Range
        tr1 = high[1:] - low[1:]
        tr2 = np.abs(high[1:] - close[:-1])
        tr3 = np.abs(low[1:] - close[:-1])
        true_range = np.maximum(np.maximum(tr1, tr2), tr3)

        m = len(true_range)  # n - 1

        # Wilder's smoothing: SMA first, then EMA-style
        smoothed_tr = np.zeros(m)
        smoothed_plus = np.zeros(m)
        smoothed_minus = np.zeros(m)

        # First value: simple average of first `period` values
        smoothed_tr[period - 1] = true_range[:period].mean()
        smoothed_plus[period - 1] = plus_dm[:period].mean()
        smoothed_minus[period - 1] = minus_dm[:period].mean()

        # Subsequent: Wilder EMA with alpha = 1/period
        for i in range(period, m):
            smoothed_tr[i] = (smoothed_tr[i - 1] * (period - 1) + true_range[i]) / period
            smoothed_plus[i] = (smoothed_plus[i - 1] * (period - 1) + plus_dm[i]) / period
            smoothed_minus[i] = (smoothed_minus[i - 1] * (period - 1) + minus_dm[i]) / period

        # +DI and -DI
        with np.errstate(divide='ignore', invalid='ignore'):
            plus_di = np.where(smoothed_tr > 0, 100 * smoothed_plus / smoothed_tr, 0.0)
            minus_di = np.where(smoothed_tr > 0, 100 * smoothed_minus / smoothed_tr, 0.0)

        # DX
        di_sum = np.abs(plus_di) + np.abs(minus_di)
        di_diff = np.abs(plus_di - minus_di)
        with np.errstate(divide='ignore', invalid='ignore'):
            dx = np.where(di_sum > 0, 100 * di_diff / di_sum, 0.0)
        # NaN → 0
        dx = np.nan_to_num(dx, nan=0.0, posinf=0.0, neginf=0.0)

        # ADX: Wilder-smooth DX
        adx_m = m - period + 1  # number of ADX values
        if adx_m <= 0:
            return 0.0

        adx = np.zeros(adx_m)
        adx[0] = dx[:period].mean()
        for i in range(1, adx_m):
            adx[i] = (adx[i - 1] * (period - 1) + dx[period - 1 + i]) / period

        result = adx[-1] if adx_m > 0 else 0.0
        return float(result)

    # ── Core Strategy Logic ──

    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """选择均线多头排列的股票"""
        selected = []
        for code, stock in market_data.items():
            if len(stock.data) < self.long_ma:
                continue
            ma5 = stock.data['close'].rolling(self.short_ma).mean()
            ma20 = stock.data['close'].rolling(self.long_ma).mean()
            if ma5.iloc[-1] > ma20.iloc[-1] and ma5.iloc[-2] <= ma20.iloc[-2]:
                if self.enable_adx_filter or self.enable_volume_filter or self.enable_rsi_filter:
                    if self._validate_filters(stock.data):
                        selected.append(code)
                else:
                    selected.append(code)
        return selected[:10]

    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """
        均线金叉/死叉信号 + 增强过滤
        - 金叉：昨天MA5<=MA20，今天MA5>MA20 → BUY (通过过滤器)
        - 死叉：昨天MA5>=MA20，今天MA5<MA20 → SELL
        - 其他：HOLD
        """
        if len(df) < self.long_ma + 1:
            return ['HOLD']
        close = df['close']
        ma5 = close.rolling(self.short_ma).mean()
        ma20 = close.rolling(self.long_ma).mean()

        if len(ma5) < 2 or len(ma20) < 2:
            return ['HOLD']

        ma5_prev = ma5.iloc[-2]
        ma20_prev = ma20.iloc[-2]
        ma5_curr = ma5.iloc[-1]
        ma20_curr = ma20.iloc[-1]

        if ma5_prev <= ma20_prev and ma5_curr > ma20_curr:
            # BUY signal - check filters
            if not self._validate_filters(df):
                return ['HOLD']
            return ['BUY']
        elif ma5_prev >= ma20_prev and ma5_curr < ma20_curr:
            return ['SELL']
        return ['HOLD']

    def _validate_filters(self, df: pd.DataFrame) -> bool:
        """
        Apply optional ADX + Volume + RSI filters to a BUY signal.
        Returns True if signal should be accepted, False if should be suppressed.
        """
        # Filter 1: ADX - trend strength
        if self.enable_adx_filter:
            try:
                adx = self._calculate_adx(df, period=self.adx_period)
                if adx < self.adx_threshold:
                    return False
            except Exception:
                return False  # If can't calculate, be conservative

        # Filter 2: Volume - confirm signal with volume
        if self.enable_volume_filter and 'volume' in df.columns:
            try:
                current_vol = df['volume'].iloc[-1]
                avg_vol = df['volume'].rolling(self.long_ma).mean().iloc[-1]
                if current_vol < avg_vol * 0.5:
                    return False  # Volume too low
            except Exception:
                return False

        # Filter 3: RSI - not overbought
        if self.enable_rsi_filter:
            try:
                rsi = self._calculate_rsi(df['close'], period=self.rsi_period)
                if rsi > 80:
                    return False  # Overbought
            except Exception:
                return False

        return True
