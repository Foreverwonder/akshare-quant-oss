"""
Trend Indicators
================
SMA, EMA, MACD, ADX
"""

import pandas as pd
from typing import Tuple


def sma(close: pd.Series, period: int = 20) -> pd.Series:
    """
    Simple Moving Average

    Args:
        close: 收盘价序列
        period: 均线周期

    Returns:
        SMA 序列
    """
    return close.rolling(window=period).mean()


def ema(close: pd.Series, span: int = 12) -> pd.Series:
    """
    Exponential Moving Average

    Args:
        close: 价格序列
        span: EMA 周期（对应 alpha = 2/(span+1)）

    Returns:
        EMA 序列
    """
    return close.ewm(span=span, adjust=False).mean()


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9
) -> pd.DataFrame:
    """
    Moving Average Convergence Divergence

    Args:
        close:   收盘价序列
        fast:    快线EMA周期
        slow:    慢线EMA周期
        signal:  信号线EMA周期

    Returns:
        DataFrame with columns: ['macd_line', 'signal_line', 'histogram']
    """
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({
        "macd_line": macd_line,
        "signal_line": signal_line,
        "histogram": histogram,
    })


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Average Directional Index — 趋势强度指标

    按照经典定义计算：
    1. 真实波幅 TR = max(HL, H-Pc, L-Pc)
    2. +DM = H - prevH（仅当 > prevL - L 时）
    3. -DM = prevL - L（仅当 > H - prevH 时）
    4. 对 +DM / -DM 做 Wilder平滑（RMA）
    5. +DI = smoothed(+DM) / smoothed(TR) * 100
    6. -DI = smoothed(-DM) / smoothed(TR) * 100
    7. DX = |+DI - -DI| / (|+DI| + |-DI|) * 100
    8. ADX = RMA(DX)

    Args:
        df:   包含 'high', 'low', 'close' 的 DataFrame
        period: 平滑周期

    Returns:
        ADX 序列
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # True Range
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Directional Movement
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    # Wilder smoothing via RMA (= EWMA with alpha=1/period)
    atr_smooth = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_dm_smooth = plus_dm.ewm(alpha=1 / period, adjust=False).mean()
    minus_dm_smooth = minus_dm.ewm(alpha=1 / period, adjust=False).mean()

    plus_di = 100 * plus_dm_smooth / atr_smooth
    minus_di = 100 * minus_dm_smooth / atr_smooth

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx_line = dx.ewm(alpha=1 / period, adjust=False).mean()

    return adx_line
