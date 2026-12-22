"""
Volume Indicators
=================
OBV (On-Balance Volume), VWMA (Volume Weighted Moving Average)
"""

import pandas as pd


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """
    On-Balance Volume — 能量潮指标

    OBV(t) = OBV(t-1) + volume(t)    if close(t) > close(t-1)
    OBV(t) = OBV(t-1) - volume(t)    if close(t) < close(t-1)
    OBV(t) = OBV(t-1)                 if close(t) == close(t-1)

    Args:
        close:   收盘价序列
        volume:  成交量序列

    Returns:
        OBV 序列
    """
    direction = close.diff()
    direction = direction.where(direction > 0, 0).where(direction < 0, 0) / direction.where(direction != 0, 1)
    # Simpler approach
    delta = close.diff()
    signed_volume = volume.copy().astype(float)
    signed_volume[delta < 0] = -volume[delta < 0]
    signed_volume[delta == 0] = 0

    return signed_volume.cumsum()


def vwma(close: pd.Series, volume: pd.Series, period: int = 20) -> pd.Series:
    """
    Volume Weighted Moving Average — 成交量加权移动平均

    VWMA = sum(close * volume, period) / sum(volume, period)

    Args:
        close:   收盘价序列
        volume:  成交量序列
        period:  计算窗口

    Returns:
        VWMA 序列
    """
    typical = close * volume
    return typical.rolling(window=period).sum() / volume.rolling(window=period).sum()
