"""
Volatility Indicators
=====================
Bollinger Bands, ATR
"""

import pandas as pd
from typing import Tuple


def bollinger_bands(
    close: pd.Series,
    period: int = 20,
    std_dev: float = 2.0
) -> pd.DataFrame:
    """
    布林带 (Bollinger Bands)
    
    - 中轨 = SMA(close, period)
    - 上轨 = 中轨 + std_dev * rolling_std
    - 下轨 = 中轨 - std_dev * rolling_std

    Args:
        close:    收盘价序列
        period:   均线周期
        std_dev:  标准差倍数

    Returns:
        DataFrame with columns: ['upper', 'middle', 'lower']
    """
    middle = close.rolling(window=period).mean()
    std = close.rolling(window=period).std()
    upper = middle + (std * std_dev)
    lower = middle - (std * std_dev)

    return pd.DataFrame({
        "upper": upper,
        "middle": middle,
        "lower": lower,
    })


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Average True Range — 平均真实波幅

    TR = max(H-L, |H-prevC|, |L-prevC|)
    ATR = Wilder smoothing of TR (RMA)

    Args:
        df:     包含 'high', 'low', 'close' 的 DataFrame
        period: ATR 计算周期

    Returns:
        ATR 序列
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    return tr.ewm(alpha=1 / period, adjust=False).mean()
