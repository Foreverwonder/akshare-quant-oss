"""
Momentum Indicators
===================
RSI, KDJ, Stochastic
"""

import pandas as pd
from typing import Tuple, Optional


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index — 相对强弱指标

    使用经典 Welles Wilder smoothing (RMA / EWMA with alpha=1/period)

    Args:
        close:  收盘价序列
        period: RSI 周期

    Returns:
        RSI 序列（0-100）
    """
    delta = close.diff()
    gains = delta.where(delta > 0, 0.0)
    losses = (-delta).where(delta < 0, 0.0)

    avg_gain = gains.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi_line = 100 - (100 / (1 + rs))

    return rsi_line


def kdj(
    df: pd.DataFrame,
    k_period: int = 9,
    d_period: int = 3,
    j_period: int = 3
) -> pd.DataFrame:
    """
    KDJ 随机指标

    KDJ = Stochastic Oscillator with J line
    - RSV = (C - L_n) / (H_n - L_n) * 100
    - K = EWM(RSV, alpha=1/d_period) — 默认 3
    - D = EWM(K, alpha=1/d_period)     — 默认 3
    - J = 3*K - 2*D

    与 core/strategy/kdj.py 中的 _calculate_kdj 算法完全等价。

    Args:
        df:       包含 'high', 'low', 'close' 的 DataFrame
        k_period:  RSV 计算周期（n 日高低点）
        d_period:  K/D 平滑周期
        j_period:  J 平滑因子系数

    Returns:
        DataFrame with columns: ['k', 'd', 'j']
    """
    low = df["low"].rolling(window=k_period).min()
    high = df["high"].rolling(window=k_period).max()

    rsv = (df["close"] - low) / (high - low) * 100
    rsv = rsv.fillna(50)  # handle high == low (division by zero)

    k = rsv.ewm(alpha=1 / d_period, adjust=False).mean()
    d = k.ewm(alpha=1 / d_period, adjust=False).mean()
    j = 3 * k - 2 * d

    return pd.DataFrame({"k": k, "d": d, "j": j})


def stoch(
    df: pd.DataFrame,
    k_period: int = 14,
    d_period: int = 3,
    smooth_k: int = 3
) -> pd.DataFrame:
    """
    Stochastic Oscillator (%K, %D)

    %K = EMA((C - L_n)/(H_n - L_n) * 100, span=smooth_k)
    %D = EMA(%K, span=d_period)

    Args:
        df:       包含 'high', 'low', 'close' 的 DataFrame
        k_period:  高低点查找窗口
        d_period:  %D 平滑周期
        smooth_k:  %K 平滑周期

    Returns:
        DataFrame with columns: ['stoch_k', 'stoch_d']
    """
    low = df["low"].rolling(window=k_period).min()
    high = df["high"].rolling(window=k_period).max()

    raw_k = (df["close"] - low) / (high - low) * 100

    k = raw_k.ewm(span=smooth_k, adjust=False).mean()
    d = k.ewm(span=d_period, adjust=False).mean()

    return pd.DataFrame({"stoch_k": k, "stoch_d": d})
