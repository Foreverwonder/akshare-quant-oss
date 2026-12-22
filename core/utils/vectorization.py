"""向量化操作工具"""
import pandas as pd
import numpy as np

def safe_itertuples(df: pd.DataFrame):
    """安全的 itertuples 替代 iterrows"""
    return df.itertuples(index=False)

def vectorized_mean(arr: np.ndarray) -> float:
    """向量化计算均值"""
    return float(np.mean(arr))

def vectorized_std(arr: np.ndarray, ddof: int = 0) -> float:
    """向量化计算标准差"""
    return float(np.std(arr, ddof=ddof))

def vectorized_max_drawdown(assets: np.ndarray) -> float:
    """向量化计算最大回撤

    Args:
        assets: 资产序列数组

    Returns:
        最大回撤值（0-1之间）
    """
    if assets.size == 0:
        return 0.0
    running_max = np.maximum.accumulate(assets)
    drawdowns = (running_max - assets) / running_max
    return float(np.max(drawdowns))
