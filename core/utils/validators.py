"""输入验证共享工具"""
import pandas as pd
import numpy as np
from typing import Any, List, Optional

def validate_not_empty(data: Any, name: str = "input") -> None:
    """验证数据非空"""
    if data is None:
        raise ValueError(f"{name} cannot be None")
    if isinstance(data, (list, pd.DataFrame, np.ndarray)) and len(data) == 0:
        raise ValueError(f"{name} cannot be empty")

def validate_numeric(data: Any, name: str = "input") -> None:
    """验证数据是数值类型"""
    if not isinstance(data, (int, float, np.number)):
        raise TypeError(f"{name} must be numeric, got {type(data).__name__}")

def validate_range(value: float, min_val: float, max_val: float, name: str = "value") -> None:
    """验证数值在指定范围内"""
    if not (min_val <= value <= max_val):
        raise ValueError(f"{name} must be in [{min_val}, {max_val}], got {value}")

def validate_positive(value: float, name: str = "value") -> None:
    """验证正数"""
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")

def handle_nan_inf(value: float, default: float = 0.0) -> float:
    """处理 NaN 和 Inf 值，返回安全默认值"""
    if np.isnan(value) or np.isinf(value):
        return default
    return value
