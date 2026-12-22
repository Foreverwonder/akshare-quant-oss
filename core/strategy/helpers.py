"""
Strategy Helpers
================
辅助函数：信号转换、参数验证、数据校验等
"""

from typing import List, Dict, Any, Optional
import pandas as pd


def normalize_signal(signal: Any) -> str:
    """
    标准化信号：将各种格式的信号转为 'BUY'/'SELL'/'HOLD'
    """
    if isinstance(signal, str):
        return signal.upper()
    if isinstance(signal, list):
        if not signal:
            return 'HOLD'
        return normalize_signal(signal[0])
    if isinstance(signal, dict):
        return signal.get('action', 'HOLD').upper()
    return 'HOLD'


def signal_to_int(signal: str) -> int:
    """
    信号转整数: BUY=1, SELL=-1, HOLD=0
    """
    mapping = {'BUY': 1, 'SELL': -1, 'HOLD': 0}
    return mapping.get(signal.upper(), 0)


def int_to_signal(value: int) -> str:
    """
    整数转信号: 1=BUY, -1=SELL, 0=HOLD
    """
    mapping = {1: 'BUY', -1: 'SELL', 0: 'HOLD'}
    return mapping.get(value, 'HOLD')


def validate_market_data(market_data: Any) -> bool:
    """
    验证市场数据是否有效
    """
    if not market_data:
        return False
    if not isinstance(market_data, dict):
        return False
    return len(market_data) > 0


def validate_price_data(df: pd.DataFrame, min_rows: int = 5) -> bool:
    """
    验证价格数据是否满足最低要求
    """
    if df is None:
        return False
    if not isinstance(df, pd.DataFrame):
        return False
    if len(df) < min_rows:
        return False
    required = {'open', 'high', 'low', 'close'}
    return required.issubset(set(str(c) for c in df.columns))


def safe_rolling_mean(series: pd.Series, window: int) -> float:
    """
    安全计算滚动均值，数据不足时返回最后一个值
    """
    if series is None or len(series) < 1:
        return 0.0
    result = series.rolling(window=window, min_periods=1).mean()
    if result.empty:
        return series.iloc[-1]
    return result.iloc[-1]


def safe_pct_change(series: pd.Series) -> float:
    """
    安全计算百分比变化
    """
    if series is None or len(series) < 2:
        return 0.0
    change = series.pct_change()
    if change is None or len(change) < 1 or pd.isna(change.iloc[-1]):
        return 0.0
    return change.iloc[-1]


def truncate_signals_for_display(signals: Dict[str, List[str]], max_count: int = 20) -> Dict[str, List[str]]:
    """
    截断信号字典以便显示
    """
    if len(signals) <= max_count:
        return signals
    items = list(signals.items())[:max_count]
    return dict(items)


def count_signal_types(signals: List[List[str]]) -> Dict[str, int]:
    """
    统计各类信号的数量
    输入: [['BUY'], ['HOLD'], ['SELL'], ...]
    输出: {'BUY': n, 'SELL': m, 'HOLD': k}
    """
    counts = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
    for sig_list in signals:
        for sig in sig_list:
            key = sig.upper()
            if key in counts:
                counts[key] += 1
    return counts


def merge_signals(signals_list: List[List[str]]) -> str:
    """
    合并多个信号源的信号（多数投票）
    """
    if not signals_list:
        return 'HOLD'
    counts = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
    for sig_list in signals_list:
        for sig in sig_list:
            key = sig.upper()
            if key in counts:
                counts[key] += 1
    return max(counts, key=counts.get)


def validate_strategy_params(params: Dict[str, Any]) -> tuple:
    """
    验证策略参数并返回 (是否有效, 错误信息列表)
    """
    errors = []
    if not isinstance(params, dict):
        return False, ["params must be a dict"]
    
    for key, value in params.items():
        if isinstance(value, (int, float)):
            if value < 0:
                errors.append(f"Parameter '{key}' must be >= 0, got {value}")
            if isinstance(value, (int, float)) and value == 0 and key in ('short_ma', 'long_ma', 'period'):
                errors.append(f"Parameter '{key}' cannot be 0")
    
    return len(errors) == 0, errors
