"""
Strategy Decorators
===================
策略装饰器：缓存、验证、日志等
"""

import functools
from typing import Dict, Any


def cache_signals(max_size: int = 128):
    """
    信号缓存装饰器
    缓存策略的 generate_signals 结果，避免重复计算
    """
    def decorator(func):
        _cache: Dict[str, Any] = {}

        @functools.wraps(func)
        def wrapper(self, code: str, df, *args, **kwargs):
            # Use code + data length + last price as cache key
            cache_key = (code, len(df), round(df['close'].iloc[-1], 4), len(args))
            if cache_key in _cache:
                return _cache[cache_key]
            result = func(self, code, df, *args, **kwargs)
            if len(_cache) >= max_size:
                oldest = next(iter(_cache))
                del _cache[oldest]
            _cache[cache_key] = result
            return result

        def clear_cache():
            _cache.clear()

        wrapper.clear_cache = clear_cache
        return wrapper
    return decorator


def validate_data(require_columns: list = None, min_rows: int = 1):
    """
    数据验证装饰器
    检查传入的 DataFrame 是否满足策略要求
    """
    if require_columns is None:
        require_columns = ['open', 'high', 'low', 'close', 'volume']

    def decorator(func):
        @functools.wraps(func)
        def wrapper(self, code: str, df, *args, **kwargs):
            if df is None or len(df) < min_rows:
                return ['HOLD']
            missing_cols = [col for col in require_columns if col not in df.columns]
            if missing_cols:
                return ['HOLD']
            return func(self, code, df, *args, **kwargs)
        return wrapper
    return decorator


def log_signal(func):
    """
    信号生成日志装饰器
    记录每次信号生成的输入和输出
    """
    @functools.wraps(func)
    def wrapper(self, code: str, df, *args, **kwargs):
        result = func(self, code, df, *args, **kwargs)
        if hasattr(self, '_signal_log'):
            self._signal_log.append({
                'code': code,
                'result': result,
                'strategy': self.name if hasattr(self, 'name') else 'Unknown'
            })
        return result
    return wrapper


def safe_signal(fallback_signal: list = None):
    """
    安全信号装饰器
    发生异常时返回默认信号，避免策略崩溃
    """
    if fallback_signal is None:
        fallback_signal = ['HOLD']

    def decorator(func):
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            try:
                return func(self, *args, **kwargs)
            except Exception:
                return list(fallback_signal)
        return wrapper
    return decorator


def require_indicator(indicators: list = None):
    """
    指标预检查装饰器
    确保 DataFrame 中已计算必要的技术指标
    """
    if indicators is None:
        indicators = []

    def decorator(func):
        @functools.wraps(func)
        def wrapper(self, code: str, df, *args, **kwargs):
            # 检查 DataFrame 是否有足够的历史数据
            min_rows = max(
                {'ma5': 5, 'ma20': 20, 'ma60': 60, 'rsi': 15, 'macd': 35,
                 'kdj': 15, 'atr': 15, 'bollinger': 21}.get(ind, 1)
                for ind in indicators
            ) if indicators else 1
            if len(df) < min_rows:
                return ['HOLD']
            return func(self, code, df, *args, **kwargs)
        return wrapper
    return decorator
