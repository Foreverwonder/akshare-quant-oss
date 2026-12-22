"""
回测引擎模块
统一导出 BacktestEngine 和 OptimizedBacktestEngine
"""

from core.backtest.engine import (
    BacktestEngine,
    DetailedBacktestResult
)

from core.backtest.parallel import (
    OptimizedBacktestEngine,
    IndicatorCache
)

from core.backtest.vectorized_engine import (
    VectorizedBacktestEngine,
    VectorizedSignalEngine,
)

__all__ = [
    'BacktestEngine',
    'DetailedBacktestResult',
    'OptimizedBacktestEngine',
    'IndicatorCache',
    'VectorizedBacktestEngine',
    'VectorizedSignalEngine',
]
