"""
回测引擎 (优化版)
向后兼容层 - 实际实现在 core/backtest/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.akshare_data import fetch_historical_data

# 从新模块导入，保持向后兼容
from core.backtest import (
    BacktestEngine,
    DetailedBacktestResult,
    OptimizedBacktestEngine,
    IndicatorCache
)

# BacktestTrade is defined in strategy_framework
from strategy_framework import BacktestTrade

# 重新导出，保持原有导入路径可用
__all__ = [
    'BacktestEngine',
    'DetailedBacktestResult',
    'OptimizedBacktestEngine',
    'IndicatorCache',
    'BacktestTrade',
    'fetch_historical_data',
]
