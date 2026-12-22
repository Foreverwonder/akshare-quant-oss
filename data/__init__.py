"""
数据模块
提供统一的数据获取和缓存接口
"""

from .cache import DataCache, get_cache
from .fetcher import DataFetcher, DataSource, AkShareSource, get_fetcher
from .financial_data import (
    FinancialData,
    FinancialDataFetcher,
    ValuationMetrics,
    ProfitabilityMetrics,
    GrowthMetrics,
    fetch_financial_data,
    get_financial_fetcher,
)
from .akshare_data import (
    fetch_historical_data,
    fetch_historical_data_safe,
    fetch_realtime_quotes,
    DataFetchResult,
    detect_price_limits,
    detect_data_gaps,
    validate_ohlcv_data,
    get_circuit_breaker_status,
    clear_all_ttl_cache,
    get_ttl_cache_size,
)

__all__ = [
    'DataCache', 'get_cache',
    'DataFetcher', 'DataSource', 'AkShareSource', 'get_fetcher',
    'FinancialData', 'FinancialDataFetcher',
    'ValuationMetrics', 'ProfitabilityMetrics', 'GrowthMetrics',
    'fetch_financial_data', 'get_financial_fetcher',
    'fetch_historical_data', 'fetch_historical_data_safe',
    'fetch_realtime_quotes',
    'DataFetchResult',
    # Data quality functions
    'detect_price_limits',
    'detect_data_gaps',
    'validate_ohlcv_data',
    # Cache diagnostics
    'get_circuit_breaker_status',
    'clear_all_ttl_cache',
    'get_ttl_cache_size',
]