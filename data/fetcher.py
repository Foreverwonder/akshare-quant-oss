"""
统一数据获取模块
提供统一的数据源接口
"""

import time
import random
import logging
import pandas as pd
from typing import List, Dict, Optional, Protocol
from datetime import datetime, timedelta
from abc import ABC, abstractmethod

from .cache import get_cache
from .data_quality import validate_and_clean_data, get_detector

logger = logging.getLogger(__name__)


class DataSource(ABC):
    """数据源基类"""
    
    @abstractmethod
    def get_daily_data(self, code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """获取日线数据"""
        pass
    
    @abstractmethod
    def get_realtime_quotes(self, codes: List[str]) -> Dict[str, Dict]:
        """获取实时行情"""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """检查数据源是否可用"""
        pass


class AkShareSource(DataSource):
    """AkShare数据源"""
    
    def __init__(self):
        self._ak = None
        try:
            import akshare as ak
            self._ak = ak
        except ImportError:
            pass
    
    def is_available(self) -> bool:
        return self._ak is not None
    
    def get_daily_data(self, code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        if not self.is_available():
            return None
        try:
            df = self._ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="qfq"
            )
            if df is not None and len(df) > 0:
                df.columns = ['date', 'open', 'close', 'high', 'low', 'volume', 'turnover', 'amplitude', 'pct_change', 'change', 'ma5', 'ma10', 'ma20']
                return df
        except Exception:
            pass
        return None
    
    def get_realtime_quotes(self, codes: List[str]) -> Dict[str, Dict]:
        if not self.is_available():
            return {}
        try:
            df = self._ak.stock_zh_a_spot_em()
            result = {}
            for code in codes:
                row = df[df['代码'] == code]
                if len(row) > 0:
                    row = row.iloc[0]
                    result[code] = {
                        'name': row.get('名称', ''),
                        'price': float(row.get('最新价', 0)),
                        'change_pct': float(row.get('涨跌幅', 0)),
                        'volume': float(row.get('成交量', 0)),
                        'amount': float(row.get('成交额', 0)),
                        'high': float(row.get('最高', 0)),
                        'low': float(row.get('最低', 0)),
                        'open': float(row.get('今开', 0)),
                        'prev_close': float(row.get('昨收', 0)),
                    }
            return result
        except Exception:
            return {}


class DataFetcher:
    """统一数据获取器"""
    
    def __init__(self, sources: Optional[List[DataSource]] = None):
        self._sources = sources or [AkShareSource()]
        self._cache = get_cache()
        self._rate_limit_delay = 0.3
    
    def _rate_limit(self):
        """请求限流"""
        time.sleep(self._rate_limit_delay + random.uniform(0, 0.1))
    
    def get_daily_data(self, code: str, start_date: str, end_date: str, use_cache: bool = True) -> Optional[pd.DataFrame]:
        """获取日线数据（优先缓存，依次尝试各数据源）"""
        cache_key = f"daily_{code}_{start_date}_{end_date}"
        
        # 尝试内存缓存
        if use_cache:
            cached = self._cache.get_from_memory(cache_key)
            if cached is not None:
                return cached
            
            # 尝试磁盘缓存
            cached = self._cache.get_from_disk(cache_key)
            if cached is not None:
                self._cache.set_to_memory(cache_key, cached)
                return cached
        
        # 依次尝试数据源
        last_error = None
        for source in self._sources:
            if not source.is_available():
                continue
            
            self._rate_limit()
            try:
                df = source.get_daily_data(code, start_date, end_date)
                
                if df is not None and len(df) > 0:
                    # 应用数据质量验证和清洗
                    quality_result = validate_and_clean_data(df)
                    if quality_result.issues:
                        for issue in quality_result.issues:
                            logger.warning(f"[DataFetcher] {issue}")
                    
                    cleaned_df = quality_result.cleaned_data
                    if cleaned_df is not None and len(cleaned_df) > 0:
                        if use_cache:
                            self._cache.set_to_memory(cache_key, cleaned_df)
                            self._cache.set_to_disk(cache_key, cleaned_df)
                            self._cache.set_last_known(cache_key, cleaned_df)
                        return cleaned_df
            except Exception as e:
                last_error = e
                logger.warning(f"[DataFetcher] 数据源 {type(source).__name__} 获取失败: {e}")
                continue
        
        # 尝试最后已知数据
        fallback = self._cache.get_last_known(cache_key)
        if fallback is not None:
            logger.info(f"[DataFetcher] 使用最后已知数据作为回退")
            return fallback
        
        if last_error:
            logger.error(f"[DataFetcher] 所有数据源失败: {last_error}")
        
        return None
    
    def get_realtime_quotes(self, codes: List[str]) -> Dict[str, Dict]:
        """获取实时行情"""
        for source in self._sources:
            if not source.is_available():
                continue
            
            self._rate_limit()
            result = source.get_realtime_quotes(codes)
            if result:
                return result
        
        return {}
    
    def clear_cache(self):
        """清空缓存"""
        self._cache.clear()


# 全局数据获取器实例
_fetcher_instance: Optional[DataFetcher] = None


def get_fetcher() -> DataFetcher:
    """获取全局数据获取器实例"""
    global _fetcher_instance
    if _fetcher_instance is None:
        _fetcher_instance = DataFetcher()
    return _fetcher_instance