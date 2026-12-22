"""
数据缓存模块
统一管理内存缓存和磁盘缓存
"""

import os
import json
import time
import tempfile
import pandas as pd
from typing import Dict, Optional, Any
from threading import Lock
from datetime import datetime, timedelta

# Parquet support with JSON fallback
try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    _PARQUET_AVAILABLE = True
except ImportError:
    _PARQUET_AVAILABLE = False


class DataCache:
    """数据缓存管理器"""
    
    def __init__(self, cache_dir: Optional[str] = None, stale_days: int = 2):
        self._cache_dir = cache_dir or os.path.join(tempfile.gettempdir(), "quant_stock_cache")
        self._stale_days = stale_days
        self._memory_cache: Dict[str, Any] = {}
        self._last_known_data: Dict[str, pd.DataFrame] = {}
        self._lock = Lock()
        
        # 确保缓存目录存在
        os.makedirs(self._cache_dir, exist_ok=True)
    
    def _get_disk_cache_path(self, key: str, use_parquet: bool = False) -> str:
        """获取磁盘缓存文件路径"""
        safe_key = key.replace("/", "_").replace("\\", "_")
        ext = ".parquet" if use_parquet and _PARQUET_AVAILABLE else ".json"
        return os.path.join(self._cache_dir, f"{safe_key}{ext}")
    
    def get_from_memory(self, key: str) -> Optional[Any]:
        """从内存缓存获取"""
        with self._lock:
            return self._memory_cache.get(key)
    
    def set_to_memory(self, key: str, value: Any) -> None:
        """设置内存缓存"""
        with self._lock:
            self._memory_cache[key] = value
    
    def get_from_disk(self, key: str) -> Optional[pd.DataFrame]:
        """从磁盘缓存获取"""
        # Try parquet first if available
        if _PARQUET_AVAILABLE:
            parquet_path = self._get_disk_cache_path(key, use_parquet=True)
            if os.path.exists(parquet_path):
                try:
                    table = pq.read_table(parquet_path)
                    df = table.to_pandas()
                    # Check freshness via metadata
                    metadata = table.schema.metadata
                    if metadata and b'timestamp' in metadata:
                        cached_time = datetime.fromisoformat(metadata[b'timestamp'].decode('utf-8'))
                        if datetime.now() - cached_time > timedelta(days=self._stale_days):
                            return None
                    return df
                except Exception:
                    pass

        # Fallback to JSON
        json_path = self._get_disk_cache_path(key, use_parquet=False)
        if not os.path.exists(json_path):
            return None

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 检查数据新鲜度
            cached_time = datetime.fromisoformat(data.get('timestamp', '2000-01-01'))
            if datetime.now() - cached_time > timedelta(days=self._stale_days):
                return None

            return pd.DataFrame(data.get('data', []))
        except Exception:
            return None
    
    def set_to_disk(self, key: str, df: pd.DataFrame) -> None:
        """设置磁盘缓存"""
        timestamp = datetime.now().isoformat()

        # Try parquet first if available
        if _PARQUET_AVAILABLE:
            parquet_path = self._get_disk_cache_path(key, use_parquet=True)
            try:
                # Store timestamp in metadata
                table = pa.Table.from_pandas(df)
                metadata = {b'timestamp': timestamp.encode('utf-8')}
                table = table.replace_schema_metadata(metadata)
                pq.write_table(table, parquet_path)
                return
            except Exception:
                pass

        # Fallback to JSON
        json_path = self._get_disk_cache_path(key, use_parquet=False)
        try:
            data = {
                'timestamp': timestamp,
                'data': df.to_dict('records')
            }
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False)
        except Exception:
            pass
    
    def get_last_known(self, key: str) -> Optional[pd.DataFrame]:
        """获取最后已知良好数据"""
        with self._lock:
            return self._last_known_data.get(key)
    
    def set_last_known(self, key: str, df: pd.DataFrame) -> None:
        """设置最后已知良好数据"""
        with self._lock:
            self._last_known_data[key] = df.copy()
    
    def clear(self) -> None:
        """清空所有缓存"""
        with self._lock:
            self._memory_cache.clear()
            self._last_known_data.clear()

        # 清空磁盘缓存
        if os.path.exists(self._cache_dir):
            for f in os.listdir(self._cache_dir):
                try:
                    os.remove(os.path.join(self._cache_dir, f))
                except Exception:
                    pass

    def cleanup_old_cache(self) -> int:
        """清理过期的磁盘缓存文件，返回删除的文件数量"""
        if not os.path.exists(self._cache_dir):
            return 0

        removed_count = 0
        stale_threshold = datetime.now() - timedelta(days=self._stale_days)

        with self._lock:
            for filename in os.listdir(self._cache_dir):
                filepath = os.path.join(self._cache_dir, filename)
                if not os.path.isfile(filepath):
                    continue
                try:
                    file_mtime = datetime.fromtimestamp(os.path.getmtime(filepath))
                    if file_mtime < stale_threshold:
                        os.remove(filepath)
                        removed_count += 1
                except Exception:
                    pass

        return removed_count

    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息（线程安全）"""
        stats: Dict[str, Any] = {
            "file_count": 0,
            "total_size_bytes": 0,
            "oldest_file_age_days": None,
            "cache_dir": self._cache_dir,
            "stale_days": self._stale_days,
        }

        if not os.path.exists(self._cache_dir):
            return stats

        oldest_mtime: Optional[float] = None

        with self._lock:
            try:
                for filename in os.listdir(self._cache_dir):
                    filepath = os.path.join(self._cache_dir, filename)
                    if not os.path.isfile(filepath):
                        continue
                    try:
                        file_stat = os.stat(filepath)
                        stats["total_size_bytes"] += file_stat.st_size
                        stats["file_count"] += 1
                        if oldest_mtime is None or file_stat.st_mtime < oldest_mtime:
                            oldest_mtime = file_stat.st_mtime
                    except Exception:
                        pass
            except Exception:
                pass

        if oldest_mtime is not None:
            oldest_dt = datetime.fromtimestamp(oldest_mtime)
            stats["oldest_file_age_days"] = (datetime.now() - oldest_dt).days

        return stats


# 全局缓存实例
_cache_instance: Optional[DataCache] = None


def get_cache() -> DataCache:
    """获取全局缓存实例"""
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = DataCache()
    return _cache_instance