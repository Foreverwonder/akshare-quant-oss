"""
股票数据接口
增强稳定性：Session复用、重试机制、指数退避、多个数据源
增强：磁盘缓存、源限流、数据新鲜度检查、AkShare官方API
"""

import os
import warnings
import time
import random
import json
import tempfile
import pandas as pd
import requests
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Literal
from functools import lru_cache
from threading import Lock
from io import StringIO
from dataclasses import dataclass, field
from enum import Enum

warnings.filterwarnings('ignore')


class CircuitState(Enum):
    """熔断器状态"""
    CLOSED = "closed"      # 正常状态，请求通过
    OPEN = "open"          # 熔断状态，请求被拒绝
    HALF_OPEN = "half_open"  # 半开状态，允许部分请求通过


class CircuitBreaker:
    """
    熔断器模式实现 - 防止持续请求失败的数据源
    
    规则:
    - CLOSED: 正常状态，失败计数达到阈值后转为OPEN
    - OPEN: 熔断状态，经过恢复Timeout后转为HALF_OPEN
    - HALF_OPEN: 半开状态，允许部分请求通过试探，成功后转CLOSED，失败转OPEN
    """
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        half_open_max_calls: int = 3,
        name: str = "default"
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self.name = name
        
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time: Optional[float] = None
        self._half_open_calls = 0
        self._lock = Lock()

    @property
    def failure_count(self) -> int:
        """Public property for failure count."""
        return self._failure_count

    @property
    def success_count(self) -> int:
        """Public property for success count."""
        return self._success_count
    
    @property
    def state(self) -> CircuitState:
        with self._lock:
            if self._state == CircuitState.OPEN:
                # 检查是否应该转为半开
                if self._last_failure_time is not None:
                    if time.time() - self._last_failure_time >= self.recovery_timeout:
                        self._state = CircuitState.HALF_OPEN
                        self._half_open_calls = 0
            return self._state
    
    def can_execute(self) -> bool:
        """检查是否可以执行请求"""
        with self._lock:
            if self._state == CircuitState.CLOSED:
                return True
            elif self._state == CircuitState.OPEN:
                # 检查是否超时恢复
                if self._last_failure_time is not None:
                    if time.time() - self._last_failure_time >= self.recovery_timeout:
                        self._state = CircuitState.HALF_OPEN
                        self._half_open_calls = 0
                        return True
                return False
            elif self._state == CircuitState.HALF_OPEN:
                return self._half_open_calls < self.half_open_max_calls
            return False
    
    def record_success(self):
        """记录成功调用"""
        with self._lock:
            self._success_count += 1
            if self._state == CircuitState.HALF_OPEN:
                # 半开状态下成功，恢复正常
                self._state = CircuitState.CLOSED
                self._failure_count = 0
                self._half_open_calls = 0
            elif self._state == CircuitState.CLOSED:
                self._failure_count = 0
    
    def record_failure(self):
        """记录失败调用"""
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()
            
            if self._state == CircuitState.HALF_OPEN:
                # 半开状态下失败，重新熔断
                self._state = CircuitState.OPEN
                self._half_open_calls = 0
            elif self._state == CircuitState.CLOSED:
                if self._failure_count >= self.failure_threshold:
                    self._state = CircuitState.OPEN
            elif self._state == CircuitState.OPEN:
                pass  # 已经开放，保持
    
    def get_stats(self) -> Dict:
        """获取熔断器统计"""
        with self._lock:
            return {
                "name": self.name,
                "state": self._state.value,
                "failure_count": self._failure_count,
                "last_failure_time": self._last_failure_time,
                "half_open_calls": self._half_open_calls
            }

    def reset(self):
        """重置熔断器到初始 CLOSED 状态"""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._last_failure_time = None
            self._half_open_calls = 0


# 熔断器实例 - 每个数据源一个
_circuit_breakers: Dict[str, CircuitBreaker] = {}

def _get_circuit_breaker(source_name: str) -> CircuitBreaker:
    """获取或创建指定数据源的熔断器"""
    if source_name not in _circuit_breakers:
        _circuit_breakers[source_name] = CircuitBreaker(
            failure_threshold=5,
            recovery_timeout=30.0,
            half_open_max_calls=3,
            name=source_name
        )
    return _circuit_breakers[source_name]


def reset_circuit_breakers():
    """重置所有熔断器到初始 CLOSED 状态，用于测试或手动恢复"""
    for cb in _circuit_breakers.values():
        cb.reset()


def get_circuit_breaker_status() -> Dict[str, Dict]:
    """返回所有熔断器的当前状态，用于调试和监控"""
    return {name: cb.get_stats() for name, cb in _circuit_breakers.items()}


@dataclass(frozen=True)
class DataFetchResult:
    """
    Result of a data fetch attempt with source tracking and error info.

    Attributes:
        data: DataFrame with OHLCV data, or None if completely unavailable
        source: Data source used: 'akshare_lib', 'emoney', 'netease', 'sina',
                'akshare_api', 'baostock', 'last_known', 'disk_cache', or None if failed
        is_fallback: True if using cached/stale data as fallback
        error_message: Error description if all sources failed
        sources_tried: Set of source names that were attempted
    """
    data: Optional[pd.DataFrame]
    source: Optional[str] = None
    is_fallback: bool = False
    error_message: Optional[str] = None
    sources_tried: tuple = field(default_factory=tuple)

# ========== 新增配置 ==========
# AkShare 官方 API
AKSHARE_BASE = "https://api.akshare.cool"

# 腾讯财经 API（新增）
TENCENT_BASE = "https://proxy.finance.qq.com"

# 磁盘缓存
_CACHE_DIR = os.path.join(tempfile.gettempdir(), "quant_stock_cache")
_STALE_THRESHOLD_DAYS = 2

# 超时配置（更短但更可靠）
_SHORT_TIMEOUT = 5
_LONG_TIMEOUT = 15
_MAX_RETRIES_PER_SOURCE = 3

# 源级别限流
_source_rate_limits: Dict[str, float] = {}
_rate_limit_lock = Lock()
_SOURCE_MIN_INTERVAL = 1.0  # 同一源最小请求间隔（秒）

# 最后已知良好数据（进程内备份）
_last_known_data: Dict[str, pd.DataFrame] = {}
_last_known_lock = Lock()  # 保护 _last_known_data 的线程安全

# 数据源配置
SINA_BASE = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php"
SINA_KLINE = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"

# 东方财富 API
EMONEY_BASE = "https://push2his.eastmoney.com"
EMONEY_KLINE = "https://push2his.eastmoney.com/api/qt/stock/kline/get"

# 网易财经 API
NETEASE_BASE = "http://quotes.money.163.com"
NETEASE_KLINE = "http://quotes.money.163.com/service/chddata.html"

# 请求限流
_REQUEST_DELAY = 0.3  # 300ms延迟
_MAX_RETRIES = 5
_INITIAL_RETRY_DELAY = 1.0
_MAX_RETRY_DELAY = 30.0

# Session复用
_session = None

# 尝试导入akshare（更稳定的数据源）
_akshare_available = False
try:
    import akshare as ak
    _akshare_available = True
except ImportError:
    pass

# 尝试导入baostock（备用数据源）
_baostock_available = False
try:
    import baostock as bs
    _baostock_available = True
except ImportError:
    pass

# 初始化baostock
if _baostock_available:
    try:
        bs.login()
    except Exception:
        _baostock_available = False


def _get_session() -> requests.Session:
    """获取或创建请求Session"""
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Referer': 'http://finance.sina.com.cn'
        })
    return _session


# 尝试导入pyarrow（用于parquet支持）
_pyarrow_available = False
try:
    import pyarrow
    _pyarrow_available = True
except ImportError:
    pass


# ========== 新增缓存函数 ==========
def _get_cache_path(code: str, use_parquet: bool = True) -> str:
    """获取缓存文件路径"""
    os.makedirs(_CACHE_DIR, exist_ok=True)
    safe_code = code.replace('sh', '').replace('sz', '')
    ext = '.parquet' if use_parquet else '.json'
    return os.path.join(_CACHE_DIR, f"{safe_code}_cache{ext}")


def _read_disk_cache(code: str) -> Optional[pd.DataFrame]:
    """从磁盘读取缓存（优先parquet，fallback到JSON）"""
    # 先尝试parquet
    parquet_path = _get_cache_path(code, use_parquet=True)
    json_path = _get_cache_path(code, use_parquet=False)

    # 检查新鲜度（使用parquet的mtime或JSON的timestamp）
    def _is_fresh(path: str, is_parquet: bool) -> bool:
        if not os.path.exists(path):
            return False
        try:
            if is_parquet:
                mtime = datetime.fromtimestamp(os.path.getmtime(path))
            else:
                with open(path, 'r', encoding='utf-8') as f:
                    cache_data = json.load(f)
                mtime = datetime.fromisoformat(cache_data['timestamp'])
            return datetime.now() - mtime <= timedelta(days=_STALE_THRESHOLD_DAYS)
        except Exception:
            return False

    # 尝试parquet读取
    if os.path.exists(parquet_path):
        try:
            df = pd.read_parquet(parquet_path)
            if len(df) > 0 and _is_fresh(parquet_path, is_parquet=True):
                return df
            # parquet存在但过期或无效，删除它尝试JSON
            try:
                os.remove(parquet_path)
            except Exception:
                pass
        except Exception:
            # parquet读取失败，尝试删除损坏的parquet文件
            try:
                os.remove(parquet_path)
            except Exception:
                pass

    # 尝试JSON fallback
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)

            cached_time = datetime.fromisoformat(cache_data['timestamp'])
            if datetime.now() - cached_time > timedelta(days=_STALE_THRESHOLD_DAYS):
                return None

            df = pd.read_json(StringIO(cache_data['data']), orient='split')
            return df if len(df) > 0 else None
        except Exception:
            return None

    return None


def _write_disk_cache(code: str, df: pd.DataFrame) -> None:
    """写入磁盘缓存（优先parquet，fallback到JSON）"""
    if df is None or len(df) == 0:
        return

    parquet_path = _get_cache_path(code, use_parquet=True)
    json_path = _get_cache_path(code, use_parquet=False)

    # 尝试parquet写入（更快，压缩更好）
    if _pyarrow_available:
        try:
            df.to_parquet(parquet_path, index=True)
            # 删除旧JSON缓存（如果存在）
            try:
                os.remove(json_path)
            except Exception:
                pass
            return
        except Exception:
            pass

    # JSON fallback
    try:
        cache_data = {
            'timestamp': datetime.now().isoformat(),
            'data': df.to_json(orient='split', date_format='iso')
        }
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f)
    except Exception:
        pass


def _is_data_stale(df: pd.DataFrame) -> bool:
    """检查数据是否过期（考虑交易日历，周末数据不算过期）"""
    if df is None or len(df) == 0:
        return True
    try:
        latest_date = pd.to_datetime(df.index[-1])
        now = datetime.now()
        age = now - latest_date
        age_days = age.total_seconds() / 86400  # 精确天数（含小数部分）

        # 交易日判断：周末数据不算过期
        # 如果最新数据是最近的交易日（不超过3天，且不是在未来），则不算过期
        if age_days <= 3 and latest_date <= now:
            # 如果是周末，检查是否是上周五的数据
            if latest_date.weekday() >= 5:  # 周六或周日
                # 检查是否有更新的交易日数据
                return age_days > 1  # 周六超过1天或周日都算过期
            return False  # 工作日数据，最多3天都算有效

        # 超过3天的数据视为过期
        return True
    except Exception:
        return True


def _check_rate_limit(source: str) -> None:
    """源级别限流检查"""
    with _rate_limit_lock:
        now = time.time()
        last_request = _source_rate_limits.get(source, 0)
        elapsed = now - last_request
        if elapsed < _SOURCE_MIN_INTERVAL:
            time.sleep(_SOURCE_MIN_INTERVAL - elapsed)
        _source_rate_limits[source] = time.time()


def _save_last_known(code: str, df: pd.DataFrame) -> None:
    """保存最后已知良好数据"""
    with _last_known_lock:
        _last_known_data[code] = df.copy()


def _exponential_backoff(attempt: int) -> float:
    """指数退避算法（带抖动）"""
    delay = min(_INITIAL_RETRY_DELAY * (2 ** attempt), _MAX_RETRY_DELAY)
    jitter = delay * 0.1 * random.random()
    return delay + jitter


def _validate_dataframe(df: pd.DataFrame) -> bool:
    """验证DataFrame有效性"""
    if df is None or len(df) == 0:
        return False
    required_cols = ['open', 'close', 'high', 'low', 'volume']
    return all(col in df.columns for col in required_cols)


def _parse_sina_data(data: List, code: str) -> Optional[pd.DataFrame]:
    """解析新浪数据"""
    try:
        if not data:
            return None

        df = pd.DataFrame(data)
        df = df.rename(columns={
            'day': 'date', 'open': 'open', 'close': 'close',
            'high': 'high', 'low': 'low', 'volume': 'volume'
        })
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date').sort_index()

        for col in ['open', 'close', 'high', 'low', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # 验证数据
        df = df.dropna(subset=['close', 'open'])
        if len(df) == 0:
            return None

        df['pct_change'] = df['close'].pct_change() * 100
        return df[['open', 'close', 'high', 'low', 'volume', 'pct_change']]
    except Exception:
        return None


def _parse_emoney_data(data: Dict, code: str) -> Optional[pd.DataFrame]:
    """解析东方财富数据"""
    try:
        if not data or 'data' not in data:
            return None

        klines = data.get('data', {}).get('klines', [])
        if not klines:
            return None

        records = []
        for kline in klines:
            parts = kline.split(',')
            if len(parts) >= 6:
                records.append({
                    'date': parts[0],
                    'open': float(parts[1]),
                    'close': float(parts[2]),
                    'high': float(parts[3]),
                    'low': float(parts[4]),
                    'volume': float(parts[5])
                })

        if not records:
            return None

        df = pd.DataFrame(records)
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date').sort_index()
        df['pct_change'] = df['close'].pct_change() * 100
        return df[['open', 'close', 'high', 'low', 'volume', 'pct_change']]
    except Exception:
        return None


def _fetch_sina(code: str, days: int, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Optional[pd.DataFrame]:
    """从新浪获取数据"""
    c = code.strip().replace('sh', '').replace('sz', '')
    symbol = f"sh{c}" if c.startswith('6') else f"sz{c}"

    url = SINA_KLINE
    params = {'symbol': symbol, 'scale': 240, 'ma': 'no', 'datalen': min(days, 500)}

    session = _get_session()
    r = session.get(url, params=params, timeout=_SHORT_TIMEOUT)

    if r.status_code != 200:
        return None

    data = json.loads(r.text)
    if not data:
        return None

    df = _parse_sina_data(data, code)
    if df is not None and (start_date or end_date):
        df = _filter_by_date(df, start_date, end_date)
    return df


def _fetch_emoney(code: str, days: int, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Optional[pd.DataFrame]:
    """从东方财富获取数据"""
    c = code.strip().replace('sh', '').replace('sz', '')
    # 东财需要完整市场前缀
    prefix = '1.' if c.startswith('6') else '0.'
    symbol = f"{prefix}{c}"

    params = {
        'secid': symbol,
        'ut': 'fa1d36fd8808b8a3a06f7632b9b1e087',
        'fields1': 'f1,f2,f3,f4,f5,f6',
        'fields2': 'f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61',
        'klt': '101',  # 日K
        'fqt': '1',    # 前复权
        'end': end_date if end_date else '20500101',
        'lmt': min(days, 500)
    }
    if start_date:
        params['lmt'] = 5000  # fetch enough for date filtering

    session = _get_session()
    r = session.get(EMONEY_KLINE, params=params, timeout=_SHORT_TIMEOUT)

    if r.status_code != 200:
        return None

    data = r.json()
    df = _parse_emoney_data(data, code)
    if df is not None and (start_date or end_date):
        df = _filter_by_date(df, start_date, end_date)
    return df


def _fetch_netease(code: str, days: int, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Optional[pd.DataFrame]:
    """从网易财经获取数据"""
    c = code.strip().replace('sh', '').replace('sz', '')
    # 网易前缀: 0=深圳, 1=上海
    prefix = '1' if c.startswith('6') else '0'
    symbol = f"{prefix}{c}"

    params = {
        'code': symbol,
        'start': '19700101',
        'end': end_date if end_date else '20500101',
        'fields': 'TCLOSE;HIGH;LOW;TOPEN;VOTURNOVER;VATURNOVER'
    }

    session = _get_session()
    r = session.get(NETEASE_KLINE, params=params, timeout=_SHORT_TIMEOUT)

    if r.status_code != 200:
        return None

    # 网易返回GBK编码的CSV
    try:
        r.encoding = 'gb2312'
        from io import StringIO
        df = pd.read_csv(StringIO(r.text))
        if df is None or len(df) == 0:
            return None

        df = df.rename(columns={
            '日期': 'date', '开盘价': 'open', '收盘价': 'close',
            '最高价': 'high', '最低价': 'low', '成交量': 'volume'
        })
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date').sort_index()
        if start_date or end_date:
            df = _filter_by_date(df, start_date, end_date)
        else:
            df = df.tail(days)

        for col in ['open', 'close', 'high', 'low', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        df = df.dropna(subset=['close', 'open'])
        if len(df) == 0:
            return None

        df['pct_change'] = df['close'].pct_change() * 100
        return df[['open', 'close', 'high', 'low', 'volume', 'pct_change']]
    except Exception:
        return None


def _fetch_akshare_lib(code: str, days: int, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Optional[pd.DataFrame]:
    """直接使用akshare Python库获取数据（最可靠）- 带超时重试"""
    if not _akshare_available:
        return None
    c = code.strip().replace('sh', '').replace('sz', '')
    last_error = None
    for attempt in range(_MAX_RETRIES_PER_SOURCE):
        try:
            end = end_date if end_date else datetime.now().strftime('%Y%m%d')
            if start_date:
                start = start_date
            else:
                start = (datetime.now() - timedelta(days=days * 2)).strftime('%Y%m%d')
            import akshare as ak
            import sys
            
            # Timeout wrapper for akshare calls
            if sys.platform != 'win32':
                import signal
                def _timeout_handler(signum, frame):
                    raise TimeoutError(f"akshare fetch timed out after {_LONG_TIMEOUT}s")
                signal.signal(signal.SIGALRM, _timeout_handler)
                signal.alarm(_LONG_TIMEOUT)
                try:
                    df = ak.stock_zh_a_hist(symbol=c, period="daily",
                                            start_date=start, end_date=end, adjust="qfq")
                finally:
                    signal.alarm(0)
            else:
                import threading
                result = {}
                exc_info = {}
                
                def _thread_target():
                    try:
                        result['df'] = ak.stock_zh_a_hist(symbol=c, period="daily",
                                                          start_date=start, end_date=end, adjust="qfq")
                    except Exception:
                        exc_info['exc'] = sys.exc_info()
                
                t = threading.Thread(target=_thread_target)
                t.daemon = True
                t.start()
                t.join(timeout=_LONG_TIMEOUT)
                if t.is_alive():
                    raise TimeoutError(f"akshare fetch timed out after {_LONG_TIMEOUT}s")
                if exc_info:
                    raise exc_info['exc'][1]
                df = result.get('df')
            
            if df is None or len(df) == 0:
                last_error = "empty result"
                time.sleep(_exponential_backoff(attempt))
                continue

            df = df.rename(columns={
                '日期': 'date', '开盘': 'open', '收盘': 'close',
                '最高': 'high', '最低': 'low', '成交量': 'volume'
            })
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date').sort_index()
            if not start_date and not end_date:
                df = df.tail(days)
            for col in ['open', 'close', 'high', 'low', 'volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            df = df.dropna(subset=['close', 'open'])
            if len(df) == 0:
                last_error = "empty after parse"
                time.sleep(_exponential_backoff(attempt))
                continue
            df['pct_change'] = df['close'].pct_change() * 100
            return df[['open', 'close', 'high', 'low', 'volume', 'pct_change']]
        except TimeoutError as e:
            last_error = str(e)
            if attempt < _MAX_RETRIES_PER_SOURCE - 1:
                time.sleep(_exponential_backoff(attempt))
        except Exception as e:
            last_error = f"akshare_lib: {str(e)}"
            if attempt < _MAX_RETRIES_PER_SOURCE - 1:
                time.sleep(_exponential_backoff(attempt))
    return None


def _fetch_akshare(code: str, days: int, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Optional[pd.DataFrame]:
    """从AkShare官方API获取数据（备用源）"""
    c = code.strip().replace('sh', '').replace('sz', '')
    symbol = f"{c}.SH" if c.startswith('6') else f"{c}.SZ"

    url = f"{AKSHARE_BASE}/stock_zh_a_hist"
    params = {
        'symbol': c,
        'period': 'daily',
        'start_date': start_date if start_date else (datetime.now() - timedelta(days=days * 2)).strftime('%Y%m%d'),
        'end_date': end_date if end_date else datetime.now().strftime('%Y%m%d'),
        'adjust': 'qfq'
    }

    session = _get_session()
    try:
        r = session.get(url, params=params, timeout=_SHORT_TIMEOUT)
        if r.status_code != 200:
            return None

        data = r.json()
        if not data or 'data' not in data:
            return None

        records = data['data']
        if not records:
            return None

        df = pd.DataFrame(records)
        df = df.rename(columns={
            '日期': 'date', '开盘': 'open', '收盘': 'close',
            '最高': 'high', '最低': 'low', '成交量': 'volume'
        })
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date').sort_index()
        # Only limit to 'days' when no explicit date range is provided
        if not start_date and not end_date:
            df = df.tail(days)

        for col in ['open', 'close', 'high', 'low', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        df = df.dropna(subset=['close', 'open'])
        if len(df) == 0:
            return None

        df['pct_change'] = df['close'].pct_change() * 100
        return df[['open', 'close', 'high', 'low', 'volume', 'pct_change']]
    except Exception:
        return None


def _fetch_baostock(code: str, days: int, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Optional[pd.DataFrame]:
    """从baostock获取数据（备用源）"""
    if not _baostock_available:
        return None

    c = code.strip().replace('sh', '').replace('sz', '')
    # baostock股票代码: sh.600000 或 sz.000001
    bs_code = f"sh.{c}" if c.startswith('6') else f"sz.{c}"

    try:
        end_date_str = datetime.strptime(end_date, '%Y%m%d').strftime('%Y-%m-%d') if end_date else datetime.now().strftime('%Y-%m-%d')
        start_date_str = datetime.strptime(start_date, '%Y%m%d').strftime('%Y-%m-%d') if start_date else (datetime.now() - timedelta(days=days * 2)).strftime('%Y-%m-%d')

        rs = bs.query_history_k_data_plus(
            bs_code,
            "date,open,high,low,close,volume",
            start_date=start_date_str,
            end_date=end_date_str,
            frequency="d",
            adjustflag="2"  # 前复权
        )

        if rs.error_code != '0' or not rs.data:
            return None

        # 解析数据
        records = []
        for row in rs.data:
            try:
                records.append({
                    'date': row[0],
                    'open': float(row[1]) if row[1] else 0,
                    'close': float(row[4]) if row[4] else 0,
                    'high': float(row[2]) if row[2] else 0,
                    'low': float(row[3]) if row[3] else 0,
                    'volume': float(row[5]) if row[5] else 0
                })
            except (ValueError, TypeError):
                continue

        if not records:
            return None

        df = pd.DataFrame(records)
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date').sort_index()
        df = df.tail(days)

        for col in ['open', 'close', 'high', 'low', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        df = df.dropna(subset=['close', 'open'])
        if len(df) == 0:
            return None

        df['pct_change'] = df['close'].pct_change() * 100
        return df[['open', 'close', 'high', 'low', 'volume', 'pct_change']]
    except Exception:
        return None


def _filter_by_date(df: pd.DataFrame, start_date: Optional[str], end_date: Optional[str]) -> pd.DataFrame:
    """根据日期范围过滤DataFrame"""
    if df is None or len(df) == 0:
        return df
    if start_date:
        start_dt = pd.to_datetime(start_date)
        df = df[df.index >= start_dt]
    if end_date:
        end_dt = pd.to_datetime(end_date)
        df = df[df.index <= end_dt]
    return df


# ========== 数据质量检测工具 ==========

def detect_price_limits(df: pd.DataFrame, consecutive_threshold: int = 3) -> Dict:
    """
    检测涨跌停异常模式（连续相同收盘价）

    A股涨跌停时，连续多个交易日收盘价相同。此函数用于检测
    这种可能表示停牌、涨跌停或数据异常的模式。

    Args:
        df: 包含 OHLCV 数据的 DataFrame（需有 close, volume 列）
        consecutive_threshold: 连续相同价格的最小天数阈值

    Returns:
        Dict: 包含检测结果的字典
            - has_limit_up: 是否存在涨停模式
            - has_limit_down: 是否存在跌停模式
            - limit_periods: 检测到的涨跌停时间段列表
            - suspicious_flat_days: 疑似异常平盘天数
    """
    result = {
        'has_limit_up': False,
        'has_limit_down': False,
        'limit_periods': [],
        'suspicious_flat_days': 0
    }

    if df is None or len(df) < consecutive_threshold:
        return result

    if 'close' not in df.columns or 'volume' not in df.columns:
        return result

    try:
        # 计算连续相同收盘价的天数
        close_series = df['close'].copy()
        close_series = close_series[close_series > 0]  # 排除停牌（价格为0）

        if len(close_series) < consecutive_threshold:
            return result

        # 检测连续相同收盘价
        price_changed = close_series.diff().fillna(1) != 0
        groups = price_changed.cumsum()

        for group_id, group_data in close_series.groupby(groups):
            if len(group_data) >= consecutive_threshold and group_data.nunique() == 1:
                price = group_data.iloc[0]
                start_idx = group_data.index[0]
                end_idx = group_data.index[-1]
                period_volume = sum(
                    df.loc[idx, 'volume'] if idx in df.index else 0
                    for idx in group_data.index
                )

                period_info = {
                    'start_date': str(start_idx),
                    'end_date': str(end_idx),
                    'days': len(group_data),
                    'price': float(price),
                    'total_volume': float(period_volume)
                }

                # 低成交量 + 相同价格 = 可能停牌
                if period_volume == 0:
                    period_info['type'] = 'suspension'
                    result['limit_periods'].append(period_info)
                elif price > 0:
                    # 有成交量但价格不变 = 涨跌停
                    is_limit_up = all(
                        df.loc[idx, 'close'] >= df.loc[idx, 'open']
                        for idx in group_data.index
                        if idx in df.index
                    )
                    if is_limit_up:
                        period_info['type'] = 'limit_up'
                        result['has_limit_up'] = True
                    else:
                        period_info['type'] = 'limit_down'
                        result['has_limit_down'] = True

                    result['limit_periods'].append(period_info)
                    result['suspicious_flat_days'] += len(group_data)

    except Exception:
        # 如果检测失败，返回空结果而不是抛出异常
        pass

    return result


def detect_data_gaps(df: pd.DataFrame, max_gap_days: int = 7) -> Dict:
    """
    检测数据缺口（缺失交易日）

    识别数据中是否存在异常的日期间隔（超过正常周末间隔）。

    Args:
        df: 包含日期索引的 DataFrame
        max_gap_days: 最大允许间隔天数（超过此值视为异常缺口）

    Returns:
        Dict: 包含检测结果
            - gap_count: 缺口数量
            - gaps: 缺口详情列表
            - completeness: 数据完整度 (0-1)
    """
    result = {
        'gap_count': 0,
        'gaps': [],
        'completeness': 1.0
    }

    if df is None or len(df) < 2:
        return result

    try:
        dates = df.index
        if not isinstance(dates, pd.DatetimeIndex):
            dates = pd.to_datetime(dates)

        diffs = (dates[1:] - dates[:-1]).days

        large_gaps = diffs[diffs > max_gap_days]
        result['gap_count'] = len(large_gaps)

        for pos in range(len(diffs)):
            gap_days = int(diffs[pos])
            if gap_days > max_gap_days:
                result['gaps'].append({
                    'from_date': str(dates[pos]),
                    'to_date': str(dates[pos + 1]),
                    'gap_days': gap_days
                })

        # 计算数据完整度
        total_days = (dates[-1] - dates[0]).days
        if total_days > 0:
            estimated_trading_days = total_days * 5 / 7  # 大约 5/7 是交易日
            result['completeness'] = round(len(dates) / max(estimated_trading_days, 1), 4)

    except Exception:
        pass

    return result


def validate_ohlcv_data(df: pd.DataFrame, code: str = None) -> Dict:
    """
    综合验证 OHLCV 数据质量

    Args:
        df: 待验证的 DataFrame
        code: 股票代码（用于错误信息）

    Returns:
        Dict: 包含验证结果
            - is_valid: 数据是否基本有效
            - issues: 问题列表
            - warnings: 警告列表
            - row_count: 数据行数
            - date_range: 日期范围
    """
    code_label = code or 'unknown'
    result = {
        'is_valid': False,
        'issues': [],
        'warnings': [],
        'row_count': 0,
        'date_range': None
    }

    if df is None:
        result['issues'].append(f"{code_label}: DataFrame is None")
        return result

    if len(df) == 0:
        result['issues'].append(f"{code_label}: DataFrame is empty")
        return result

    result['row_count'] = len(df)

    # 检查必需列
    required_cols = ['open', 'close', 'high', 'low', 'volume']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        result['issues'].append(f"{code_label}: Missing columns: {missing_cols}")
        return result

    # 检查日期范围
    try:
        if isinstance(df.index, pd.DatetimeIndex):
            result['date_range'] = {
                'start': str(df.index[0]),
                'end': str(df.index[-1])
            }
    except Exception:
        result['warnings'].append(f"{code_label}: Cannot parse date index")

    # 检查负价格
    for col in ['open', 'close', 'high', 'low']:
        negative_count = (df[col] < 0).sum()
        if negative_count > 0:
            result['warnings'].append(f"{code_label}: {negative_count} negative values in '{col}'")

    # 检查 NaN
    nan_counts = df[required_cols].isna().sum()
    total_nans = nan_counts.sum()
    if total_nans > 0:
        for col, count in nan_counts.items():
            if count > 0:
                result['warnings'].append(f"{code_label}: {count} NaN values in '{col}'")

    # 检查成交量为零的价格不变（可能停牌）
    zero_vol_stops = ((df['volume'] == 0) & (df['close'] > 0)).sum()
    if zero_vol_stops > 0:
        result['warnings'].append(f"{code_label}: {zero_vol_stops} rows with zero volume but non-zero price")

    # 检查高低价格逻辑
    hl_violations = ((df['high'] < df['low']) | (df['high'] < df['close']) | (df['low'] > df['open'])).sum()
    if hl_violations > 0:
        result['warnings'].append(f"{code_label}: {hl_violations} rows with illogical OHLC values")

    # 检查连续相同收盘价（涨跌停/停牌模式）
    limit_result = detect_price_limits(df, consecutive_threshold=3)
    if limit_result['limit_periods']:
        result['warnings'].append(
            f"{code_label}: Detected {len(limit_result['limit_periods'])} price limit/suspension period(s)"
        )

    result['is_valid'] = len(result['issues']) == 0
    return result
# ========== TTL 内存缓存（用于 fetch_historical_data） ==========
_ttl_cache: Dict[str, tuple] = {}  # key -> (timestamp, value)
_ttl_cache_lock: Lock = Lock()  # 保护TTL缓存的线程安全锁
_TTL_SECONDS = 300  # 5分钟


def _get_ttl_cache_by_key(cache_key: str) -> Optional[pd.DataFrame]:
    """从TTL内存缓存获取（基于完整key），线程安全"""
    with _ttl_cache_lock:
        if cache_key in _ttl_cache:
            ts, df = _ttl_cache[cache_key]
            if time.time() - ts < _TTL_SECONDS:
                return df
            del _ttl_cache[cache_key]
    return None


def _set_ttl_cache_by_key(cache_key: str, df: pd.DataFrame) -> None:
    """写入TTL内存缓存（基于完整key），线程安全"""
    with _ttl_cache_lock:
        _ttl_cache[cache_key] = (time.time(), df)


def _clear_ttl_cache_by_key(cache_key: str) -> None:
    """从TTL内存缓存中删除指定key，线程安全"""
    with _ttl_cache_lock:
        _ttl_cache.pop(cache_key, None)


def clear_all_ttl_cache() -> None:
    """清空所有TTL缓存，线程安全"""
    with _ttl_cache_lock:
        _ttl_cache.clear()


def get_ttl_cache_size() -> int:
    """获取TTL缓存中的条目数量，线程安全"""
    with _ttl_cache_lock:
        return len(_ttl_cache)


def cleanup_expired_ttl_cache() -> int:
    """清理过期的TTL缓存条目，返回删除的条目数量，线程安全"""
    removed = 0
    now = time.time()
    with _ttl_cache_lock:
        expired_keys = [k for k, (ts, _) in _ttl_cache.items() if now - ts >= _TTL_SECONDS]
        for k in expired_keys:
            del _ttl_cache[k]
            removed += 1
    return removed


def fetch_historical_data(code: str, days: int = 100, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Optional[pd.DataFrame]:
    """
    获取历史K线 - 多数据源 fallback + 缓存 + 新鲜度检查
    优先级: akshare库 > 东方财富 > 网易 > 新浪 > AkShare API > baostock
    内存TTL缓存: 5分钟

    Args:
        code: 股票代码
        days: 默认获取天数（当start_date/end_date未指定时使用）
        start_date: 可选，开始日期，格式YYYYMMDD
        end_date: 可选，结束日期，格式YYYYMMDD
    """
    # 0. 先检查TTL内存缓存（最快路径）
    cache_key = f"{code}:{days}:{start_date}:{end_date}"
    cached = _get_ttl_cache_by_key(cache_key)
    if cached is not None:
        return cached
    # 0. 先尝试akshare库（最可靠）
    if _akshare_available:
        df = _fetch_akshare_lib(code, days, start_date, end_date)
        if df is not None and len(df) > days * 0.5 and not _is_data_stale(df):
            _write_disk_cache(code, df)
            _save_last_known(code, df)
            _set_ttl_cache_by_key(cache_key, df)
            return df

    # 1. 先检查磁盘缓存（快速路径）
    cached_df = _read_disk_cache(code)
    if cached_df is not None and not _is_data_stale(cached_df):
        # When date range is specified, filter cached data accordingly
        if start_date or end_date:
            cached_df = _filter_by_date(cached_df, start_date, end_date)
        _save_last_known(code, cached_df)
        _set_ttl_cache_by_key(cache_key, cached_df)
        return cached_df

    last_error = None
    sources_tried = set()

    # 按优先级尝试各数据源
    fetchers = [
        ('emoney', lambda c, d: _fetch_emoney(c, d, start_date, end_date)),
        ('netease', lambda c, d: _fetch_netease(c, d, start_date, end_date)),
        ('sina', lambda c, d: _fetch_sina(c, d, start_date, end_date)),
        ('akshare', lambda c, d: _fetch_akshare(c, d, start_date, end_date)),
        ('baostock', lambda c, d: _fetch_baostock(c, d, start_date, end_date))
    ]

    for source_name, fetcher in fetchers:
        # 熔断器检查 - 跳过熔断中的数据源
        cb = _get_circuit_breaker(source_name)
        if not cb.can_execute():
            print(f"[CIRCUIT] 跳过熔断中的数据源: {source_name} (state: {cb.state.value})")
            sources_tried.add(source_name)
            continue
        
        # 源级别限流
        _check_rate_limit(source_name)

        for attempt in range(_MAX_RETRIES_PER_SOURCE):
            try:
                sources_tried.add(source_name)
                df = fetcher(code, days)

                if df is not None and len(df) > 0:
                    # 验证数据完整性：放宽到30%（市场数据可能不完整）
                    if len(df) >= days * 0.3:
                        # 保存到磁盘缓存和内存备份
                        _write_disk_cache(code, df)
                        _save_last_known(code, df)
                        # 只有数据不 stale 才返回，否则继续尝试其他源
                        if not _is_data_stale(df):
                            cb.record_success()  # 记录成功
                            _set_ttl_cache_by_key(cache_key, df)
                            return df
                        last_error = f"{source_name} data stale"
                        # stale数据也勉强用，继续尝试更好的源

                # 尝试下一个数据源
                cb.record_failure()  # 记录失败
                break

            except json.JSONDecodeError as e:
                last_error = f"{source_name} JSON error: {e}"
                cb.record_failure()  # 记录失败
                if attempt < _MAX_RETRIES_PER_SOURCE - 1:
                    time.sleep(_exponential_backoff(attempt))
            except requests.exceptions.Timeout:
                last_error = f"{source_name} timeout"
                cb.record_failure()  # 记录失败
                if attempt < _MAX_RETRIES_PER_SOURCE - 1:
                    time.sleep(_exponential_backoff(attempt))
            except Exception as e:
                last_error = f"{source_name} error: {str(e)}"
                cb.record_failure()  # 记录失败
                if attempt < _MAX_RETRIES_PER_SOURCE - 1:
                    time.sleep(_exponential_backoff(attempt))

    # 2. 所有源都失败，尝试使用最后已知良好数据
    with _last_known_lock:
        if code in _last_known_data:
            last_known = _last_known_data[code]
            print(f"[WARN] 使用过期缓存数据 for {code}")
            _set_ttl_cache_by_key(cache_key, last_known)
            return last_known

    # 3. 最后尝试：返回磁盘缓存（即使过期）
    if cached_df is not None:
        print(f"[WARN] 使用过期缓存数据 for {code}")
        # When date range is specified, filter cached data accordingly
        if start_date or end_date:
            cached_df = _filter_by_date(cached_df, start_date, end_date)
        _set_ttl_cache_by_key(cache_key, cached_df)
        return cached_df

    print(f"[WARN] 数据获取失败 {code} (已尝试: {', '.join(sources_tried)}): {last_error}")
    # Return empty DataFrame with error indicator instead of None
    return _create_error_indicator_df(code, sources_tried, last_error)


def _create_error_indicator_df(code: str, sources_tried: set, last_error: Optional[str]) -> pd.DataFrame:
    """Create an empty DataFrame with error metadata in the index."""
    df = pd.DataFrame(columns=['open', 'close', 'high', 'low', 'volume', 'pct_change'])
    df.index.name = f'ERROR:{code}'
    return df


def fetch_historical_data_safe(code: str, days: int = 100, start_date: Optional[str] = None, end_date: Optional[str] = None) -> DataFetchResult:
    """
    获取历史K线 - 返回带完整状态信息的 DataFetchResult

    这是 fetch_historical_data 的安全版本，总会返回 DataFetchResult，
    而不会返回 None。调用者可以通过 result.data 检查是否有有效数据。

    Args:
        code: 股票代码
        days: 默认获取天数（当start_date/end_date未指定时使用）
        start_date: 可选，开始日期，格式YYYYMMDD
        end_date: 可选，结束日期，格式YYYYMMDD

    Returns:
        DataFetchResult: 包含数据源信息、是否使用fallback、以及错误信息
    """
    # 0. 先检查TTL内存缓存（最快路径）
    cache_key = f"{code}:{days}:{start_date}:{end_date}"
    cached = _get_ttl_cache_by_key(cache_key)
    if cached is not None and len(cached) > 0:
        return DataFetchResult(data=cached, source='ttl_cache', is_fallback=False)

    # 0. 先尝试akshare库（最可靠）
    if _akshare_available:
        df = _fetch_akshare_lib(code, days, start_date, end_date)
        if df is not None and len(df) > days * 0.5 and not _is_data_stale(df):
            _write_disk_cache(code, df)
            _save_last_known(code, df)
            _set_ttl_cache_by_key(cache_key, df)
            return DataFetchResult(data=df, source='akshare_lib', is_fallback=False)

    # 1. 先检查磁盘缓存（快速路径）
    cached_df = _read_disk_cache(code)
    if cached_df is not None and not _is_data_stale(cached_df):
        # When date range is specified, filter cached data accordingly
        if start_date or end_date:
            cached_df = _filter_by_date(cached_df, start_date, end_date)
        _save_last_known(code, cached_df)
        _set_ttl_cache_by_key(cache_key, cached_df)
        return DataFetchResult(data=cached_df, source='disk_cache', is_fallback=False)

    sources_tried: set = set()
    last_error = None

    # 按优先级尝试各数据源
    fetchers = [
        ('emoney', lambda c, d: _fetch_emoney(c, d, start_date, end_date)),
        ('netease', lambda c, d: _fetch_netease(c, d, start_date, end_date)),
        ('sina', lambda c, d: _fetch_sina(c, d, start_date, end_date)),
        ('akshare', lambda c, d: _fetch_akshare(c, d, start_date, end_date)),
        ('baostock', lambda c, d: _fetch_baostock(c, d, start_date, end_date))
    ]

    for source_name, fetcher in fetchers:
        # 熔断器检查 - 跳过熔断中的数据源（与 fetch_historical_data 保持一致）
        cb = _get_circuit_breaker(source_name)
        if not cb.can_execute():
            cb.record_failure()  # 记录一次跳过，保持熔断器统计准确
            sources_tried.add(source_name)
            continue

        _check_rate_limit(source_name)

        for attempt in range(_MAX_RETRIES_PER_SOURCE):
            try:
                sources_tried.add(source_name)
                df = fetcher(code, days)

                if df is not None and len(df) > 0:
                    if len(df) >= days * 0.3:
                        _write_disk_cache(code, df)
                        _save_last_known(code, df)
                        if not _is_data_stale(df):
                            cb.record_success()  # 记录成功（与 fetch_historical_data 保持一致）
                            _set_ttl_cache_by_key(cache_key, df)
                            return DataFetchResult(data=df, source=source_name, is_fallback=False)
                        last_error = f"{source_name} data stale"
                        cb.record_failure()  # stale数据也视为失败

                break

            except json.JSONDecodeError as e:
                last_error = f"{source_name} JSON error: {e}"
                cb.record_failure()  # 记录失败（与 fetch_historical_data 保持一致）
                if attempt < _MAX_RETRIES_PER_SOURCE - 1:
                    time.sleep(_exponential_backoff(attempt))
            except requests.exceptions.Timeout:
                last_error = f"{source_name} timeout"
                cb.record_failure()  # 记录失败
                if attempt < _MAX_RETRIES_PER_SOURCE - 1:
                    time.sleep(_exponential_backoff(attempt))
            except Exception as e:
                last_error = f"{source_name} error: {str(e)}"
                cb.record_failure()  # 记录失败
                if attempt < _MAX_RETRIES_PER_SOURCE - 1:
                    time.sleep(_exponential_backoff(attempt))

    # 2. 所有源都失败，尝试使用最后已知良好数据
    with _last_known_lock:
        if code in _last_known_data:
            last_known = _last_known_data[code]
            print(f"[WARN] Using stale in-memory cache for {code}")
            _set_ttl_cache_by_key(cache_key, last_known)
            return DataFetchResult(data=last_known, source='last_known', is_fallback=True)

    # 3. 最后尝试：返回磁盘缓存（即使过期）
    if cached_df is not None:
        print(f"[WARN] Using stale disk cache for {code}")
        # When date range is specified, filter cached data accordingly
        if start_date or end_date:
            cached_df = _filter_by_date(cached_df, start_date, end_date)
        _set_ttl_cache_by_key(cache_key, cached_df)
        return DataFetchResult(data=cached_df, source='disk_cache', is_fallback=True)

    # 4. 所有源和缓存都失败 - 返回带有错误信息的空DataFrame
    error_msg = f"All data sources failed for {code}. Tried: {', '.join(sources_tried) or 'none'}. Last error: {last_error}"
    print(f"[ERROR] {error_msg}")
    return DataFetchResult(
        data=_create_error_indicator_df(code, sources_tried, last_error),
        source=None,
        is_fallback=False,
        error_message=error_msg,
        sources_tried=tuple(sources_tried)
    )


def fetch_realtime_quotes(codes: List[str]) -> Dict[str, Dict]:
    """获取实时行情（使用 AkShare EASTMONEY 接口，更稳定）- 带缓存"""
    import akshare as ak
    from datetime import datetime

    result = {}

    # 快速返回：空列表或None输入避免不必要的网络调用
    if not codes:
        return result

    codes_set = set(c.strip().replace('sh', '').replace('sz', '') for c in codes)

    # 缓存机制：全市场数据缓存5秒
    cache_key = "all_a_spot"
    current_time = time.time()
    if not hasattr(fetch_realtime_quotes, '_cache'):
        fetch_realtime_quotes._cache = {}
    if not hasattr(fetch_realtime_quotes, '_cache_time'):
        fetch_realtime_quotes._cache_time = {}

    cache_valid = (cache_key in fetch_realtime_quotes._cache and
                   cache_key in fetch_realtime_quotes._cache_time and
                   current_time - fetch_realtime_quotes._cache_time[cache_key] < 5)

    try:
        # AkShare EASTMONEY 实时行情 - 更稳定可靠
        if cache_valid:
            df = fetch_realtime_quotes._cache[cache_key]
        else:
            df = ak.stock_zh_a_spot_em()
            fetch_realtime_quotes._cache[cache_key] = df
            fetch_realtime_quotes._cache_time[cache_key] = current_time

        # 过滤只包含请求的股票
        df_filtered = df[df['代码'].isin(codes_set)] if not df.empty else df
        for row in df_filtered.itertuples(index=False):
            code = row.代码
            result[code] = {
                'name': str(row.名称) if pd.notna(row.名称) else str(code),
                'price': float(row.最新价) if pd.notna(row.最新价) else 0,
                'change': float(row.涨跌额) if pd.notna(row.涨跌额) else 0,
                'pct_change': float(row.涨跌幅) if pd.notna(row.涨跌幅) else 0,
                'open': float(row.今开) if pd.notna(row.今开) else 0,
                'high': float(row.最高) if pd.notna(row.最高) else 0,
                'low': float(row.最低) if pd.notna(row.最低) else 0,
                'volume': int(row.成交量) if pd.notna(row.成交量) else 0,
                'amount': float(row.成交额) if pd.notna(row.成交额) else 0,
            }
    except Exception as e:
        print(f"[WARN] AkShare 实时行情获取失败: {e}，尝试备用接口...")

        # 备用：使用腾讯财经接口 - 批量请求优化（单请求多股票）
        session = _get_session()
        symbols = []
        code_to_orig = {}
        for code in codes:
            try:
                c = code.strip().replace('sh', '').replace('sz', '')
                if c.startswith('6'):
                    symbol = f"sh{c}"
                else:
                    symbol = f"sz{c}"
                symbols.append(symbol)
                code_to_orig[symbol] = code
            except Exception:
                continue

        # 批量获取：腾讯API支持逗号分隔多股票
        if symbols:
            try:
                # 分批处理，每批最多50个（避免URL过长）
                batch_size = 50
                for i in range(0, len(symbols), batch_size):
                    batch = symbols[i:i+batch_size]
                    url = f"https://qt.gtimg.cn/q={','.join(batch)}"
                    r = session.get(url, timeout=10)
                    if r.status_code == 200 and r.text:
                        # 腾讯返回多行，每行一个股票
                        lines = r.text.strip().split('\n')
                        for line in lines:
                            if '=' in line:
                                symbol_part, data_part = line.split('=', 1)
                                # 提取代码，如 v_"600519" -> 600519
                                sym = symbol_part.replace('v_"', '').replace('"', '')
                                if data_part and data_part.startswith('"'):
                                    parts = data_part.strip().strip('"').split('~')
                                    if len(parts) > 10:
                                        orig_code = code_to_orig.get(sym, sym)
                                        result[orig_code] = {
                                            'name': parts[1],
                                            'price': float(parts[3]) if parts[3] else 0,
                                            'change': float(parts[31]) if parts[31] else 0,
                                            'pct_change': float(parts[32]) if parts[32] else 0,
                                            'open': float(parts[5]) if parts[5] else 0,
                                            'high': float(parts[33]) if parts[33] else 0,
                                            'low': float(parts[34]) if parts[34] else 0,
                                            'volume': int(parts[36]) if parts[36] else 0,
                                            'amount': float(parts[37]) if parts[37] else 0,
                                        }
                # 无需逐个sleep，批量请求已够快
            except Exception:
                pass

    # 如果完全没数据，添加占位（避免完全无响应）
    for code in codes:
        c = code.strip().replace('sh', '').replace('sz', '')
        if c not in result:
            result[c] = {'name': code, 'price': 0, 'change': 0, 'pct_change': 0,
                        'open': 0, 'high': 0, 'low': 0, 'volume': 0, 'amount': 0}

    return result


@lru_cache(maxsize=128)
def _cached_fetch_historical(code: str, days: int) -> Optional[tuple]:
    """带缓存的历史数据获取（用于频繁调用的场景）"""
    df = fetch_historical_data(code, days)
    if df is not None:
        return df.to_dict()
    return None


def fetch_stock_batch(codes: List[str], days: int = 100) -> Dict[str, pd.DataFrame]:
    """批量获取股票历史数据（带限流）"""
    results = {}
    for code in codes:
        df = fetch_historical_data(code, days)
        if df is not None and len(df) > 20:
            results[code] = df
        time.sleep(_REQUEST_DELAY)  # 限流
    return results


def get_index_components() -> List[str]:
    """获取主要蓝筹股列表（内置默认）- 带5分钟内存缓存"""
    # 使用固定key实现TTL缓存
    current_time = time.time()
    if not hasattr(get_index_components, '_cache_time'):
        get_index_components._cache_time = 0
        get_index_components._cache_value = None
    if (current_time - get_index_components._cache_time) < 300:
        return get_index_components._cache_value

    _DEFAULT_COMPONENTS = [
        '600519', '000858', '601318', '000333', '600036',
        '600276', '000001', '600030', '601888', '600887',
        '000002', '000100', '000157', '000166', '000301',
        '000338', '000408', '000568', '000596', '000661'
    ]
    get_index_components._cache_value = _DEFAULT_COMPONENTS
    get_index_components._cache_time = current_time
    return _DEFAULT_COMPONENTS


def fetch_stock_names(codes: List[str]) -> Dict[str, str]:
    """获取股票名称"""
    names = {}
    # 批量获取所有股票的实时行情（而不是只取前5个）
    quotes = fetch_realtime_quotes(codes)
    for code, data in quotes.items():
        names[code] = data.get('name', f'股票{code}')

    defaults = {
        '600519': '贵州茅台', '000858': '五粮液', '601318': '中国平安',
        '000333': '美的集团', '600036': '招商银行', '600276': '恒瑞医药',
        '000001': '平安银行', '600030': '中信证券', '601888': '中国中免',
        '600887': '伊利股份', '000002': '万科A', '000100': 'TCL科技',
        '000157': '中联重科', '000166': '申万宏源', '000301': '东方盛虹',
        '000338': '潍柴动力', '000408': '藏格矿业', '000568': '泸州老窖',
        '000596': '古井贡酒', '000661': '长春高新'
    }
    for code in codes:
        if code not in names:
            names[code] = defaults.get(code, f'股票{code}')
    return names
