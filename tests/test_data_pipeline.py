"""
数据管道审计与优化 - 新增测试套件 (P6-19)

涵盖:
- Fix 1: 线程安全 TTL 缓存
- Fix 2: fetch_historical_data_safe 熔断器集成
- Fix 3: 数据质量检测功能（涨跌停检测、数据缺口检测、OHLCV 验证）

测试要求: ≥ 10 个新测试
"""

import sys
import os
import time
import threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

# Import the module under test
import data.akshare_data as ak_module
from data.akshare_data import (
    detect_price_limits,
    detect_data_gaps,
    validate_ohlcv_data,
    _get_ttl_cache_by_key,
    _set_ttl_cache_by_key,
    _clear_ttl_cache_by_key,
    clear_all_ttl_cache,
    get_ttl_cache_size,
    cleanup_expired_ttl_cache,
    _ttl_cache_lock,
    _TTL_SECONDS,
    fetch_historical_data_safe,
    DataFetchResult,
    _get_circuit_breaker,
    CircuitBreaker,
)

import data as data_pkg  # __init__ re-exports


# ============================================================
# Fix 1: Thread-safe TTL Cache Tests
# ============================================================

class TestThreadSafeTTLCache:
    """测试线程安全的 TTL 内存缓存"""

    def setup_method(self):
        """每个测试前清理缓存"""
        clear_all_ttl_cache()

    def teardown_method(self):
        """每个测试后清理缓存"""
        clear_all_ttl_cache()

    def test_set_and_get_basic(self):
        """基本设置和获取"""
        df = pd.DataFrame({'close': [10.0, 11.0]})
        _set_ttl_cache_by_key('test_key', df)
        cached = _get_ttl_cache_by_key('test_key')
        assert cached is not None
        assert len(cached) == 2
        assert cached['close'].iloc[0] == 10.0

    def test_ttl_expiration(self):
        """TTL 过期后数据不可获取"""
        df = pd.DataFrame({'a': [1]})
        _set_ttl_cache_by_key('expire_key', df)

        # 临时将 TTL 设为 0 以模拟过期
        original_ttl = _TTL_SECONDS
        with patch.object(ak_module, '_TTL_SECONDS', 0):
            time.sleep(0.01)  # 确保过期
            cached = _get_ttl_cache_by_key('expire_key')
            assert cached is None

    def test_clear_all_cache(self):
        """清空所有缓存"""
        _set_ttl_cache_by_key('key1', pd.DataFrame({'x': [1]}))
        _set_ttl_cache_by_key('key2', pd.DataFrame({'y': [2]}))
        assert get_ttl_cache_size() == 2

        clear_all_ttl_cache()
        assert get_ttl_cache_size() == 0
        assert _get_ttl_cache_by_key('key1') is None
        assert _get_ttl_cache_by_key('key2') is None

    def test_clear_specific_key(self):
        """清除指定 key"""
        _set_ttl_cache_by_key('keep_key', pd.DataFrame({'a': [1]}))
        _set_ttl_cache_by_key('del_key', pd.DataFrame({'b': [2]}))
        assert get_ttl_cache_size() == 2

        _clear_ttl_cache_by_key('del_key')
        assert get_ttl_cache_size() == 1
        assert _get_ttl_cache_by_key('del_key') is None
        assert _get_ttl_cache_by_key('keep_key') is not None

    def test_cleanup_expired(self):
        """清理过期条目"""
        df1 = pd.DataFrame({'a': [1]})
        df2 = pd.DataFrame({'b': [2]})
        _set_ttl_cache_by_key('old_key', df1)
        _set_ttl_cache_by_key('new_key', df2)

        # 直接修改内部时间戳使其过期
        import time as t
        with ak_module._ttl_cache_lock:
            now = t.time()
            ak_module._ttl_cache['old_key'] = (now - 3600, df1)

        removed = cleanup_expired_ttl_cache()
        assert removed >= 1
        assert _get_ttl_cache_by_key('old_key') is None
        assert _get_ttl_cache_by_key('new_key') is not None

    def test_concurrent_access_no_crash(self):
        """多线程并发访问不崩溃"""
        df = pd.DataFrame({'x': range(100)})
        errors = []

        def writer(thread_id):
            try:
                for i in range(50):
                    key = f'thread_{thread_id}_key_{i}'
                    _set_ttl_cache_by_key(key, df)
            except Exception as e:
                errors.append(e)

        def reader(thread_id):
            try:
                for i in range(50):
                    key = f'thread_{thread_id}_key_{i}'
                    _get_ttl_cache_by_key(key)
            except Exception as e:
                errors.append(e)

        threads = []
        for t_id in range(4):
            threads.append(threading.Thread(target=writer, args=(t_id,)))
            threads.append(threading.Thread(target=reader, args=(t_id,)))

        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert len(errors) == 0, f"并发访问导致异常: {errors}"

    def test_get_cache_size_accuracy(self):
        """get_ttl_cache_size 返回准确计数"""
        assert get_ttl_cache_size() == 0
        _set_ttl_cache_by_key('a', pd.DataFrame())
        assert get_ttl_cache_size() == 1
        _set_ttl_cache_by_key('b', pd.DataFrame())
        assert get_ttl_cache_size() == 2
        _clear_ttl_cache_by_key('a')
        assert get_ttl_cache_size() == 1


# ============================================================
# Fix 2: Circuit Breaker Integration in fetch_historical_data_safe
# ============================================================

class TestCircuitBreakerInSafeFetcher:
    """测试 fetch_historical_data_safe 中的熔断器集成"""

    def setup_method(self):
        """清理缓存"""
        clear_all_ttl_cache()

    def teardown_method(self):
        clear_all_ttl_cache()
        # 重置所有熔断器状态
        ak_module._circuit_breakers.clear()

    def test_safe_fetch_respects_circuit_breaker(self):
        """测试 safe 版本在熔断器开启时跳过数据源"""
        code = '600519'

        # 手动将熔断器设为 OPEN 状态
        for source in ['emoney', 'netease', 'sina', 'akshare', 'baostock']:
            cb = _get_circuit_breaker(source)
            # 通过连续失败打开熔断器
            for _ in range(50):  # 超过 CONSECUTIVE_FAILURES_THRESHOLD = 10
                cb.record_failure()

        # 确保所有源都处于熔断状态
        for source in ['emoney', 'netease', 'sina', 'akshare', 'baostock']:
            cb = _get_circuit_breaker(source)
            assert cb.state.value == 'open', f"{source} should be in open state"

        with patch.object(ak_module, '_fetch_akshare_lib', return_value=None), \
             patch.object(ak_module, '_read_disk_cache', return_value=None):
            result = fetch_historical_data_safe(code, days=100)

        # 应该返回 fallback 结果或错误结果
        assert isinstance(result, DataFetchResult)
        # 数据应该为空或者来自 fallback
        if not result.is_fallback:
            assert len(result.data) == 0

    def test_safe_fetch_records_success_on_circuit_breaker(self):
        """测试 safe 版本在成功时记录 success 到熔断器"""
        code = 'test_cb_success'
        # Create enough rows to pass the >= days * 0.3 validation (30 rows for 100 days)
        # Use recent dates so _is_data_stale doesn't reject the data
        n_rows = 35
        dates = pd.bdate_range(end=pd.Timestamp.now(), periods=n_rows)
        mock_df = pd.DataFrame({
            'open': np.linspace(100.0, 105.0, n_rows),
            'close': np.linspace(101.0, 106.0, n_rows),
            'high': np.linspace(102.0, 107.0, n_rows),
            'low': np.linspace(99.0, 104.0, n_rows),
            'volume': [10000] * n_rows,
            'pct_change': [0.1] * n_rows,
        }, index=dates)

        # 预先让 cb 有一些失败记录（但不要达到threshold=5而跳闸）
        cb_emoney = _get_circuit_breaker('emoney')
        initial_failures = cb_emoney._failure_count
        for _ in range(3):  # 3 < 5 threshold
            cb_emoney.record_failure()

        with patch.object(ak_module, '_fetch_akshare_lib', return_value=None), \
             patch.object(ak_module, '_read_disk_cache', return_value=None), \
             patch.object(ak_module, '_fetch_emoney', return_value=mock_df):

            result = fetch_historical_data_safe(code, days=100)

        # 应该有数据返回
        assert result.data is not None
        assert len(result.data) > 0
        assert result.source == 'emoney'
        # 成功应该增加 success_count
        assert cb_emoney.success_count > 0

    def test_safe_fetch_records_failure_on_circuit_breaker(self):
        """测试 safe 版本在失败时记录 failure 到熔断器"""
        code = 'test_cb_fail'

        cb_netease = _get_circuit_breaker('netease')
        initial_failures = cb_netease._failure_count

        with patch.object(ak_module, '_fetch_akshare_lib', return_value=None), \
             patch.object(ak_module, '_read_disk_cache', return_value=None), \
             patch.object(ak_module, '_fetch_emoney', return_value=None), \
             patch.object(ak_module, '_fetch_netease', side_effect=Exception("network error")), \
             patch.object(ak_module, '_fetch_sina', return_value=None), \
             patch.object(ak_module, '_fetch_akshare', return_value=None), \
             patch.object(ak_module, '_fetch_baostock', return_value=None), \
             patch.object(ak_module, '_last_known_data', {}):

            result = fetch_historical_data_safe(code, days=100)

        # 应该记录了 failure
        assert cb_netease.failure_count > initial_failures


# ============================================================
# Fix 3: Data Quality Detection Tests
# ============================================================

class TestPriceLimitDetection:
    """测试涨跌停异常模式检测"""

    def test_no_price_limit_normal_data(self):
        """正常波动数据检测不到涨跌停"""
        dates = pd.date_range('2025-01-01', periods=10, freq='B')
        df = pd.DataFrame({
            'open': [10.0, 10.2, 9.8, 10.1, 10.3, 9.9, 10.4, 10.0, 9.7, 10.2],
            'close': [10.1, 9.9, 10.3, 10.0, 10.4, 9.8, 10.5, 9.9, 10.1, 10.3],
            'high': [10.3, 10.4, 10.5, 10.3, 10.6, 10.0, 10.7, 10.1, 10.3, 10.5],
            'low': [9.8, 9.7, 9.6, 9.9, 10.2, 9.6, 10.3, 9.7, 9.5, 10.0],
            'volume': [1000, 1100, 900, 1200, 1300, 950, 1400, 1050, 850, 1150],
        }, index=dates)

        result = detect_price_limits(df)
        assert result['has_limit_up'] is False
        assert result['has_limit_down'] is False
        assert result['suspicious_flat_days'] == 0

    def test_limit_up_detection(self):
        """检测涨停模式（连续相同收盘价，close >= open）"""
        dates = pd.date_range('2025-01-01', periods=5, freq='B')
        df = pd.DataFrame({
            'open': [10.0, 10.0, 10.0, 10.0, 10.0],
            'close': [10.0, 10.0, 10.0, 10.0, 10.0],  # 涨停价不变
            'high': [10.0, 10.0, 10.0, 10.0, 10.0],
            'low': [9.5, 9.5, 9.5, 9.5, 9.5],
            'volume': [5000, 5200, 4800, 5100, 4900],
        }, index=dates)

        result = detect_price_limits(df, consecutive_threshold=3)
        assert result['has_limit_up'] is True

    def test_limit_down_detection(self):
        """检测跌停模式（连续相同收盘价，close < open）"""
        dates = pd.date_range('2025-01-01', periods=4, freq='B')
        df = pd.DataFrame({
            'open': [10.0, 10.0, 10.0, 10.0],
            'close': [9.0, 9.0, 9.0, 9.0],  # 跌停价
            'high': [10.0, 10.0, 10.0, 10.0],
            'low': [9.0, 9.0, 9.0, 9.0],
            'volume': [3000, 3100, 2900, 3050],
        }, index=dates)

        result = detect_price_limits(df, consecutive_threshold=3)
        assert result['has_limit_down'] is True

    def test_suspension_detection_zero_volume(self):
        """检测停牌（成交量为零 + 价格不变）"""
        dates = pd.date_range('2025-01-01', periods=5, freq='B')
        df = pd.DataFrame({
            'open': [10.0, 10.0, 10.0, 10.0, 10.0],
            'close': [10.0, 10.0, 10.0, 10.0, 10.0],
            'high': [10.0, 10.0, 10.0, 10.0, 10.0],
            'low': [10.0, 10.0, 10.0, 10.0, 10.0],
            'volume': [0, 0, 0, 0, 0],  # 停牌零成交量
        }, index=dates)

        result = detect_price_limits(df, consecutive_threshold=3)
        assert any(p['type'] == 'suspension' for p in result['limit_periods'])

    def test_empty_dataframe(self):
        """空 DataFrame 返回空结果"""
        df = pd.DataFrame(columns=['open', 'close', 'high', 'low', 'volume'])
        result = detect_price_limits(df)
        assert result['has_limit_up'] is False
        assert result['has_limit_down'] is False
        assert result['suspicious_flat_days'] == 0

    def test_none_dataframe(self):
        """None 输入返回空结果"""
        result = detect_price_limits(None)
        assert result['has_limit_up'] is False
        assert result['has_limit_down'] is False

    def test_below_threshold(self):
        """低于阈值的连续相同价格不检测为涨跌停"""
        dates = pd.date_range('2025-01-01', periods=2, freq='B')  # 仅 2 天
        df = pd.DataFrame({
            'open': [10.0, 10.0],
            'close': [10.0, 10.0],
            'high': [10.0, 10.0],
            'low': [9.8, 9.8],
            'volume': [1000, 1100],
        }, index=dates)

        result = detect_price_limits(df, consecutive_threshold=3)
        assert result['limit_periods'] == []


class TestDataGapDetection:
    """测试数据缺口检测"""

    def test_no_gaps_in_continuous_data(self):
        """连续数据无缺口"""
        dates = pd.date_range('2025-01-01', periods=20, freq='B')
        df = pd.DataFrame({'close': range(20)}, index=dates)
        result = detect_data_gaps(df)
        assert result['gap_count'] == 0
        assert result['completeness'] > 0.8  # B日频率应该很高

    def test_gap_detection(self):
        """检测大时间间隔缺口"""
        dates = pd.to_datetime(['2025-01-01', '2025-01-02', '2025-03-01', '2025-03-02'])
        df = pd.DataFrame({'close': [10, 11, 12, 13]}, index=dates)
        result = detect_data_gaps(df, max_gap_days=7)
        assert result['gap_count'] >= 1
        assert any(g['from_date'].startswith('2025-01') and g['to_date'].startswith('2025-03')
                   for g in result['gaps'])

    def test_empty_dataframe_no_gaps(self):
        """空 DataFrame 无缺口"""
        df = pd.DataFrame()
        result = detect_data_gaps(df)
        assert result['gap_count'] == 0
        assert result['completeness'] == 1.0


class TestOHLCVValidation:
    """测试 OHLCV 数据综合验证"""

    def test_valid_data(self):
        """有效数据通过验证"""
        dates = pd.date_range('2025-01-01', periods=5, freq='B')
        df = pd.DataFrame({
            'open': [10.0, 10.1, 10.2, 10.3, 10.4],
            'close': [10.1, 10.2, 10.3, 10.4, 10.5],
            'high': [10.2, 10.3, 10.4, 10.5, 10.6],
            'low': [9.9, 10.0, 10.1, 10.2, 10.3],
            'volume': [1000, 1100, 1200, 1300, 1400],
        }, index=dates)

        result = validate_ohlcv_data(df, code='600519')
        assert result['is_valid'] is True
        assert result['row_count'] == 5
        assert result['date_range'] is not None

    def test_none_data(self):
        """None 数据标记为无效"""
        result = validate_ohlcv_data(None, code='test')
        assert result['is_valid'] is False
        assert len(result['issues']) > 0

    def test_missing_columns(self):
        """缺少必要列标记为无效"""
        df = pd.DataFrame({'close': [10.0]})
        result = validate_ohlcv_data(df, code='test')
        assert result['is_valid'] is False
        assert any('Missing columns' in issue for issue in result['issues'])

    def test_negative_prices_warning(self):
        """负价格产生警告"""
        dates = pd.date_range('2025-01-01', periods=3, freq='B')
        df = pd.DataFrame({
            'open': [10.0, -5.0, 10.0],
            'close': [10.1, 10.2, 10.3],
            'high': [10.2, 10.3, 10.4],
            'low': [9.9, 10.0, 10.1],
            'volume': [1000, 1100, 1200],
        }, index=dates)

        result = validate_ohlcv_data(df, code='test')
        assert result['is_valid'] is True  # 有数据所以 valid，但有 warning
        assert any('negative' in w.lower() or '负' in w for w in result['warnings'])

    def test_nan_values_warning(self):
        """NaN 值产生警告"""
        dates = pd.date_range('2025-01-01', periods=3, freq='B')
        df = pd.DataFrame({
            'open': [10.0, np.nan, 10.0],
            'close': [10.1, 10.2, 10.3],
            'high': [10.2, 10.3, 10.4],
            'low': [9.9, 10.0, 10.1],
            'volume': [1000, 1100, 1200],
        }, index=dates)

        result = validate_ohlcv_data(df, code='test')
        assert any('NaN' in w for w in result['warnings'])

    def test_zero_volume_warning(self):
        """零成交量警告"""
        dates = pd.date_range('2025-01-01', periods=3, freq='B')
        df = pd.DataFrame({
            'open': [10.0, 10.0, 10.0],
            'close': [10.1, 10.2, 10.3],
            'high': [10.2, 10.3, 10.4],
            'low': [9.9, 10.0, 10.1],
            'volume': [1000, 0, 1200],  # Day 2 has zero volume
        }, index=dates)

        result = validate_ohlcv_data(df, code='test')
        assert any('zero volume' in w.lower() or '零' in w for w in result['warnings'])

    def test_empty_dataframe(self):
        """空 DataFrame 标记为无效"""
        df = pd.DataFrame(columns=['open', 'close', 'high', 'low', 'volume'])
        result = validate_ohlcv_data(df, code='test')
        assert result['is_valid'] is False


# ============================================================
# Module-level Export Tests
# ============================================================

class TestModuleExports:
    """测试 __init__.py 正确导出了所有新函数"""

    def test_detect_price_limits_exported(self):
        """detect_price_limits 可从 data 包导入"""
        from data import detect_price_limits as exported
        assert callable(exported)

    def test_detect_data_gaps_exported(self):
        """detect_data_gaps 可从 data 包导入"""
        from data import detect_data_gaps as exported
        assert callable(exported)

    def test_validate_ohlcv_data_exported(self):
        """validate_ohlcv_data 可从 data 包导入"""
        from data import validate_ohlcv_data as exported
        assert callable(exported)

    def test_clear_all_ttl_cache_exported(self):
        """clear_all_ttl_cache 可从 data 包导入"""
        from data import clear_all_ttl_cache as exported
        assert callable(exported)

    def test_get_ttl_cache_size_exported(self):
        """get_ttl_cache_size 可从 data 包导入"""
        from data import get_ttl_cache_size as exported
        assert callable(exported)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
