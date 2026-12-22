"""
数据质量模块测试
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
import pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from data.data_quality import (
    DataAnomalyDetector,
    DataCleaner,
    DataQualityResult,
    validate_and_clean_data,
    get_detector,
)


class TestDataAnomalyDetector:
    """数据异常检测器测试"""
    
    def test_detect_valid_data(self):
        """测试正常数据"""
        df = pd.DataFrame({
            'date': pd.date_range('2024-01-01', periods=5),
            'open': [10.0, 10.5, 10.3, 10.8, 11.0],
            'high': [10.5, 11.0, 10.8, 11.2, 11.5],
            'low': [9.5, 10.0, 9.8, 10.3, 10.5],
            'close': [10.2, 10.8, 10.5, 11.0, 11.2],
            'volume': [1000000, 1200000, 800000, 1500000, 900000],
            'pct_change': [2.0, 5.88, -2.78, 4.76, 1.82],
        })
        
        detector = DataAnomalyDetector()
        result = detector.detect(df)
        
        assert result.is_valid is True
        assert result.severity == "info"
        assert len(result.issues) == 0
    
    def test_detect_zero_volume_with_price_change(self):
        """测试成交量为0但价格有变化的情况"""
        df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-02', '2024-01-03'],
            'open': [10.0, 10.5, 10.3],
            'high': [10.5, 11.0, 10.8],
            'low': [9.5, 10.0, 9.8],
            'close': [10.2, 10.8, 10.5],
            'volume': [1000000, 0, 800000],
            'pct_change': [2.0, 5.88, -2.78],
        })
        
        detector = DataAnomalyDetector()
        result = detector.detect(df)
        
        assert any("成交量为0但价格有变化" in issue for issue in result.issues)
    
    def test_detect_extreme_price_change(self):
        """测试极端价格变动"""
        df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-02'],
            'open': [10.0, 10.5],
            'high': [10.5, 11.0],
            'low': [9.5, 10.0],
            'close': [10.2, 15.0],
            'volume': [1000000, 1200000],
            'pct_change': [2.0, 50.0],  # 50%涨幅，异常
        })
        
        detector = DataAnomalyDetector()
        result = detector.detect(df)
        
        assert any("价格变动超过20%" in issue for issue in result.issues)
    
    def test_detect_infinity_values(self):
        """测试无穷值检测"""
        df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-02'],
            'open': [10.0, np.inf],
            'high': [10.5, 11.0],
            'low': [9.5, 10.0],
            'close': [10.2, 10.8],
            'volume': [1000000, 1200000],
            'pct_change': [2.0, 5.88],
        })
        
        detector = DataAnomalyDetector()
        result = detector.detect(df)
        
        assert any("无穷值" in issue for issue in result.issues)
        assert result.severity == "error"
    
    def test_detect_negative_prices(self):
        """测试负价格检测"""
        df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-02'],
            'open': [10.0, -5.0],
            'high': [10.5, 11.0],
            'low': [9.5, 10.0],
            'close': [10.2, 10.8],
            'volume': [1000000, 1200000],
            'pct_change': [2.0, 5.88],
        })
        
        detector = DataAnomalyDetector()
        result = detector.detect(df)
        
        assert any("负价格" in issue for issue in result.issues)
        assert result.severity == "error"
    
    def test_detect_price_inconsistency(self):
        """测试价格一致性问题"""
        df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-02'],
            'open': [10.0, 12.0],
            'high': [9.0, 11.0],  # high < low，违规
            'low': [9.5, 10.5],
            'close': [10.2, 10.8],
            'volume': [1000000, 1200000],
            'pct_change': [2.0, 5.88],
        })
        
        detector = DataAnomalyDetector()
        result = detector.detect(df)
        
        assert any("价格一致性违规" in issue for issue in result.issues)
    
    def test_detect_duplicate_dates(self):
        """测试重复日期检测"""
        df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-01', '2024-01-02'],
            'open': [10.0, 10.1, 10.5],
            'high': [10.5, 10.6, 11.0],
            'low': [9.5, 9.6, 10.0],
            'close': [10.2, 10.3, 10.8],
            'volume': [1000000, 1100000, 1200000],
            'pct_change': [2.0, 2.94, 5.88],
        })
        
        detector = DataAnomalyDetector()
        result = detector.detect(df)
        
        assert any("重复日期" in issue for issue in result.issues)


class TestDataCleaner:
    """数据清洗器测试"""
    
    def test_clean_nan_infinity_ffill(self):
        """测试前向填充NaN和无穷值"""
        df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-02', '2024-01-03'],
            'open': [10.0, np.nan, 10.5],
            'high': [10.5, 11.0, np.inf],
            'low': [9.5, 10.0, 10.0],
            'close': [10.2, 10.8, 10.5],
            'volume': [1000000, 1200000, 800000],
        })
        
        cleaned = DataCleaner.clean_nan_infinity(df, fill_method="ffill")
        
        assert cleaned['open'].isnull().sum() == 0
        assert np.isinf(cleaned['high']).sum() == 0
    
    def test_clean_nan_infinity_zero(self):
        """测试用0填充NaN"""
        df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-02'],
            'open': [10.0, np.nan],
            'high': [10.5, 11.0],
            'low': [9.5, 10.0],
            'close': [10.2, np.nan],
            'volume': [1000000, 1200000],
        })
        
        cleaned = DataCleaner.clean_nan_infinity(df, fill_method="zero")
        
        assert cleaned['open'].iloc[1] == 0
        assert cleaned['close'].iloc[1] == 0
    
    def test_fix_price_consistency(self):
        """测试修复价格一致性"""
        df = pd.DataFrame({
            'open': [10.0, 12.0],
            'high': [9.0, 11.0],  # 违规：high < low
            'low': [9.5, 10.5],
            'close': [10.2, 10.8],
        })
        
        fixed = DataCleaner.fix_price_consistency(df)
        
        # 第一行：high=10.0, low=9.5
        assert fixed['high'].iloc[0] >= fixed['open'].iloc[0]
        assert fixed['high'].iloc[0] >= fixed['close'].iloc[0]
        assert fixed['low'].iloc[0] <= fixed['open'].iloc[0]
        assert fixed['low'].iloc[0] <= fixed['close'].iloc[0]
    
    def test_remove_duplicates(self):
        """测试删除重复行"""
        df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-01', '2024-01-02'],
            'open': [10.0, 10.1, 10.5],
            'high': [10.5, 10.6, 11.0],
            'low': [9.5, 9.6, 10.0],
            'close': [10.2, 10.3, 10.8],
            'volume': [1000000, 1100000, 1200000],
        })
        
        deduped = DataCleaner.remove_duplicates(df)
        
        assert len(deduped) == 2


class TestValidateAndCleanData:
    """数据验证和清洗集成测试"""
    
    def test_validate_clean_workflow(self):
        """测试完整验证清洗流程"""
        df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-01', '2024-01-02'],
            'open': [10.0, 10.1, np.nan],
            'high': [10.5, 10.6, 11.0],
            'low': [9.5, 9.6, 10.0],
            'close': [10.2, 10.3, 10.5],
            'volume': [1000000, 1100000, 800000],
            'pct_change': [2.0, 2.94, -1.82],
        })
        
        result = validate_and_clean_data(df, allow_warnings=True, clean=True)
        
        assert result.is_valid is True
        assert result.cleaned_data is not None
        assert len(result.cleaned_data) == 2  # 1 duplicate removed
        assert result.cleaned_data['open'].isnull().sum() == 0  # NaN filled


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
