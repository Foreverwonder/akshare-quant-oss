"""
数据质量验证与清洗模块
提供数据异常检测、NaN/Infinity处理、数据验证功能
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class DataQualityResult:
    """数据质量检测结果"""
    is_valid: bool
    issues: List[str]
    cleaned_data: Optional[pd.DataFrame]
    severity: str  # "info", "warning", "error"


class DataAnomalyDetector:
    """数据异常检测器"""
    
    def __init__(self):
        self._anomaly_checks: List[Callable] = [
            self._check_zero_volume_price_change,
            self._check_extreme_price_change,
            self._check_missing_ohlc,
            self._check_infinity_values,
            self._check_negative_prices,
            self._check_price_inconsistency,
            self._check_duplicate_dates,
        ]
    
    def detect(self, df: pd.DataFrame) -> DataQualityResult:
        """
        检测数据异常
        
        Args:
            df: 待检测的DataFrame
            
        Returns:
            DataQualityResult: 包含检测结果和清洗后的数据
        """
        issues = []
        df = df.copy()
        
        for check in self._anomaly_checks:
            issue = check(df)
            if issue:
                issues.append(issue)
        
        # 判断严重程度
        error_issues = [i for i in issues if i.startswith("[ERROR]")]
        warning_issues = [i for i in issues if i.startswith("[WARNING]")]
        
        if error_issues:
            severity = "error"
        elif warning_issues:
            severity = "warning"
        else:
            severity = "info"
        
        return DataQualityResult(
            is_valid=len(error_issues) == 0,
            issues=issues,
            cleaned_data=df,
            severity=severity
        )
    
    def _check_zero_volume_price_change(self, df: pd.DataFrame) -> Optional[str]:
        """检查成交量为0但价格有变化的情况"""
        if 'volume' not in df.columns or 'close' not in df.columns:
            return None
        
        try:
            if 'pct_change' in df.columns:
                mask = (df['volume'] == 0) & (df['pct_change'].abs() > 0)
            elif 'change' in df.columns:
                mask = (df['volume'] == 0) & (df['change'].abs() > 0)
            else:
                return None
            
            if mask.any():
                count = mask.sum()
                return f"[WARNING] 发现{count}条成交量为0但价格有变化的记录，可能为停牌或数据问题"
        except Exception as e:
            logger.debug(f"Zero volume check failed: {e}")
        return None
    
    def _check_extreme_price_change(self, df: pd.DataFrame) -> Optional[str]:
        """检查极端价格变动（涨跌停范围外）"""
        if 'pct_change' not in df.columns:
            return None
        
        try:
            # 正常涨跌停范围是±10%（ST股票±5%），超出视为异常
            extreme_mask = df['pct_change'].abs() > 20
            if extreme_mask.any():
                count = extreme_mask.sum()
                return f"[WARNING] 发现{count}条价格变动超过20%的记录，可能为数据异常或新股首日"
        except Exception as e:
            logger.debug(f"Extreme change check failed: {e}")
        return None
    
    def _check_missing_ohlc(self, df: pd.DataFrame) -> Optional[str]:
        """检查缺失的OHLC数据"""
        required = ['open', 'high', 'low', 'close']
        missing = []
        
        for col in required:
            if col not in df.columns:
                missing.append(col)
        
        if missing:
            return f"[ERROR] 缺少必要字段: {', '.join(missing)}"
        
        try:
            null_ohlc = df[required].isnull().any(axis=1).sum()
            if null_ohlc > 0:
                return f"[WARNING] 发现{null_ohlc}条包含NaN的OHLC记录"
        except Exception as e:
            logger.debug(f"Missing OHLC check failed: {e}")
        return None
    
    def _check_infinity_values(self, df: pd.DataFrame) -> Optional[str]:
        """检查无穷值"""
        try:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            inf_counts = np.isinf(df[numeric_cols]).sum().sum()
            if inf_counts > 0:
                return f"[ERROR] 发现{inf_counts}个无穷值(Infinity/-Infinity)"
        except Exception as e:
            logger.debug(f"Infinity check failed: {e}")
        return None
    
    def _check_negative_prices(self, df: pd.DataFrame) -> Optional[str]:
        """检查负价格"""
        price_cols = ['open', 'high', 'low', 'close']
        available = [c for c in price_cols if c in df.columns]
        
        if not available:
            return None
        
        try:
            neg_mask = (df[available] < 0).any(axis=1)
            if neg_mask.any():
                count = neg_mask.sum()
                return f"[ERROR] 发现{count}条负价格记录"
        except Exception as e:
            logger.debug(f"Negative price check failed: {e}")
        return None
    
    def _check_price_inconsistency(self, df: pd.DataFrame) -> Optional[str]:
        """检查价格一致性（high >= low, high >= open/close, low <= open/close）"""
        required = ['high', 'low', 'open', 'close']
        if not all(c in df.columns for c in required):
            return None
        
        try:
            # high应该 >= low
            high_low_violation = (df['high'] < df['low']).sum()
            # high应该 >= open和close
            high_oc_violation = ((df['high'] < df['open']) | (df['high'] < df['close'])).sum()
            # low应该 <= open和close
            low_oc_violation = ((df['low'] > df['open']) | (df['low'] > df['close'])).sum()
            
            total = high_low_violation + high_oc_violation + low_oc_violation
            if total > 0:
                return f"[WARNING] 发现{total}条价格一致性违规记录(high<low或超出范围)"
        except Exception as e:
            logger.debug(f"Price consistency check failed: {e}")
        return None
    
    def _check_duplicate_dates(self, df: pd.DataFrame) -> Optional[str]:
        """检查重复日期"""
        if 'date' not in df.columns:
            return None
        
        try:
            dup_count = df['date'].duplicated().sum()
            if dup_count > 0:
                return f"[WARNING] 发现{dup_count}个重复日期"
        except Exception as e:
            logger.debug(f"Duplicate date check failed: {e}")
        return None


class DataCleaner:
    """数据清洗器"""
    
    @staticmethod
    def clean_nan_infinity(
        df: pd.DataFrame,
        fill_method: str = "ffill",
        drop_threshold: float = 0.5
    ) -> pd.DataFrame:
        """
        清洗NaN和无穷值
        
        Args:
            df: 待清洗的DataFrame
            fill_method: 填充方式 ("ffill", "bfill", "zero", "drop")
            drop_threshold: 如果某行NaN比例超过此值则删除
            
        Returns:
            清洗后的DataFrame
        """
        df = df.copy()
        
        # 处理无穷值 -> NaN
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        
        # 根据方法填充或删除
        if fill_method == "drop":
            # 删除NaN比例过高的行
            nan_ratio = df[numeric_cols].isnull().mean(axis=1)
            df = df[nan_ratio <= drop_threshold]
            # 删除仍有NaN的行
            df = df.dropna(subset=numeric_cols)
        elif fill_method == "zero":
            df[numeric_cols] = df[numeric_cols].fillna(0)
        elif fill_method in ("ffill", "bfill"):
            # 按列填充
            for col in numeric_cols:
                if fill_method == "ffill":
                    df[col] = df[col].ffill()
                else:
                    df[col] = df[col].bfill()
            # 仍未处理的NaN用0填充
            df[numeric_cols] = df[numeric_cols].fillna(0)
        
        return df
    
    @staticmethod
    def fix_price_consistency(df: pd.DataFrame) -> pd.DataFrame:
        """
        修复价格一致性问题
        
        确保 high >= max(open, close, high) 和 low <= min(open, close, low)
        """
        df = df.copy()
        required = ['high', 'low', 'open', 'close']
        if not all(c in df.columns for c in required):
            return df
        
        # 修复 high
        df['high'] = df[['high', 'open', 'close']].max(axis=1)
        
        # 修复 low
        df['low'] = df[['low', 'open', 'close']].min(axis=1)
        
        return df
    
    @staticmethod
    def remove_duplicates(df: pd.DataFrame, subset: Optional[List[str]] = None) -> pd.DataFrame:
        """删除重复行"""
        if subset is None:
            subset = ['date'] if 'date' in df.columns else None
        
        if subset:
            return df.drop_duplicates(subset=subset, keep='last')
        return df.drop_duplicates(keep='last')


def validate_and_clean_data(
    df: pd.DataFrame,
    allow_warnings: bool = True,
    clean: bool = True
) -> DataQualityResult:
    """
    验证并清洗数据的便捷函数
    
    Args:
        df: 待处理的DataFrame
        allow_warnings: 是否允许警告（True=继续处理，False=警告视为错误）
        clean: 是否执行清洗
        
    Returns:
        DataQualityResult: 处理结果
    """
    detector = DataAnomalyDetector()
    result = detector.detect(df)
    
    if clean and result.cleaned_data is not None:
        cleaned = DataCleaner.clean_nan_infinity(result.cleaned_data)
        cleaned = DataCleaner.fix_price_consistency(cleaned)
        cleaned = DataCleaner.remove_duplicates(cleaned)
        result = DataQualityResult(
            is_valid=result.is_valid if allow_warnings else (result.severity != "error"),
            issues=result.issues,
            cleaned_data=cleaned,
            severity=result.severity
        )
    
    return result


# 全局检测器实例
_detector: Optional[DataAnomalyDetector] = None


def get_detector() -> DataAnomalyDetector:
    """获取全局异常检测器实例"""
    global _detector
    if _detector is None:
        _detector = DataAnomalyDetector()
    return _detector
