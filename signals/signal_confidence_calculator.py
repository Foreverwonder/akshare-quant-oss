"""
Signal Confidence Calculator
============================
计算交易信号的置信度评分
"""

from typing import Dict, List, Optional
import pandas as pd
import numpy as np

from core.utils.validators import validate_not_empty, validate_range, validate_positive, handle_nan_inf


class MarketDataConfidenceCalculator:
    """计算交易信号的置信度
    
    基于市场DataFrame(OHLCV)计算信号置信度.
    使用指数加权方法更敏感地反映近期市场变化:
    - 成交量因子: 成交量是否支持信号
    - 趋势因子: 当前趋势是否支持信号  
    - 动量因子: 价格动能是否支持信号
    
    注意: 若需基于 TradingSignal 属性计算置信度,
    请使用 signal_notification.TradingSignalConfidenceCalculator.
    """

    def __init__(self, 
                 min_data_points: int = 20,
                 volume_weight: float = 0.3,
                 trend_weight: float = 0.3,
                 momentum_weight: float = 0.4):
        """
        初始化置信度计算器
        
        Args:
            min_data_points: 最少数据点数
            volume_weight: 成交量因子权重
            trend_weight: 趋势因子权重  
            momentum_weight: 动量因子权重
        """
        # 验证权重参数
        validate_range(volume_weight, 0.0, 1.0, "volume_weight")
        validate_range(trend_weight, 0.0, 1.0, "trend_weight")
        validate_range(momentum_weight, 0.0, 1.0, "momentum_weight")
        validate_positive(min_data_points, "min_data_points")
        
        self.min_data_points = min_data_points
        self.volume_weight = volume_weight
        self.trend_weight = trend_weight
        self.momentum_weight = momentum_weight

    def calculate_confidence(self, df: pd.DataFrame, signal: str) -> float:
        """
        计算信号置信度 [0, 1]
        
        Args:
            df: 包含 OHLCV 数据的 DataFrame
            signal: 信号类型 ('BUY', 'SELL', 'HOLD')
        
        Returns:
            置信度评分 0.0 ~ 1.0
        """
        # 输入验证
        validate_not_empty(df, "df")
        valid_signals = ['BUY', 'SELL', 'HOLD']
        if signal not in valid_signals:
            raise ValueError(f"signal must be one of {valid_signals}, got {signal}")
        
        if len(df) < self.min_data_points:
            return 0.5
        
        if signal == 'HOLD':
            return 0.5
        
        volume_score = self._volume_confidence(df)
        trend_score = self._trend_confidence(df, signal)
        momentum_score = self._momentum_confidence(df, signal)
        
        confidence = (
            self.volume_weight * volume_score +
            self.trend_weight * trend_score +
            self.momentum_weight * momentum_score
        )
        
        # 保护性处理：处理 NaN/Inf 值
        confidence = handle_nan_inf(confidence, 0.5)
        
        return max(0.0, min(1.0, confidence))

    def _exponential_weights(self, n: int) -> np.ndarray:
        """返回长度为n的指数加权向量（归一化，更重视近期）"""
        weights = np.exp(np.linspace(-1, 0, n))
        return weights / weights.sum()

    def _volume_confidence(self, df: pd.DataFrame) -> float:
        """成交量因子：成交量是否支持信号（指数加权，更敏感）"""
        if 'volume' not in df.columns:
            return 0.5

        avg_vol = df['volume'].mean()

        if avg_vol == 0:
            return 0.5

        # 指数加权平均（更重视近期），使用可用成交量数量
        n = min(5, len(df))
        recent_vol = df['volume'].tail(n)
        weights = self._exponential_weights(n)
        weighted_vol = (recent_vol * weights[:len(recent_vol)]).sum()

        vol_ratio = weighted_vol / avg_vol
        return max(0.0, min(1.0, vol_ratio / 2))

    def _trend_confidence(self, df: pd.DataFrame, signal: str) -> float:
        """趋势因子：当前趋势是否支持信号（指数加权，更敏感）"""
        if len(df) < 2:
            return 0.5
        
        close = df['close']
        
        # 指数加权移动平均（更重视近期），使用可用数据
        n_short = min(5, len(close))
        weights_short = self._exponential_weights(n_short)
        ma_short = (close.tail(n_short) * weights_short[:n_short]).sum()

        # 指数加权MA，窗口不足20时用可用数据指数加权
        n_long = min(20, len(close))
        weights_long = self._exponential_weights(n_long)
        ma_long = (close.tail(n_long) * weights_long[:n_long]).sum()
        
        if ma_long == 0:
            return 0.5
        
        trend_ratio = ma_short / ma_long
        
        if signal == 'BUY':
            return max(0.0, min(1.0, 1.0 if trend_ratio > 1.0 else trend_ratio))
        elif signal == 'SELL':
            return max(0.0, min(1.0, 1.0 if trend_ratio < 1.0 else 2.0 - trend_ratio))
        return 0.5

    def _momentum_confidence(self, df: pd.DataFrame, signal: str) -> float:
        """动量因子：价格动能是否支持信号（指数加权，更敏感）"""
        if len(df) < 5:
            return 0.5

        returns = df['close'].pct_change().dropna()

        if len(returns) == 0:
            return 0.5

        # 指数加权平均（更重视近期），使用可用收益数量
        n = min(5, len(returns))
        weights = self._exponential_weights(n)
        recent_returns = returns.tail(n)
        recent_momentum = (recent_returns * weights[:len(recent_returns)]).sum()

        # 保护性处理：处理 NaN/Inf 值
        recent_momentum = handle_nan_inf(recent_momentum, 0.0)

        if signal == 'BUY':
            return 1.0 if recent_momentum > 0 else max(0, 0.5 + recent_momentum)
        elif signal == 'SELL':
            return 1.0 if recent_momentum < 0 else max(0, 0.5 - recent_momentum)
        return 0.5

    def batch_calculate(self, signals: Dict[str, List[str]]) -> Dict[str, float]:
        """
        批量计算信号置信度
        
        Args:
            signals: {code: [signal]} 字典
        
        Returns:
            {code: confidence} 字典
        """
        return {code: self._signal_to_confidence(sig[0] if sig else 'HOLD') 
                for code, sig in signals.items()}

    def _signal_to_confidence(self, signal: str) -> float:
        """基础信号转置信度"""
        mapping = {'BUY': 0.6, 'SELL': 0.6, 'HOLD': 0.5}
        return mapping.get(signal, 0.5)


# 向后兼容别名（现有代码使用 SignalConfidenceCalculator 导入此类）
SignalConfidenceCalculator = MarketDataConfidenceCalculator
