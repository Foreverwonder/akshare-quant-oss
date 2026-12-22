"""
Multi-Timeframe Confirmation
===============================
多时间框架确认策略 - 在不同时间维度上验证信号一致性

核心逻辑:
- 短期信号需要中期和长期趋势的确认
- 日线BUY信号 + 周线趋势向上 = 高信心
- 日线BUY信号 + 周线趋势向下 = 低信心, 可能是反弹
- 三级确认: 短线(5m/15m)、中线(日线)、长线(周线/月线)

使用方法:
    from core.strategy.multi_timeframe import MultiTimeframeConfirm
    confirm = MultiTimeframeConfirm()
    result = confirm.get_confirmed_signal(daily_df, weekly_df)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import numpy as np
import pandas as pd


class ConfirmationLevel(Enum):
    """确认等级"""
    FULL_CONFLICT = "full_conflict"     # 三级全部冲突 - 绝对不要做
    WEAK = "weak"                       # 只有单级信号, 无确认
    MODERATE = "moderate"               # 两级确认
    FULL = "full"                       # 三级完全确认 - 最强信号


@dataclass
class TimeframeAnalysis:
    """单时间框架分析结果"""
    timeframe: str              # "daily", "weekly", "monthly"
    trend_direction: int        # 1=up, -1=down, 0=neutral
    trend_strength: float       # 0-1
    signal: str                 # "BUY"/"SELL"/"HOLD"
    confidence: float           # 0-1
    ma_alignment: str           # "bullish"/"bearish"/"mixed"
    rsi: float                  # 当前RSI
    momentum: float            # 动量指标


@dataclass
class MultiTimeframeResult:
    """多时间框架综合结果"""
    primary_signal: str          # 最终信号
    confidence: float            # 综合信心度 0-1
    confirmation_level: ConfirmationLevel
    agreeing_timeframes: int     # 一致的时间框架数量
    total_timeframes: int        # 总时间框架数量
    timeframe_analyses: List[TimeframeAnalysis]
    recommendation: str          # 人类可读建议
    

class MultiTimeframeConfirm:
    """
    多时间框架确认器
    
    原理:
    1. 在每个时间框架上计算独立的趋势和动量指标
    2. 对比各时间框架的信号方向
    3. 根据一致程度得出最终信号和信心度
    """
    
    def __init__(
        self,
        fast_ma: int = 5,
        medium_ma: int = 20,
        slow_ma: int = 60,
        rsi_period: int = 14,
        momentum_period: int = 10,
    ):
        self.fast_ma = fast_ma
        self.medium_ma = medium_ma
        self.slow_ma = slow_ma
        self.rsi_period = rsi_period
        self.momentum_period = momentum_period
    
    def _compute_trend(self, close: pd.Series) -> Tuple[int, float, str]:
        """
        计算趋势方向和强度
        
        Returns:
            (direction: -1/0/1, strength: 0-1, alignment: str)
        """
        if len(close) < self.slow_ma:
            return 0, 0.0, "mixed"
        
        fast = close.rolling(self.fast_ma).mean()
        medium = close.rolling(self.medium_ma).mean()
        slow = close.rolling(self.slow_ma).mean()
        
        f, m, s = fast.iloc[-1], medium.iloc[-1], slow.iloc[-1]
        
        # 均线排列
        if f > m > s:
            alignment = "bullish"
            direction = 1
        elif f < m < s:
            alignment = "bearish"
            direction = -1
        else:
            alignment = "mixed"
            # 看短线位置
            direction = 1 if f > s else (-1 if f < s else 0)
        
        # 趋势强度: 基于均线间距
        if s != 0:
            strength = min(abs(f - s) / s * 20, 1.0)
        else:
            strength = 0.0
        
        return direction, round(strength, 3), alignment
    
    def _compute_rsi(self, close: pd.Series) -> float:
        """计算RSI"""
        if len(close) < self.rsi_period + 1:
            return 50.0
        deltas = close.diff()
        gains = deltas.clip(lower=0)
        losses = -deltas.clip(upper=0)
        avg_gain = gains.ewm(alpha=1/self.rsi_period, adjust=False).mean().iloc[-1]
        avg_loss = losses.ewm(alpha=1/self.rsi_period, adjust=False).mean().iloc[-1]
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return round(100 - (100 / (1 + rs)), 1)
    
    def _compute_momentum(self, close: pd.Series) -> float:
        """计算动量 (ROC)"""
        if len(close) < self.momentum_period:
            return 0.0
        return round((close.iloc[-1] - close.iloc[-self.momentum_period]) / close.iloc[-self.momentum_period] * 100, 2)
    
    def _determine_signal(self, direction: int, rsi: float, momentum: float) -> str:
        """根据趋势、RSI、动量确定信号"""
        if direction == 1 and rsi < 70 and momentum > 0:
            return "BUY"
        elif direction == -1 and rsi > 30 and momentum < 0:
            return "SELL"
        else:
            return "HOLD"
    
    def analyze_timeframe(self, df: pd.DataFrame, timeframe: str = "daily") -> TimeframeAnalysis:
        """分析单个时间框架"""
        close = df['close']
        
        direction, strength, alignment = self._compute_trend(close)
        rsi = self._compute_rsi(close)
        momentum = self._compute_momentum(close)
        signal = self._determine_signal(direction, rsi, momentum)
        
        # 信心度计算
        confidence = strength
        if (rsi > 70 and direction > 0) or (rsi < 30 and direction < 0):
            confidence *= 0.6  # 极端RSI降低信心, 可能面临回调
        
        return TimeframeAnalysis(
            timeframe=timeframe,
            trend_direction=direction,
            trend_strength=strength,
            signal=signal,
            confidence=round(confidence, 2),
            ma_alignment=alignment,
            rsi=rsi,
            momentum=momentum,
        )
    
    def get_confirmed_signal(
        self,
        daily_df: pd.DataFrame,
        weekly_df: Optional[pd.DataFrame] = None,
        monthly_df: Optional[pd.DataFrame] = None,
    ) -> MultiTimeframeResult:
        """
        获取多时间框架确认的信号
        
        Args:
            daily_df: 日线数据
            weekly_df: 周线数据 (可选)
            monthly_df: 月线数据 (可选)
        """
        analyses = []
        
        # 分析日线
        daily_analysis = self.analyze_timeframe(daily_df, "daily")
        analyses.append(daily_analysis)
        
        # 分析周线
        if weekly_df is not None and len(weekly_df) >= self.slow_ma:
            weekly_analysis = self.analyze_timeframe(weekly_df, "weekly")
            analyses.append(weekly_analysis)
        
        # 分析月线
        if monthly_df is not None and len(monthly_df) >= self.slow_ma:
            monthly_analysis = self.analyze_timeframe(monthly_df, "monthly")
            analyses.append(monthly_analysis)
        
        # 综合判断
        return self._combine_analyses(analyses)
    
    def _combine_analyses(self, analyses: List[TimeframeAnalysis]) -> MultiTimeframeResult:
        """综合多个时间框架的分析结果"""
        n = len(analyses)
        primary = analyses[0]  # 日线作为主框架
        
        # 统计各方向的帧数
        directions = [a.trend_direction for a in analyses]
        buy_count = sum(1 for d in directions if d > 0)
        sell_count = sum(1 for d in directions if d < 0)
        neutral_count = n - buy_count - sell_count
        
        agreeing = max(buy_count, sell_count, neutral_count)
        
        # 确认等级
        if n == 1:
            level = ConfirmationLevel.WEAK
        elif agreeing == n:
            level = ConfirmationLevel.FULL
        elif agreeing >= n - 1:
            level = ConfirmationLevel.MODERATE
        else:
            level = ConfirmationLevel.FULL_CONFLICT
        
        # 最终信号
        if buy_count > sell_count:
            primary_signal = "BUY"
        elif sell_count > buy_count:
            primary_signal = "SELL"
        else:
            primary_signal = "HOLD"
        
        # 综合信心度
        avg_confidence = np.mean([a.confidence for a in analyses])
        
        # 一致性加成
        if level == ConfirmationLevel.FULL:
            final_confidence = min(avg_confidence + 0.2, 1.0)
        elif level == ConfirmationLevel.MODERATE:
            final_confidence = min(avg_confidence + 0.1, 0.95)
        elif level == ConfirmationLevel.WEAK:
            final_confidence = avg_confidence * 0.7  # 单级确认降低信心
        else:  # FULL_CONFLICT
            final_confidence = max(avg_confidence - 0.3, 0.05)
        
        # 建议
        if level == ConfirmationLevel.FULL and primary_signal == "BUY":
            recommendation = "✅ 三级确认买入信号，可积极建仓"
        elif level == ConfirmationLevel.FULL and primary_signal == "SELL":
            recommendation = "❌ 三级确认卖出信号，建议清仓规避"
        elif level == ConfirmationLevel.MODERATE and primary_signal == "BUY":
            recommendation = "🟡 两级确认买入，可以轻仓试探"
        elif level == ConfirmationLevel.MODERATE and primary_signal == "SELL":
            recommendation = "🟠 两级确认卖出，建议减仓防守"
        elif level == ConfirmationLevel.WEAK:
            recommendation = "⚠️ 仅单级信号，建议观望等待更多确认"
        else:
            recommendation = "🚫 信号冲突强烈，不宜操作"
        
        return MultiTimeframeResult(
            primary_signal=primary_signal,
            confidence=round(final_confidence, 2),
            confirmation_level=level,
            agreeing_timeframes=agreeing,
            total_timeframes=n,
            timeframe_analyses=analyses,
            recommendation=recommendation,
        )
