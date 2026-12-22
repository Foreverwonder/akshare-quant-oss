"""
Alpha Signals
=============
增值Alpha信号模块 - 提供额外的Alpha信号来源，增强策略竞争力

包含3类Alpha信号:
1. 量价背离信号 (Volume-Price Divergence): 价格创新高但成交量萎缩 → 看跌
2. 资金流向信号 (Money Flow Direction): 基于典型价格和成交量的大单净流入占比
3. 波动率收缩突破 (Volatility Contraction Breakout, VCP): Darvas波动率收缩后突破

使用方法:
    from core.strategy.alpha_signals import (
        AlphaSignalGenerator,
        VolumePriceDivergence,
        MoneyFlowDirection,
        VolatilityContractionBreakout
    )
    
    generator = AlphaSignalGenerator()
    signal, strength = generator.get_alpha_signal(df)
"""

from typing import Tuple, Dict, Optional
from enum import Enum
from dataclasses import dataclass

import pandas as pd
import numpy as np


class AlphaDirection(Enum):
    """Alpha信号方向"""
    BULLISH = 1     # 看多
    BEARISH = -1    # 看空
    NEUTRAL = 0     # 中性


@dataclass
class AlphaSignal:
    """Alpha信号结果"""
    name: str
    direction: AlphaDirection
    strength: float  # 信号强度 0.0 ~ 1.0
    description: str = ""


class VolumePriceDivergence:
    """
    量价背离信号检测器
    
    核心逻辑:
    - 价格创新高但成交量下降(量价顶背离) → 看跌信号
    - 价格创新低但成交量上升(量价底背离) → 看涨信号
    - 价格与成交量同步 → 无信号
    
    参数:
        lookback: 回溯周期,默认10根K线
        divergence_threshold: 背离确认阈值,默认0.3
    """
    
    def __init__(self, lookback: int = 10, divergence_threshold: float = 0.3):
        self.lookback = lookback
        self.divergence_threshold = divergence_threshold
    
    def detect(self, df: pd.DataFrame) -> AlphaSignal:
        """
        检测量价背离信号
        
        Args:
            df: OHLCV DataFrame, 必须包含 high, low, close, volume 列
            
        Returns:
            AlphaSignal: 检测结果
        """
        if len(df) < self.lookback + 5:
            return AlphaSignal("量价背离", AlphaDirection.NEUTRAL, 0.0, "数据不足")
        
        # 取最近lookback根K线
        lookback_data = df.tail(self.lookback)
        close = lookback_data['close'].values
        volume = lookback_data['volume'].values
        
        # 价格极值位置
        price_high_idx = np.argmax(close[-self.lookback:])
        price_low_idx = np.argmin(close[-self.lookback:])
        
        # 成交量变化率: 价格创新高区间的平均成交量 vs 总体平均
        mid = self.lookback // 2
        recent_half = volume[-mid:]
        old_half = volume[:mid]
        
        vol_change = np.mean(recent_half) / (np.mean(old_half) + 1e-8) - 1.0
        price_change = close[-1] / (close[0] + 1e-8) - 1.0
        
        # 顶背离: 价格上涨但成交量下降
        if price_change > 0.02 and vol_change < -self.divergence_threshold:
            strength = min(abs(vol_change) + abs(price_change), 1.0)
            return AlphaSignal(
                "量价背离", AlphaDirection.BEARISH, strength,
                f"价格上涨{price_change:.1%}但成交量萎缩{abs(vol_change):.1%}"
            )
        
        # 底背离: 价格下跌但成交量上升
        if price_change < -0.02 and vol_change > self.divergence_threshold:
            strength = min(abs(vol_change) + abs(price_change), 1.0)
            return AlphaSignal(
                "量价背离", AlphaDirection.BULLISH, strength,
                f"价格下跌{abs(price_change):.1%}但成交量放大{vol_change:.1%}"
            )
        
        return AlphaSignal("量价背离", AlphaDirection.NEUTRAL, 0.0, "无量价背离")


class MoneyFlowDirection:
    """
    资金流向信号检测器
    
    核心逻辑:
    - 计算典型价格 (TP = (H+L+C)/3)
    - 计算原始资金流 (MF = TP × Volume)
    - 正负资金流比例 → 判断资金净流入/流出
    - MF比率 > 1.2 → 资金净流入 (看涨)
    - MF比率 < 0.8 → 资金净流出 (看跌)
    
    参数:
        period: 计算周期,默认14
        threshold: MF比率阈值,默认1.2
    """
    
    def __init__(self, period: int = 14, threshold: float = 1.2):
        self.period = period
        self.threshold = threshold
    
    def detect(self, df: pd.DataFrame) -> AlphaSignal:
        """
        检测资金流向信号
        
        Args:
            df: OHLCV DataFrame, 必须包含 high, low, close, volume 列
            
        Returns:
            AlphaSignal: 检测结果
        """
        if len(df) < self.period + 1:
            return AlphaSignal("资金流向", AlphaDirection.NEUTRAL, 0.0, "数据不足")
        
        # 典型价格
        typical_price = (df['high'] + df['low'] + df['close']) / 3.0
        
        # 原始资金流
        raw_money_flow = typical_price * df['volume']
        
        # 计算正负资金流
        tp_diff = typical_price.diff()
        positive_mf = raw_money_flow.where(tp_diff > 0, 0.0)
        negative_mf = raw_money_flow.where(tp_diff < 0, 0.0)
        
        # 滚动求和
        pos_mf_sum = positive_mf.rolling(window=self.period).sum()
        neg_mf_sum = negative_mf.rolling(window=self.period).sum()
        
        # MF比率 (正/负)
        mf_ratio = pos_mf_sum / (neg_mf_sum + 1e-8)
        
        current_ratio = mf_ratio.iloc[-1]
        
        if current_ratio > self.threshold:
            strength = min((current_ratio - 1.0) / (self.threshold - 1.0), 1.0)
            return AlphaSignal(
                "资金流向", AlphaDirection.BULLISH, strength * 0.5,
                f"资金净流入, MF比率={current_ratio:.2f}"
            )
        elif current_ratio < 1.0 / self.threshold:
            strength = min((1.0 - current_ratio) / (1.0 - 1.0/self.threshold), 1.0)
            return AlphaSignal(
                "资金流向", AlphaDirection.BEARISH, strength * 0.5,
                f"资金净流出, MF比率={current_ratio:.2f}"
            )
        
        return AlphaSignal("资金流向", AlphaDirection.NEUTRAL, 0.0, f"MF比率={current_ratio:.2f}")


class VolatilityContractionBreakout:
    """
    波动率收缩突破信号检测器 (VCP - Volatility Contraction Pattern)
    
    核心逻辑 (Darvas / Minervini VCP变形):
    - 波动率持续收窄 → 收缩阶段 (accumulation)
    - 放量突破收缩区间上轨 → 突破信号 (看涨)
    - 计算波动率比率, 连续3个收缩周期后检测突破
    
    参数:
        period: 基础波动率计算周期,默认20
        contraction_threshold: 收缩阈值, 当前波动率/前期波动率 < 此值
        consecutive_contraction: 连续收缩次数,默认3
        breakout_volume_ratio: 突破成交量放大倍数,默认1.5
    """
    
    def __init__(
        self,
        period: int = 20,
        contraction_threshold: float = 0.7,
        consecutive_contraction: int = 3,
        breakout_volume_ratio: float = 1.5
    ):
        self.period = period
        self.contraction_threshold = contraction_threshold
        self.consecutive_contraction = consecutive_contraction
        self.breakout_volume_ratio = breakout_volume_ratio
    
    def _calc_volatility(self, close: pd.Series, period: int) -> pd.Series:
        """计算收益率标准差作为波动率"""
        returns = close.pct_change()
        return returns.rolling(window=period).std()
    
    def detect(self, df: pd.DataFrame) -> AlphaSignal:
        """
        检测波动率收缩突破信号
        
        Args:
            df: OHLCV DataFrame, 必须包含 high, low, close, volume 列
            
        Returns:
            AlphaSignal: 检测结果
        """
        if len(df) < self.period * (self.consecutive_contraction + 1) + 5:
            return AlphaSignal("VCP突破", AlphaDirection.NEUTRAL, 0.0, "数据不足")
        
        close = df['close']
        volume = df['volume']
        
        # 计算波动率
        vol = self._calc_volatility(close, self.period)
        
        # 检查连续收缩
        contraction_count = 0
        for i in range(self.consecutive_contraction, 0, -1):
            curr_idx = len(vol) - i * self.period - 1
            prev_idx = curr_idx - self.period
            
            if curr_idx < self.period or prev_idx < self.period:
                continue
            
            curr_vol = vol.iloc[curr_idx]
            prev_vol = vol.iloc[prev_idx] if prev_idx >= self.period else vol.iloc[self.period]
            
            if prev_vol > 0 and curr_vol / prev_vol < self.contraction_threshold:
                contraction_count += 1
        
        if contraction_count < self.consecutive_contraction:
            return AlphaSignal(
                "VCP突破", AlphaDirection.NEUTRAL, 0.0,
                f"收缩次数{contraction_count}/{self.consecutive_contraction}"
            )
        
        # 检测突破: 当前价格突破近期高点 + 放量
        recent_high = close[-self.period:].max()
        current_price = close.iloc[-1]
        avg_volume = volume[-self.period:].mean()
        current_volume = volume.iloc[-1]
        
        is_breakout = current_price >= recent_high
        is_volume_surge = current_volume >= avg_volume * self.breakout_volume_ratio
        
        if is_breakout and is_volume_surge:
            vol_surge_ratio = current_volume / (avg_volume + 1e-8)
            strength = min((vol_surge_ratio - self.breakout_volume_ratio) / 2.0 + 0.5, 1.0)
            return AlphaSignal(
                "VCP突破", AlphaDirection.BULLISH, strength,
                f"波动率收缩{contraction_count}次后突破, 成交量放大{vol_surge_ratio:.1f}x"
            )
        
        return AlphaSignal(
            "VCP突破", AlphaDirection.NEUTRAL, 0.0,
            f"已收缩{contraction_count}次但未突破"
        )


class AlphaSignalGenerator:
    """
    Alpha信号生成器 - 统一入口
    
    整合所有Alpha信号, 提供加权综合评估。
    
    使用方法:
        generator = AlphaSignalGenerator()
        signal, strength = generator.get_alpha_signal(df)
        
    参数:
        use_volume_price: 是否启用 量价背离信号
        use_money_flow: 是否启用资金流向信号
        use_vcp: 是否启用VCP突破信号
    """
    
    def __init__(
        self,
        use_volume_price: bool = True,
        use_money_flow: bool = True,
        use_vcp: bool = True,
        volume_weight: float = 0.3,
        money_flow_weight: float = 0.35,
        vcp_weight: float = 0.35
    ):
        self.use_volume_price = use_volume_price
        self.use_money_flow = use_money_flow
        self.use_vcp = use_vcp
        
        self.volume_weight = volume_weight
        self.money_flow_weight = money_flow_weight
        self.vcp_weight = vcp_weight
        
        self._normalize_weights()
        
        self.volume_price = VolumePriceDivergence()
        self.money_flow = MoneyFlowDirection()
        self.vcp = VolatilityContractionBreakout()
    
    def _normalize_weights(self):
        """归一化权重,确保总和为1"""
        active_weights = []
        if self.use_volume_price:
            active_weights.append(self.volume_weight)
        if self.use_money_flow:
            active_weights.append(self.money_flow_weight)
        if self.use_vcp:
            active_weights.append(self.vcp_weight)
        
        total = sum(active_weights)
        if total > 0:
            idx = 0
            if self.use_volume_price:
                self.volume_weight /= total
                idx += 1
            if self.use_money_flow:
                self.money_flow_weight /= total
                idx += 1
            if self.use_vcp:
                self.vcp_weight /= total
    
    def get_alpha_signal(self, df: pd.DataFrame) -> Tuple[AlphaDirection, float]:
        """
        获取综合Alpha信号
        
        Args:
            df: OHLCV DataFrame
            
        Returns:
            (AlphaDirection, strength): 信号方向和强度(0.0~1.0)
        """
        signals = []
        weights = []
        
        if self.use_volume_price:
            sig = self.volume_price.detect(df)
            signals.append(sig)
            weights.append(self.volume_weight)
        
        if self.use_money_flow:
            sig = self.money_flow.detect(df)
            signals.append(sig)
            weights.append(self.money_flow_weight)
        
        if self.use_vcp:
            sig = self.vcp.detect(df)
            signals.append(sig)
            weights.append(self.vcp_weight)
        
        # 加权投票
        bull_weight = 0.0
        bear_weight = 0.0
        
        for sig, w in zip(signals, weights):
            if sig.direction == AlphaDirection.BULLISH:
                bull_weight += sig.strength * w
            elif sig.direction == AlphaDirection.BEARISH:
                bear_weight += sig.strength * w
        
        net = bull_weight - bear_weight
        total_strength = bull_weight + bear_weight
        
        if net > 0.1:
            direction = AlphaDirection.BULLISH
        elif net < -0.1:
            direction = AlphaDirection.BEARISH
        else:
            direction = AlphaDirection.NEUTRAL
        
        return direction, min(total_strength, 1.0)
    
    def get_all_signals(self, df: pd.DataFrame) -> Dict[str, AlphaSignal]:
        """
        获取所有Alpha信号详情
        
        Args:
            df: OHLCV DataFrame
            
        Returns:
            {name: AlphaSignal} 字典
        """
        result = {}
        
        if self.use_volume_price:
            sig = self.volume_price.detect(df)
            result["量价背离"] = sig
        
        if self.use_money_flow:
            sig = self.money_flow.detect(df)
            result["资金流向"] = sig
        
        if self.use_vcp:
            sig = self.vcp.detect(df)
            result["VCP突破"] = sig
        
        return result
