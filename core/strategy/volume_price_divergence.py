"""
Volume-Price Divergence Detector
=================================
量价背离检测器 - 识别成交量与价格走势的不一致

核心逻辑:
- 量价背离是趋势潜在反转的重要信号
- 价升量缩 → 上涨动能减弱 (看涨转弱)
- 价跌量缩 → 下跌动能减弱 (可能止跌)
- 放量突破 → 趋势确认
- OBV (On-Balance Volume)背离 → 资金流向信号

使用方法:
    from core.strategy.volume_price_divergence import VolumePriceDivergenceStrategy
    strategy = VolumePriceDivergenceStrategy()
    signals = strategy.generate_signals(code, df)
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import numpy as np
import pandas as pd

from .base import BaseStrategy, StockData


class DivergenceType(Enum):
    """背离类型"""
    BULLISH_DIVERGENCE = "bullish"      # 看涨背离 (价跌/量增 或 OBV向上/价格向下)
    BEARISH_DIVERGENCE = "bearish"       # 看跌背离 (价涨/量缩 或 OBV向下/价格向上)
    BREAKOUT_CONFIRM = "breakout"        # 突破确认 (放量突破关键位)
    BREAKDOWN_WEAK = "weakdown"          # 缩量下跌 (下跌动能不足)
    NONE = "none"                        # 无显著背离


@dataclass
class DivergenceSignal:
    """背离信号"""
    div_type: DivergenceType
    confidence: float           # 0-1
    description: str            # 人类可读描述
    obv_trend: str              # "rising", "falling", "flat"
    volume_trend: str           # "increasing", "decreasing", "normal"
    price_trend: str            # "up", "down", "sideways"
    strength: str               # "strong", "moderate", "weak"


class VolumePriceDivergenceStrategy(BaseStrategy):
    """
    量价背离策略
    
    检测维度:
    1. OBV (On-Balance Volume) 与价格的背离
    2. 成交量趋势与价格趋势的背离
    3. 放量突破/跌破关键位 (前高/前低/均线)
    4. 缩量回调 (趋势中的量价背离)
    """
    
    def __init__(
        self,
        lookback: int = 20,
        obv_period: int = 20,
        volume_ma_period: int = 5,
        price_ma_period: int = 20,
        breakout_volume_mult: float = 1.5,
        divergence_min_bars: int = 3,
    ):
        super().__init__("量价背离策略 (Volume-Price Divergence)")
        
        self.lookback = lookback
        self.obv_period = obv_period
        self.volume_ma_period = volume_ma_period
        self.price_ma_period = price_ma_period
        self.breakout_volume_mult = breakout_volume_mult
        self.divergence_min_bars = divergence_min_bars
    
    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """选股: 筛选出现看涨背离信号的标的"""
        results = []
        for code, stock in market_data.items():
            signals = self.generate_signals(code, stock.data)
            if 'BUY' in signals:
                results.append(code)
        return results
    
    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """生成交易信号"""
        min_len = max(self.lookback, self.obv_period, self.price_ma_period) + self.divergence_min_bars
        if len(df) < min_len:
            return ['HOLD']
        
        signal = self._analyze_divergence(df)
        
        if signal.div_type == DivergenceType.BULLISH_DIVERGENCE and signal.confidence > 0.5:
            return ['BUY']
        elif signal.div_type == DivergenceType.BEARISH_DIVERGENCE and signal.confidence > 0.5:
            return ['SELL']
        elif signal.div_type == DivergenceType.BREAKOUT_CONFIRM and signal.confidence > 0.4:
            return ['BUY']
        else:
            return ['HOLD']
    
    def _compute_obv(self, close: pd.Series, volume: pd.Series) -> pd.Series:
        """计算OBV (On-Balance Volume)"""
        obv = np.zeros(len(close))
        obv[0] = volume.iloc[0]
        
        for i in range(1, len(close)):
            if close.iloc[i] > close.iloc[i-1]:
                obv[i] = obv[i-1] + volume.iloc[i]
            elif close.iloc[i] < close.iloc[i-1]:
                obv[i] = obv[i-1] - volume.iloc[i]
            else:
                obv[i] = obv[i-1]
        
        return pd.Series(obv, index=close.index)
    
    def _compute_vwap(self, high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
        """计算VWAP (Volume Weighted Average Price)"""
        typical_price = (high + low + close) / 3
        cum_vp = (typical_price * volume).cumsum()
        cum_vol = volume.cumsum()
        return cum_vp / cum_vol.replace(0, np.nan)
    
    def _get_trend_direction(self, series: pd.Series, n: int = 5) -> str:
        """判断趋势方向"""
        if len(series) < n:
            return "flat"
        recent = series.iloc[-n:]
        x = np.arange(n)
        coeffs = np.polyfit(x, recent.values, 1)
        slope = coeffs[0]
        avg_val = abs(series.iloc[-1]) if series.iloc[-1] != 0 else 1
        
        # 归一化斜率
        norm_slope = slope / avg_val * 100
        
        if norm_slope > 0.05:
            return "rising"
        elif norm_slope < -0.05:
            return "falling"
        return "flat"
    
    def _check_obv_divergence(self, close: pd.Series, volume: pd.Series) -> Tuple[DivergenceType, float]:
        """
        检测OBV价格背离
        
        Returns:
            (DivergenceType, confidence)
        """
        obv = self._compute_obv(close, volume)
        
        # 比较最近两个波峰/波谷的趋势
        # 简化版: 比较最近 N 天的趋势
        price_trend = self._get_trend_direction(close, self.divergence_min_bars + 2)
        obv_trend = self._get_trend_direction(obv, self.divergence_min_bars + 2)
        
        # 价格上涨 + OBV下降 → 看涨背离 (买入信号)
        if price_trend == "falling" and obv_trend == "rising":
            confidence = 0.65
            # 背离幅度确认
            price_change = (close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] if close.iloc[-5] != 0 else 0
            obv_change = (obv.iloc[-1] - obv.iloc[-5]) / abs(obv.iloc[-5]) if obv.iloc[-5] != 0 else 0
            if abs(obv_change) > abs(price_change) * 2:
                confidence = 0.80
            return DivergenceType.BULLISH_DIVERGENCE, confidence
        
        # 价格下跌 + OBV上升 → 看跌背离
        if price_trend == "rising" and obv_trend == "falling":
            confidence = 0.60
            price_change = (close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] if close.iloc[-5] != 0 else 0
            obv_change = (obv.iloc[-1] - obv.iloc[-5]) / abs(obv.iloc[-5]) if obv.iloc[-5] != 0 else 0
            if abs(obv_change) > abs(price_change) * 2:
                confidence = 0.75
            return DivergenceType.BEARISH_DIVERGENCE, confidence
        
        return DivergenceType.NONE, 0.0
    
    def _check_volume_breakout(self, close: pd.Series, high: pd.Series, low: pd.Series, volume: pd.Series) -> Tuple[DivergenceType, float]:
        """
        检测放量突破
        
        Returns:
            (DivergenceType, confidence)
        """
        if len(volume) < max(self.volume_ma_period, self.price_ma_period):
            return DivergenceType.NONE, 0.0
        
        avg_volume = volume.iloc[-self.volume_ma_period:].mean()
        current_volume = volume.iloc[-1]
        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1
        
        # 前N日最高价
        recent_high = high.iloc[-self.lookback:-1].max() if len(high) > self.lookback else high.iloc[:-1].max()
        recent_low = low.iloc[-self.lookback:-1].min() if len(low) > self.lookback else low.iloc[:-1].min()
        
        current_price = close.iloc[-1]
        breakout_ratio = (current_price - recent_high) / recent_high if recent_high > 0 else 0
        breakdown_ratio = (recent_low - current_price) / recent_low if recent_low > 0 else 0
        
        # 放量突破前高
        if current_price >= recent_high * 0.99 and volume_ratio > self.breakout_volume_mult:
            confidence = min(volume_ratio / 5, 0.85)  # 量越大信心越高
            return DivergenceType.BREAKOUT_CONFIRM, confidence
        
        # 放量跌破前低 (看跌)
        if current_price <= recent_low * 1.01 and volume_ratio > self.breakout_volume_mult:
            confidence = min(volume_ratio / 5, 0.80)
            return DivergenceType.BEARISH_DIVERGENCE, confidence
        
        return DivergenceType.NONE, 0.0
    
    def _check_volume_shrink_pullback(self, close: pd.Series, volume: pd.Series) -> Tuple[DivergenceType, float]:
        """
        检测缩量回调 (上升趋势中的量缩 → 健康回调, 可能继续上涨)
        """
        if len(volume) < self.lookback:
            return DivergenceType.NONE, 0.0
        
        # 整体趋势向上
        overall_trend = self._get_trend_direction(close, self.lookback)
        
        # 最近几天价格回调但成交量萎缩
        short_trend = self._get_trend_direction(close, min(5, len(close) // 3))
        short_vol_trend = self._get_trend_direction(volume, min(5, len(volume) // 3))
        
        if overall_trend == "rising" and short_trend == "falling" and short_vol_trend == "decreasing":
            # 上升趋势中的缩量回调, 看涨
            confidence = 0.55
            # 缩量越明显, 信号越强
            if volume.iloc[-1] < volume.iloc[-5:].mean() * 0.6:
                confidence = 0.70
            return DivergenceType.BULLISH_DIVERGENCE, confidence
        
        return DivergenceType.NONE, 0.0
    
    def _analyze_divergence(self, df: pd.DataFrame) -> DivergenceSignal:
        """
        综合分析所有量价背离信号
        
        Returns:
            DivergenceSignal with combined results
        """
        close = df['close']
        high = df.get('high', close)
        low = df.get('low', close)
        volume = df.get('volume', pd.Series([1] * len(close), index=close.index))
        
        # 运行三种检测方法, 取最强信号
        results = []
        
        # 1. OBV背离
        obv_type, obv_conf = self._check_obv_divergence(close, volume)
        if obv_type != DivergenceType.NONE:
            results.append((obv_type, obv_conf, "OBV价格背离"))
        
        # 2. 突破确认
        brk_type, brk_conf = self._check_volume_breakout(close, high, low, volume)
        if brk_type != DivergenceType.NONE:
            results.append((brk_type, brk_conf, "放量突破/跌破"))
        
        # 3. 缩量回调
        sp_type, sp_conf = self._check_volume_shrink_pullback(close, volume)
        if sp_type != DivergenceType.NONE:
            results.append((sp_type, sp_conf, "缩量回调"))
        
        if not results:
            return DivergenceSignal(
                div_type=DivergenceType.NONE,
                confidence=0.0,
                description="无明显量价背离信号",
                obv_trend=self._get_trend_direction(self._compute_obv(close, volume), 10),
                volume_trend=self._get_trend_direction(volume, 5),
                price_trend=self._get_trend_direction(close, 10),
                strength="weak",
            )
        
        # 选择最强信号
        results.sort(key=lambda x: x[1], reverse=True)
        best_type, best_conf, best_desc = results[0]
        
        # 如果多个信号方向一致, 提高信心
        if len(results) > 1:
            same_direction = all(r[0] == best_type or (
                (r[0] in (DivergenceType.BULLISH_DIVERGENCE, DivergenceType.BREAKOUT_CONFIRM) and 
                 best_type in (DivergenceType.BULLISH_DIVERGENCE, DivergenceType.BREAKOUT_CONFIRM))
                or
                (r[0] == DivergenceType.BEARISH_DIVERGENCE and 
                 best_type == DivergenceType.BEARISH_DIVERGENCE)
            ) for r in results)
            if same_direction:
                best_conf = min(best_conf + 0.1, 0.95)
        
        # 强度判断
        if best_conf >= 0.7:
            strength = "strong"
        elif best_conf >= 0.4:
            strength = "moderate"
        else:
            strength = "weak"
        
        return DivergenceSignal(
            div_type=best_type,
            confidence=round(best_conf, 2),
            description=f"{best_desc} (置信度: {best_conf:.0%})",
            obv_trend=self._get_trend_direction(self._compute_obv(close, volume), 10),
            volume_trend=self._get_trend_direction(volume, 5),
            price_trend=self._get_trend_direction(close, 10),
            strength=strength,
        )
    
    def get_divergence_report(self, df: pd.DataFrame) -> str:
        """生成量价背离分析报告 (人类可读)"""
        signal = self._analyze_divergence(df)
        
        report_lines = [
            f"量价背离分析报告",
            f"===================",
            f"信号类型: {signal.div_type.value}",
            f"置信度: {signal.confidence:.0%}",
            f"强度: {signal.strength}",
            f"描述: {signal.description}",
            f"",
            f"趋势分析:",
            f"  价格趋势: {signal.price_trend}",
            f"  成交量趋势: {signal.volume_trend}",
            f"  OBV趋势: {signal.obv_trend}",
        ]
        
        if signal.div_type == DivergenceType.BULLISH_DIVERGENCE:
            report_lines.append(f"  📈 建议: 考虑建仓或加仓")
        elif signal.div_type == DivergenceType.BEARISH_DIVERGENCE:
            report_lines.append(f"  📉 建议: 考虑减仓或观望")
        elif signal.div_type == DivergenceType.BREAKOUT_CONFIRM:
            report_lines.append(f"  🚀 建议: 突破确认, 可跟随")
        else:
            report_lines.append(f"  📊 建议: 继续观察")
        
        return "\n".join(report_lines)
