"""
Volatility Targeting Strategy
==============================
波动率目标化策略 - 通过动态仓位管理实现恒定风险暴露

核心理念:
- 市场波动率低时加仓, 波动率高时减仓
- 使组合在任何市场状态下承担近似恒定的风险
- 专业机构标配: AQR、Bridgewater 等广泛使用

核心逻辑:
  1. 用ATR或收益率标准差度量近期波动率
  2. 目标波动率 (年化) 通常设为 10%~15%
  3. 仓位 = 目标波动率 / 实际波动率, 限制在 [0.2, 2.0] 倍
  4. 结合趋势信号, 仅在趋势方向正确时放大仓位
  5. ATR动态止损 + 波动率自适应止盈

使用方法:
    strategy = VolatilityTargetingStrategy(target_vol=0.12)
    signal = strategy.generate_signals(code, df)
    
    # 或获取建议仓位
    position, vol_ratio = strategy.get_position_size(df)
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np
import pandas as pd

from .base import BaseStrategy, StockData
from .registry import register_strategy
from .config import StrategyConfig, MarketState, RiskLevel, SignalFrequency


@dataclass
class VolTargetSignal:
    """波动率目标化信号"""
    direction: int          # 1=BUY, -1=SELL, 0=HOLD
    confidence: float       # 0.0~1.0
    position_multiplier: float  # 仓位乘数 (相对于基准仓位)
    current_vol: float      # 当前实际波动率 (年化)
    target_vol: float       # 目标波动率 (年化)
    vol_ratio: float        # target_vol / current_vol
    stop_loss: float        # 动态止损价
    take_profit: float      # 动态止盈价


class VolatilityTargetingStrategy(BaseStrategy):
    """
    波动率目标化策略
    
    将专业机构的波动率目标化方法引入个人量化系统:
    - 用 ATR + 收益率波动率双维度衡量风险
    - 自动调整仓位使每日PnL标准差接近目标值
    - 结合趋势检测, 避免在震荡市中过度交易
    
    Args:
        target_vol: 目标年化波动率 (default 0.12 = 12%)
        vol_lookback: 波动率计算窗口 (default 20 日)
        atr_period: ATR计算周期 (default 14)
        min_position: 最小仓位比例 (default 0.2)
        max_position: 最大仓位比例 (default 2.0)
        trend_lookback: 趋势判断窗口 (default 60)
        use_trend_filter: 是否启用趋势过滤 (default True)
        atr_stop_mult: ATR止损倍数 (default 2.5)
        atr_tp_mult: ATR止盈倍数 (default 4.0)
    """
    
    def __init__(
        self,
        target_vol: float = 0.12,
        vol_lookback: int = 20,
        atr_period: int = 14,
        min_position: float = 0.2,
        max_position: float = 2.0,
        trend_lookback: int = 60,
        use_trend_filter: bool = True,
        atr_stop_mult: float = 2.5,
        atr_tp_mult: float = 4.0,
    ):
        super().__init__("波动率目标化策略")
        
        self.target_vol = target_vol
        self.vol_lookback = vol_lookback
        self.atr_period = atr_period
        self.min_position = min_position
        self.max_position = max_position
        self.trend_lookback = trend_lookback
        self.use_trend_filter = use_trend_filter
        self.atr_stop_mult = atr_stop_mult
        self.atr_tp_mult = atr_tp_mult
    
    def _calc_annualized_vol(self, close: pd.Series, lookback: int) -> float:
        """
        计算年化波动率 (收益率标准差 * sqrt(252))
        
        Args:
            close: 收盘价序列
            lookback: 回溯窗口
            
        Returns:
            年化波动率 (如 0.20 = 20%)
        """
        if len(close) < lookback + 1:
            return self.target_vol  # 默认返回目标值
        
        returns = close.pct_change().dropna().tail(lookback)
        if len(returns) < 5:
            return self.target_vol
        
        daily_vol = returns.std()
        annualized_vol = daily_vol * np.sqrt(252)
        
        return float(annualized_vol)
    
    def _calc_atr(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> float:
        """
        计算当前ATR值
        
        Args:
            high: 最高价序列
            low: 最低价序列
            close: 收盘价序列
            period: ATR周期
            
        Returns:
            当前ATR值
        """
        if len(high) < period + 1:
            return 0.0
        
        h = high.values
        l = low.values
        c = close.values
        
        tr1 = h[1:] - l[1:]
        tr2 = np.abs(h[1:] - c[:-1])
        tr3 = np.abs(l[1:] - c[:-1])
        
        true_range = np.maximum(tr1, np.maximum(tr2, tr3))
        true_range = pd.Series(true_range)
        
        if len(true_range) >= period:
            atr = true_range.rolling(period).mean().iloc[-1]
        else:
            atr = true_range.mean()
        
        return float(atr) if not np.isnan(atr) else 0.0
    
    def _calc_volatility_score(self, df: pd.DataFrame) -> Tuple[float, float]:
        """
        综合波动率评估 (ATR波动率 + 收益率波动率)
        
        Returns:
            (combined_vol_annualized, vol_regime)
            vol_regime: 'low' < 0.15, 'normal' 0.15-0.30, 'high' > 0.30
        """
        close = df['close']
        
        # 收益率波动率
        ret_vol = self._calc_annualized_vol(close, self.vol_lookback)
        
        # ATR波动率 (年化近似)
        high = df.get('high', close)
        low = df.get('low', close)
        atr = self._calc_atr(high, low, close, self.atr_period)
        atr_pct = atr / close.iloc[-1] if close.iloc[-1] > 0 else 0
        atr_annual = atr_pct * np.sqrt(252)
        
        # 加权平均 (收益率波动率 60% + ATR 40%)
        combined_vol = ret_vol * 0.6 + atr_annual * 0.4
        
        # 波动率区间判定
        if combined_vol < 0.15:
            regime = 'low'
        elif combined_vol < 0.30:
            regime = 'normal'
        else:
            regime = 'high'
        
        return combined_vol, regime
    
    def _detect_trend(self, close: pd.Series) -> Tuple[int, float]:
        """
        趋势检测 (用于过滤信号)
        
        Returns:
            (direction: 1/0/-1, strength: 0~1)
        """
        if len(close) < self.trend_lookback:
            return 0, 0.0
        
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        
        current = close.iloc[-1]
        ma20_val = ma20.iloc[-1]
        ma60_val = ma60.iloc[-1]
        
        # 趋势方向
        if current > ma20_val > ma60_val:
            direction = 1
            strength = min((current - ma60_val) / ma60_val * 10, 1.0)
        elif current < ma20_val < ma60_val:
            direction = -1
            strength = min((ma60_val - current) / ma60_val * 10, 1.0)
        else:
            # 均线纠缠, 趋势不明
            direction = 0
            strength = 0.0
        
        return direction, strength
    
    def get_vol_target_signal(self, df: pd.DataFrame) -> VolTargetSignal:
        """
        计算波动率目标化信号
        
        Args:
            df: OHLCV DataFrame
            
        Returns:
            VolTargetSignal: 包含方向、仓位、止损止盈等
        """
        if len(df) < max(self.trend_lookback, self.vol_lookback):
            return VolTargetSignal(
                direction=0, confidence=0.0, position_multiplier=1.0,
                current_vol=self.target_vol, target_vol=self.target_vol,
                vol_ratio=1.0, stop_loss=0.0, take_profit=0.0,
            )
        
        close = df['close']
        high = df.get('high', close)
        low = df.get('low', close)
        
        # 1. 计算当前波动率
        current_vol, vol_regime = self._calc_volatility_score(df)
        
        # 2. 计算仓位乘数 = 目标波动率 / 实际波动率
        if current_vol > 0:
            vol_ratio = self.target_vol / current_vol
        else:
            vol_ratio = 1.0
        
        # 限制仓位范围
        position_multiplier = np.clip(vol_ratio, self.min_position, self.max_position)
        
        # 3. 趋势过滤
        trend_dir, trend_strength = self._detect_trend(close)
        
        if self.use_trend_filter:
            # 下跌趋势中减仓 (但不完全退出, 保留底仓)
            if trend_dir == -1:
                position_multiplier *= max(0.3, 1.0 - trend_strength * 0.5)
        else:
            trend_dir = 0
        
        # 4. 确定交易方向
        # 波动率极低 → 可能突破在即, 轻仓跟随趋势
        if vol_regime == 'low' and trend_dir != 0:
            direction = trend_dir
            confidence = 0.5 * position_multiplier / self.max_position
        # 正常波动 + 多头趋势 → 买入
        elif vol_regime == 'normal' and trend_dir == 1:
            direction = 1
            confidence = min(0.7 * position_multiplier / self.max_position + 0.2, 1.0)
        # 正常波动 + 空头趋势 → 减仓/卖出
        elif vol_regime == 'normal' and trend_dir == -1:
            direction = -1
            confidence = min(0.6 * position_multiplier / self.max_position + 0.1, 0.9)
        # 高波动 → 保守, 减仓
        elif vol_regime == 'high':
            direction = -1 if trend_dir == -1 else 0
            confidence = 0.3 * position_multiplier / self.max_position
        else:
            direction = 0
            confidence = 0.0
        
        # 5. ATR动态止损止盈
        atr = self._calc_atr(high, low, close, self.atr_period)
        current_price = close.iloc[-1]
        
        if atr > 0:
            stop_loss = current_price - self.atr_stop_mult * atr
            take_profit = current_price + self.atr_tp_mult * atr
        else:
            stop_loss = current_price * 0.95
            take_profit = current_price * 1.10
        
        return VolTargetSignal(
            direction=int(direction),
            confidence=min(max(confidence, 0.0), 1.0),
            position_multiplier=float(position_multiplier),
            current_vol=float(current_vol),
            target_vol=self.target_vol,
            vol_ratio=float(vol_ratio),
            stop_loss=float(stop_loss),
            take_profit=float(take_profit),
        )
    
    def get_position_size(self, df: pd.DataFrame) -> Tuple[float, float]:
        """
        获取建议仓位大小
        
        Returns:
            (position_multiplier, current_annualized_vol)
            position_multiplier: 相对于基准仓位的倍数
        """
        signal = self.get_vol_target_signal(df)
        return signal.position_multiplier, signal.current_vol
    
    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """
        选股: 选择趋势向上且波动率适中的标的
        
        低波动 + 多头趋势 = 最佳风险调整收益
        """
        candidates = []
        
        for code, stock in market_data.items():
            if len(stock.data) < max(self.trend_lookback, self.vol_lookback):
                continue
            
            signal = self.get_vol_target_signal(stock.data)
            
            # 优先选择: 多头趋势 + 波动率适度 + 仓位充足
            if signal.direction == 1 and signal.position_multiplier >= 0.5:
                # 评分 = 信心度 * 仓位乘数
                score = signal.confidence * signal.position_multiplier
                candidates.append((code, score))
        
        # 按评分排序, 返回前10
        candidates.sort(key=lambda x: x[1], reverse=True)
        return [code for code, _ in candidates[:10]]
    
    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """
        生成标准格式交易信号
        
        Returns:
            ['BUY'] / ['SELL'] / ['HOLD']
        """
        if len(df) < max(self.trend_lookback, self.vol_lookback):
            return ['HOLD']
        
        signal = self.get_vol_target_signal(df)
        
        if signal.direction == 1 and signal.confidence >= 0.3:
            return ['BUY']
        elif signal.direction == -1 and signal.confidence >= 0.2:
            return ['SELL']
        else:
            return ['HOLD']


# 注册策略
register_strategy(
    VolatilityTargetingStrategy,
    StrategyConfig(
        name="volatility_targeting",
        strategy_class=VolatilityTargetingStrategy,
        description="波动率目标化策略 - 通过动态仓位管理实现恒定风险暴露",
        market_states=[MarketState.TRENDING_UP, MarketState.TRENDING_DOWN, MarketState.VOLATILE],
        risk_level=RiskLevel.MEDIUM,
        signal_frequency=SignalFrequency.MEDIUM,
        priority=5,
    ),
)
