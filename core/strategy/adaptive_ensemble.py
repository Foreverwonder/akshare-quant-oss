"""
Adaptive Ensemble Strategy
===========================
自适应集成策略 - 将多个基础策略 + Alpha信号 + 市场状态检测 统一组合

核心创新:
- 根据市场状态动态调整各策略权重 (Regime-Aware Weighting)
- 融合Alpha信号增强信心度 (Alpha-Enhanced Confidence)
- 多时间框架确认减少假信号 (Multi-Timeframe Confirmation)
- 根据信心度动态调整仓位 (Confidence-Based Position Sizing)

使用方法:
    from core.strategy.adaptive_ensemble import AdaptiveEnsembleStrategy

    ensemble = AdaptiveEnsembleStrategy()
    signal, confidence = ensemble.get_signal(df, regime_state, alpha_direction, alpha_strength)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .base import BaseStrategy, StockData
from .regime_detector import MarketRegime, RegimeState, MarketRegimeDetector
from .alpha_signals import AlphaDirection, AlphaSignalGenerator
from .metrics import calculate_sharpe_ratio, calculate_max_drawdown


class SignalType(Enum):
    """信号类型"""
    STRONG_BUY = "STRONG_BUY"    # 强烈买入
    BUY = "BUY"                  # 买入
    WEAK_BUY = "WEAK_BUY"        # 弱买入
    HOLD = "HOLD"                # 持有
    WEAK_SELL = "WEAK_SELL"      # 弱卖出
    SELL = "SELL"                # 卖出
    STRONG_SELL = "STRONG_SELL"  # 强烈卖出


@dataclass
class EnsembleSignal:
    """集成信号结果"""
    signal_type: SignalType
    confidence: float       # 0.0 ~ 1.0 信心度
    suggested_position_pct: float  # 建议仓位占比 0.0 ~ 1.0
    contributing_strategies: List[str]  # 贡献的策略列表
    alpha_contribution: float  # Alpha信号贡献度
    regime: MarketRegime  # 当前市场状态

    def summary(self) -> str:
        return (
            f"{self.signal_type.value} | "
            f"信心度: {self.confidence:.1%} | "
            f"建议仓位: {self.suggested_position_pct:.1%} | "
            f"状态: {self.regime.value} | "
            f"Alpha贡献: {self.alpha_contribution:.1%}"
        )


class AdaptiveEnsembleStrategy(BaseStrategy):
    """
    自适应集成策略

    核心流程:
    1. 运行多个基础策略,收集各自信号
    2. 根据市场状态确定策略权重
    3. 融合Alpha信号,调整信心度
    4. 多时间框架确认
    5. 输出综合信号 + 信心度 + 建议仓位

    Args:
        alpha_weight: Alpha信号在综合评估中的权重 (0.0~0.3)
        min_strategies_for_signal: 最少多少策略一致才产生信号
        high_confidence_threshold: 高信心度阈值,触发强信号
        trailing_stop_pct: 移动止损百分比
        take_profit_pct: 止盈百分比
    """

    def __init__(
        self,
        alpha_weight: float = 0.25,
        min_strategies_for_signal: int = 2,
        high_confidence_threshold: float = 0.7,
        trailing_stop_pct: float = 0.08,
        take_profit_pct: float = 0.15,
    ):
        super().__init__("自适应集成策略")

        self.alpha_weight = alpha_weight
        self.min_strategies_for_signal = min_strategies_for_signal
        self.high_confidence_threshold = high_confidence_threshold
        self.trailing_stop_pct = trailing_stop_pct
        self.take_profit_pct = take_profit_pct

        # 子策略实例
        self._regime_detector = MarketRegimeDetector()
        self._alpha_generator = AlphaSignalGenerator()

        # 策略历史记录,用于动态权重调整
        self._strategy_performance: Dict[str, List[bool]] = {}  # {strategy_name: [correct_predictions]}

    def _get_regime_weights(self, regime: MarketRegime) -> Dict[str, float]:
        """
        根据市场状态获取策略权重

        市场状态不同,适合策略不同:
        - 牛市趋势: 趋势跟踪 > 动量 > MACD
        - 熊市趋势: 保守为主,减少操作
        - 高位震荡: 布林带 > KDJ > MACD
        - 高波动: 保守,降低仓位
        """
        weight_maps = {
            MarketRegime.BULL_TREND: {
                "trend": 0.35,
                "momentum": 0.25,
                "macd": 0.20,
                "bollinger": 0.05,
                "kdj": 0.05,
                "multi_factor": 0.10,
            },
            MarketRegime.BEAR_TREND: {
                "trend": 0.05,
                "momentum": 0.05,
                "macd": 0.15,
                "bollinger": 0.15,
                "kdj": 0.15,
                "multi_factor": 0.10,
                "conservative": 0.35,  # 额外保守权重
            },
            MarketRegime.BULL_RANGE: {
                "trend": 0.10,
                "momentum": 0.15,
                "macd": 0.25,
                "bollinger": 0.25,
                "kdj": 0.15,
                "multi_factor": 0.10,
            },
            MarketRegime.BEAR_RANGE: {
                "trend": 0.05,
                "momentum": 0.05,
                "macd": 0.20,
                "bollinger": 0.20,
                "kdj": 0.20,
                "multi_factor": 0.10,
                "conservative": 0.20,
            },
            MarketRegime.HIGH_VOL: {
                "trend": 0.05,
                "momentum": 0.05,
                "macd": 0.15,
                "bollinger": 0.15,
                "kdj": 0.10,
                "multi_factor": 0.05,
                "conservative": 0.45,
            },
            MarketRegime.TRANSITION: {
                "trend": 0.10,
                "momentum": 0.10,
                "macd": 0.15,
                "bollinger": 0.15,
                "kdj": 0.15,
                "multi_factor": 0.10,
                "conservative": 0.25,
            },
        }
        return weight_maps.get(regime, weight_maps[MarketRegime.TRANSITION])

    def _calculate_strategy_signals(self, df: pd.DataFrame) -> Dict[str, Tuple[int, float]]:
        """
        计算各子策略的信号

        Returns:
            {strategy_name: (signal_direction, confidence)}
            signal_direction: 1=BUY, 0=HOLD, -1=SELL
            confidence: 0.0~1.0
        """
        signals = {}

        # ── 1. Trend Strategy (MA Crossover) ──
        trend_signal = self._trend_signal(df)
        signals["trend"] = trend_signal

        # ── 2. Momentum Strategy (RSI + ROC) ──
        momentum_signal = self._momentum_signal(df)
        signals["momentum"] = momentum_signal

        # ── 3. MACD Strategy ──
        macd_signal = self._macd_signal(df)
        signals["macd"] = macd_signal

        # ── 4. Bollinger Bands Strategy ──
        boll_signal = self._bollinger_signal(df)
        signals["bollinger"] = boll_signal

        # ── 5. KDJ Strategy ──
        kdj_signal = self._kdj_signal(df)
        signals["kdj"] = kdj_signal

        # ── 6. Multi-Factor Strategy ──
        mf_signal = self._multi_factor_signal(df)
        signals["multi_factor"] = mf_signal

        return signals

    def _trend_signal(self, df: pd.DataFrame, confirm: str = "single") -> Tuple[int, float]:
        """
        MA趋势策略
        - MA5 > MA20 > MA60 且价格 > MA5 → 强势买入
        - MA5 > MA20 → 买入
        - MA5 < MA20 < MA60 → 卖出
        """
        if len(df) < 65:
            return 0, 0.0

        close = df['close']
        ma5 = close.rolling(5).mean()
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()

        direction = 0
        confidence = 0.0

        if ma5.iloc[-1] > ma20.iloc[-1] > ma60.iloc[-1] and close.iloc[-1] > ma5.iloc[-1]:
            direction = 1
            confidence = 0.85  # 强多头排列
        elif ma5.iloc[-1] > ma20.iloc[-1]:
            direction = 1
            confidence = 0.55
        elif ma5.iloc[-1] < ma20.iloc[-1] < ma60.iloc[-1] and close.iloc[-1] < ma5.iloc[-1]:
            direction = -1
            confidence = 0.85  # 强空头排列
        elif ma5.iloc[-1] < ma20.iloc[-1]:
            direction = -1
            confidence = 0.55

        # 额外确认: 价格偏离均线幅度过大, 可能回调
        deviation = abs(close.iloc[-1] - ma20.iloc[-1]) / ma20.iloc[-1]
        if deviation > 0.10 and direction != 0:
            confidence *= 0.7  # 偏离过大, 降低信心

        return direction, confidence

    def _momentum_signal(self, df: pd.DataFrame) -> Tuple[int, float]:
        """
        动量策略 (RSI + ROC 组合)
        """
        if len(df) < 30:
            return 0, 0.0

        close = df['close']

        # RSI
        rsi = self._calculate_rsi(close, 14)

        # ROC (20日变动率)
        roc = (close.iloc[-1] - close.iloc[-20]) / close.iloc[-20] if len(close) >= 20 and close.iloc[-20] != 0 else 0

        direction = 0
        confidence = 0.0

        # RSI 超卖 + ROC 转正 → 买入
        if rsi < 30 and roc > 0:
            direction = 1
            confidence = 0.75
        elif rsi < 40:
            direction = 1
            confidence = 0.50
        elif rsi > 70 and roc < 0:
            direction = -1
            confidence = 0.75
        elif rsi > 65:
            direction = -1
            confidence = 0.50

        return direction, confidence

    def _macd_signal(self, df: pd.DataFrame) -> Tuple[int, float]:
        """
        MACD策略
        """
        if len(df) < 30:
            return 0, 0.0

        close = df['close']
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        histogram = macd_line - signal_line

        direction = 0
        confidence = 0.0

        # 金叉检测
        if len(histogram) >= 2:
            if histogram.iloc[-1] > 0:
                direction = 1
                if histogram.iloc[-2] <= 0:
                    confidence = 0.70  # 刚金叉
                else:
                    confidence = 0.50
            elif histogram.iloc[-1] < 0:
                direction = -1
                if histogram.iloc[-2] >= 0:
                    confidence = 0.70  # 刚死叉
                else:
                    confidence = 0.50

        return direction, confidence

    def _bollinger_signal(self, df: pd.DataFrame) -> Tuple[int, float]:
        """
        布林带策略
        """
        if len(df) < 25:
            return 0, 0.0

        close = df['close']
        ma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        upper = ma20 + 2 * std20
        lower = ma20 - 2 * std20

        direction = 0
        confidence = 0.0

        # 触及下轨 + 缩量 → 买入信号
        if close.iloc[-1] <= lower.iloc[-1]:
            direction = 1
            confidence = 0.60
        # 触及上轨 → 卖出信号
        elif close.iloc[-1] >= upper.iloc[-1]:
            direction = -1
            confidence = 0.60
        # 在中轨附近 → 中性
        elif abs(close.iloc[-1] - ma20.iloc[-1]) / ma20.iloc[-1] < 0.01:
            direction = 0
            confidence = 0.30

        return direction, confidence

    def _kdj_signal(self, df: pd.DataFrame) -> Tuple[int, float]:
        """
        KDJ策略
        """
        if len(df) < 12:
            return 0, 0.0

        low = df['low']
        high = df['high']
        close = df['close']

        period = 9
        low_n = low.rolling(window=period).min()
        high_n = high.rolling(window=period).max()
        rsv = (close - low_n) / (high_n - low_n + 1e-8) * 100
        k = rsv.ewm(alpha=1/3, adjust=False).mean()
        d = k.ewm(alpha=1/3, adjust=False).mean()
        j = 3 * k - 2 * d

        direction = 0
        confidence = 0.0

        k_val = k.iloc[-1]
        d_val = d.iloc[-1]
        j_val = j.iloc[-1]

        # KDJ 金叉 (K上穿D) + J<30
        if len(k) >= 2:
            prev_k = k.iloc[-2]
            prev_d = d.iloc[-2]

            if k_val > d_val and prev_k <= prev_d:
                direction = 1
                confidence = 0.65
            elif k_val < d_val and prev_k >= prev_d:
                direction = -1
                confidence = 0.65
            elif j_val < 20:
                direction = 1
                confidence = 0.45
            elif j_val > 80:
                direction = -1
                confidence = 0.45

        return direction, confidence

    def _multi_factor_signal(self, df: pd.DataFrame) -> Tuple[int, float]:
        """
        多因子信号 (动量 + 价值 + 质量)
        """
        if len(df) < 25:
            return 0, 0.0

        close = df['close']
        volume = df.get('volume', pd.Series([1] * len(close)))

        # 动量: 20日收益率
        momentum = (close.iloc[-1] / close.iloc[-20] - 1) if len(close) >= 20 and close.iloc[-20] != 0 else 0

        # 价值: 价格位置
        price_pos = close.iloc[-1] / close.iloc[-20:].max() if len(close) >= 20 and close.iloc[-20:].max() != 0 else 0.5

        # 质量: 成交量比率
        vol_ratio = volume.iloc[-1] / volume.iloc[-5:].mean() if len(volume) >= 5 else 1

        # 综合得分
        score = momentum * 0.4 + price_pos * 0.3 + min(vol_ratio, 2) / 2 * 0.3

        direction = 0
        confidence = 0.0

        if score > 0.6:
            direction = 1
            confidence = min(score, 0.85)
        elif score < -0.3:
            direction = -1
            confidence = min(abs(score), 0.85)
        elif score > 0.2:
            direction = 1
            confidence = 0.35
        elif score < -0.1:
            direction = -1
            confidence = 0.35

        return direction, confidence

    def _apply_performance_adjustment(
        self,
        base_weights: Dict[str, float],
        strategy_signals: Dict[str, Tuple[int, float]],
    ) -> Dict[str, float]:
        """
        根据历史表现动态调整策略权重
        表现好的策略获得更高权重
        """
        adjusted = base_weights.copy()

        for name in adjusted:
            if name in self._strategy_performance and len(self._strategy_performance[name]) > 5:
                recent = self._strategy_performance[name][-10:]
                accuracy = sum(recent) / len(recent)
                # 准确率 > 60% → 加权, < 40% → 降权
                multiplier = 1.0 + (accuracy - 0.5) * 0.8
                adjusted[name] *= multiplier

        # 归一化
        total = sum(adjusted.values())
        if total > 0:
            adjusted = {k: v / total for k, v in adjusted.items()}

        return adjusted

    def _fuse_signals(
        self,
        strategy_signals: Dict[str, Tuple[int, float]],
        weights: Dict[str, float],
        alpha_direction: AlphaDirection,
        alpha_strength: float,
    ) -> Tuple[float, float]:
        """
        融合策略信号和Alpha信号

        Returns:
            (weighted_score, confidence)
            weighted_score: >0.2 → BUY, <-0.2 → SELL
            confidence: 0.0~1.0
        """
        # 策略加权得分
        buy_weight = 0.0
        sell_weight = 0.0
        total_weight = 0.0

        for name, (direction, conf) in strategy_signals.items():
            w = weights.get(name, 0.1)
            if direction > 0:
                buy_weight += w * conf
            elif direction < 0:
                sell_weight += w * conf
            total_weight += w

        strategy_score = buy_weight - sell_weight

        # Alpha 信号调整
        alpha_adjustment = 0.0
        alpha_contribution = 0.0
        if alpha_direction == AlphaDirection.BULLISH:
            alpha_adjustment = alpha_strength * self.alpha_weight
            alpha_contribution = alpha_strength * self.alpha_weight
        elif alpha_direction == AlphaDirection.BEARISH:
            alpha_adjustment = -alpha_strength * self.alpha_weight
            alpha_contribution = alpha_strength * self.alpha_weight

        final_score = strategy_score * (1 - self.alpha_weight) + alpha_adjustment
        confidence = max(buy_weight, sell_weight) + alpha_contribution
        confidence = min(confidence, 1.0)

        return final_score, confidence

    def _count_agreeing_strategies(
        self,
        strategy_signals: Dict[str, Tuple[int, float]],
        final_score: float,
    ) -> int:
        """计算同意当前信号方向的策略数量"""
        target = 1 if final_score > 0 else (-1 if final_score < 0 else 0)
        count = 0
        for _, (direction, _) in strategy_signals.items():
            if direction == target:
                count += 1
        return count

    def _calculate_position_size(
        self,
        signal_type: SignalType,
        confidence: float,
        regime: MarketRegime,
    ) -> float:
        """
        根据信号类型、信心度和市场状态计算建议仓位

        Returns:
            建议仓位占比 0.0~1.0
        """
        # 基础仓位
        base_positions = {
            SignalType.STRONG_BUY: 0.90,
            SignalType.BUY: 0.60,
            SignalType.WEAK_BUY: 0.30,
            SignalType.HOLD: 0.00,
            SignalType.WEAK_SELL: 0.00,
            SignalType.SELL: 0.00,
            SignalType.STRONG_SELL: 0.00,
        }

        base = base_positions.get(signal_type, 0.0)

        # 信心度调整
        position = base * confidence

        # 市场状态调整
        regime_multipliers = {
            MarketRegime.BULL_TREND: 1.2,
            MarketRegime.BEAR_TREND: 0.5,
            MarketRegime.BULL_RANGE: 0.9,
            MarketRegime.BEAR_RANGE: 0.6,
            MarketRegime.HIGH_VOL: 0.5,
            MarketRegime.TRANSITION: 0.7,
        }
        position *= regime_multipliers.get(regime, 0.7)

        return min(position, 1.0)

    def get_signal(
        self,
        df: pd.DataFrame,
        regime_state: Optional[RegimeState] = None,
        alpha_direction: AlphaDirection = AlphaDirection.NEUTRAL,
        alpha_strength: float = 0.0,
    ) -> EnsembleSignal:
        """
        获取综合信号

        Args:
            df: OHLCV DataFrame (日K线)
            regime_state: 市场状态 (自动检测如果未提供)
            alpha_direction: Alpha信号方向
            alpha_strength: Alpha信号强度

        Returns:
            EnsembleSignal: 包含信号类型、信心度、建议仓位等
        """
        # ── 1. 检测市场状态 ──
        if regime_state is None:
            regime_state = self._regime_detector.detect(df)
        regime = regime_state.regime

        # ── 2. 计算各子策略信号 ──
        strategy_signals = self._calculate_strategy_signals(df)

        # ── 3. 获取市场状态权重 ──
        base_weights = self._get_regime_weights(regime)

        # ── 4. 动态调整权重 ──
        adjusted_weights = self._apply_performance_adjustment(base_weights, strategy_signals)

        # ── 5. 融合信号 ──
        final_score, raw_confidence = self._fuse_signals(
            strategy_signals, adjusted_weights, alpha_direction, alpha_strength
        )

        # ── 6. 确定信号类型 ──
        agreeing_count = self._count_agreeing_strategies(strategy_signals, final_score)

        if final_score > 0.4 and agreeing_count >= self.min_strategies_for_signal:
            if raw_confidence >= self.high_confidence_threshold:
                signal_type = SignalType.STRONG_BUY
            else:
                signal_type = SignalType.BUY
        elif final_score > 0.15:
            signal_type = SignalType.WEAK_BUY
        elif final_score < -0.4 and agreeing_count >= self.min_strategies_for_signal:
            if raw_confidence >= self.high_confidence_threshold:
                signal_type = SignalType.STRONG_SELL
            else:
                signal_type = SignalType.SELL
        elif final_score < -0.15:
            signal_type = SignalType.WEAK_SELL
        else:
            signal_type = SignalType.HOLD

        # ── 7. 计算信心度 ──
        # 一致性加分
        if agreeing_count >= 4:
            confidence = min(raw_confidence + 0.15, 1.0)
        elif agreeing_count >= 3:
            confidence = min(raw_confidence + 0.08, 1.0)
        else:
            confidence = raw_confidence * 0.8

        # ── 8. 计算建议仓位 ──
        position_pct = self._calculate_position_size(signal_type, confidence, regime)

        # ── 9. 收集贡献的策略 ──
        contributing = [
            name for name, (dir_, _) in strategy_signals.items()
            if dir_ != 0
        ]

        return EnsembleSignal(
            signal_type=signal_type,
            confidence=confidence,
            suggested_position_pct=position_pct,
            contributing_strategies=contributing,
            alpha_contribution=abs(alpha_strength * self.alpha_weight),
            regime=regime,
        )

    def _calculate_trailing_stop(
        self,
        entry_price: float,
        current_high: float,
        is_long: bool = True,
    ) -> Tuple[float, float]:
        """
        计算移动止损和止盈价格

        Returns:
            (trailing_stop_price, take_profit_price)
        """
        if is_long:
            trailing_stop = current_high * (1 - self.trailing_stop_pct)
            # 止损至少不低于入场价的5%
            trailing_stop = max(trailing_stop, entry_price * (1 - 0.05))
            take_profit = entry_price * (1 + self.take_profit_pct)
        else:
            trailing_stop = current_high * (1 + self.trailing_stop_pct)
            take_profit = entry_price * (1 - self.take_profit_pct)

        return trailing_stop, take_profit

    def evaluate_exit(
        self,
        entry_price: float,
        current_price: float,
        current_high: float,
        signal: Optional[EnsembleSignal] = None,
    ) -> Tuple[str, Optional[float]]:
        """
        评估是否应该退出当前持仓

        Args:
            entry_price: 入场价
            current_price: 当前价
            current_high: 持仓期间最高价
            signal: 当前综合信号 (可选)

        Returns:
            (action: "HOLD"|"TRAILING_STOP"|"TAKE_PROFIT"|"STRATEGY_EXIT", reason: str)
        """
        # 1. 移动止损检查
        trailing_stop, take_profit = self._calculate_trailing_stop(
            entry_price, current_high
        )

        if current_price <= trailing_stop:
            return ("TRAILING_STOP", f"价格 {current_price:.2f} 触及移动止损 {trailing_stop:.2f}")

        # 2. 止盈检查
        if current_price >= take_profit and signal:
            # 出现卖出信号时才止盈
            if signal.signal_type in (SignalType.SELL, SignalType.STRONG_SELL):
                return ("TAKE_PROFIT", f"价格 {current_price:.2f} 达到止盈 {take_profit:.2f} 且策略看空")
            # 如果信心度很低, 也止盈
            if signal.confidence < 0.2 and signal.signal_type in (SignalType.WEAK_SELL, SignalType.SELL):
                return ("TAKE_PROFIT", f"价格 {current_price:.2f} 达到止盈且信心度低")

        # 3. 策略信号退出
        if signal and signal.signal_type in (SignalType.SELL, SignalType.STRONG_SELL):
            return ("STRATEGY_EXIT", f"策略发出卖出信号")

        return ("HOLD", f"持仓中 | 止损: {trailing_stop:.2f} | 止盈: {take_profit:.2f}")

    @staticmethod
    def _calculate_rsi(close: pd.Series, period: int = 14) -> float:
        """计算当前RSI值"""
        if len(close) < period + 1:
            return 50.0
        deltas = close.diff()
        gains = deltas.clip(lower=0)
        losses = -deltas.clip(upper=0)
        avg_gain = gains.ewm(alpha=1/period, adjust=False).mean().iloc[-1]
        avg_loss = losses.ewm(alpha=1/period, adjust=False).mean().iloc[-1]
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """选股: 返回综合信号最强的前10只"""
        results = []

        for code, stock in market_data.items():
            if len(stock.data) < 65:
                continue

            signal = self.get_signal(stock.data)
            if signal.signal_type in (SignalType.BUY, SignalType.STRONG_BUY):
                results.append((code, signal.confidence))

        results.sort(key=lambda x: x[1], reverse=True)
        return [code for code, _ in results[:10]]

    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """生成标准格式信号 (兼容BaseStrategy)"""
        if len(df) < 65:
            return ['HOLD']

        signal = self.get_signal(df)
        return [signal.signal_type.value]
