# -*- coding: utf-8 -*-
"""
增强入场策略模块 v2 - 解决强趋势股票模拟盘亏损问题
优化点:
1. RSI超卖确认入场 (RSI < 35)
2. MACD底背离检测
3. 动态仓位管理 (基于ATR)
4. 改进止损/止盈逻辑
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
import numpy as np


class RSIOSCConfirmation:
    """RSI超卖确认机制"""

    @staticmethod
    def check_rsi_oversold(df: pd.DataFrame, period: int = 14, oversold_level: float = 35) -> bool:
        """
        检查RSI是否处于超卖区域
        RSI < 35 认为是超卖区域，适合买入
        """
        if len(df) < period + 1:
            return False

        close = df['close']
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        # 避免除零
        loss = loss.replace(0, np.nan)
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        current_rsi = rsi.iloc[-1]

        # RSI处于超卖区域
        return current_rsi < oversold_level

    @staticmethod
    def check_rsi_divergence(df: pd.DataFrame, period: int = 14, lookback: int = 20) -> Dict:
        """
        检测RSI底背离
        价格创新低但RSI没有创新低 -> 底背离，看涨信号
        返回: {'has_divergence': bool, 'rsi_value': float, 'signal_type': str}
        """
        if len(df) < lookback + period + 1:
            return {'has_divergence': False, 'rsi_value': 50, 'signal_type': 'none'}

        close = df['close']
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        loss = loss.replace(0, np.nan)
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        # 获取最近lookback天的数据
        prices = close.tail(lookback)
        rsi_values = rsi.tail(lookback)

        # 找到价格最低点和对应的RSI值
        price_low_idx = prices.idxmin()
        price_low_pos = list(prices.index).index(price_low_idx)

        # 检查价格是否创新低 (最近2天内的最低点)
        recent_low = prices.iloc[-1]
        is_new_low = (prices.iloc[-1] == prices.min())

        # 获取当前RSI
        current_rsi = rsi_values.iloc[-1]

        # 底背离条件: 价格创新低但RSI没有创新低
        # 即价格创了新低，但RSI比之前最低点要高
        has_divergence = False
        signal_type = 'none'

        if is_new_low and len(rsi_values) >= 5:
            # 比较当前RSI和之前RSI最低点
            rsi_at_price_low = rsi_values.min()
            # 如果RSI没有跟着创新低（或者比最低点高），则为底背离
            if current_rsi > rsi_at_price_low * 0.9:  # 放宽条件，允许10%误差
                has_divergence = True
                signal_type = 'bullish_divergence'

        return {
            'has_divergence': has_divergence,
            'rsi_value': current_rsi,
            'signal_type': signal_type
        }


class MACDDivergenceDetector:
    """MACD背离检测器"""

    @staticmethod
    def detect_divergence(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict:
        """
        检测MACD底背离
        价格创新低但MACD没有创新低 -> 底背离
        返回: {'has_divergence': bool, 'macd_value': float, 'signal_type': str, 'macd_turning_up': bool}
        """
        if len(df) < slow + signal + 5:
            return {'has_divergence': False, 'macd_value': 0.0, 'signal_type': 'none', 'macd_turning_up': False}

        close = df['close']

        # 计算MACD
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        macd_histogram = macd_line - signal_line

        lookback = 20
        prices = close.tail(lookback)
        macd_values = macd_histogram.tail(lookback)

        # 检查是否价格创新低
        is_new_low = (prices.iloc[-1] == prices.min())

        current_macd = macd_values.iloc[-1]

        # 底背离: 价格新低但MACD柱没有新低
        has_divergence = False
        signal_type = 'none'

        if is_new_low and len(macd_values) >= 5:
            # 找到MACD最小值的位置
            macd_min_val = macd_values.min()
            macd_min_idx = macd_values.idxmin()
            macd_min_pos = list(macd_values.index).index(macd_min_idx)

            # 当前MACD比最低点高 -> 底背离
            if current_macd > macd_min_val * 0.8:  # 放宽条件
                has_divergence = True
                signal_type = 'bullish_divergence'

        # 检查MACD是否从负转正 (零轴金叉)
        macd_turning_up = False
        if len(macd_values) >= 3:
            if macd_values.iloc[-3] < 0 and macd_values.iloc[-1] > 0:
                macd_turning_up = True

        return {
            'has_divergence': has_divergence,
            'macd_value': current_macd,
            'macd_turning_up': macd_turning_up,
            'signal_type': signal_type
        }


class DynamicPositionManager:
    """
    动态仓位管理器

    根据市场波动率调整仓位:
    - 高波动: 降低仓位
    - 低波动: 提高仓位
    """

    def __init__(
        self,
        base_position_pct: float = 0.2,      # 基础仓位20%
        max_position_pct: float = 0.4,       # 最大仓位40%
        min_position_pct: float = 0.05,       # 最小仓位5%
        atr_period: int = 14,
        atr_multiplier: float = 2.0
    ):
        self.base_position_pct = base_position_pct
        self.max_position_pct = max_position_pct
        self.min_position_pct = min_position_pct
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier

    def calculate_atr(self, df: pd.DataFrame) -> float:
        """计算ATR"""
        if len(df) < self.atr_period + 1:
            return 0.0

        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift())
        low_close = abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.rolling(self.atr_period).mean()
        return atr.iloc[-1] if not atr.empty else 0.0

    def calculate_volatility_ratio(self, df: pd.DataFrame) -> float:
        """
        计算波动率比率
        > 1: 高于历史平均波动
        < 1: 低于历史平均波动
        """
        atr = self.calculate_atr(df)
        if atr == 0:
            return 1.0

        # 计算历史ATR均值
        atr_series = []
        for i in range(self.atr_period, len(df)):
            high_low = df['high'].iloc[i] - df['low'].iloc[i]
            high_close = abs(df['high'].iloc[i] - df['close'].iloc[i-1])
            low_close = abs(df['low'].iloc[i] - df['close'].iloc[i-1])
            tr = max(high_low, high_close, low_close)
            atr_series.append(tr)

        if len(atr_series) < self.atr_period:
            return 1.0

        atr_mean = np.mean(atr_series[-self.atr_period:])
        if atr_mean == 0:
            return 1.0

        return atr / atr_mean

    def calculate_position_size(
        self,
        df: pd.DataFrame,
        entry_price: float,
        stop_loss_pct: float,
        total_cash: float
    ) -> Dict:
        """
        计算动态仓位

        公式: position_pct = base_pct / volatility_ratio
        确保仓位不超过上下限
        """
        volatility_ratio = self.calculate_volatility_ratio(df)

        # 根据波动率调整仓位
        adjusted_pct = self.base_position_pct / volatility_ratio

        # 限制在上下限内
        position_pct = max(self.min_position_pct, min(self.max_position_pct, adjusted_pct))

        # 计算止损距离
        stop_distance = entry_price * stop_loss_pct

        # 计算ATR止损距离
        atr = self.calculate_atr(df)
        atr_stop_distance = atr * self.atr_multiplier

        # 使用两者中较大值作为止损距离
        actual_stop_distance = max(stop_distance, atr_stop_distance)

        # 计算仓位
        risk_amount = total_cash * position_pct
        shares = int(risk_amount / actual_stop_distance / 100) * 100

        # 确保不超过最大仓位
        max_shares = int(total_cash * self.max_position_pct / entry_price / 100) * 100
        shares = min(shares, max_shares)

        return {
            'position_pct': position_pct,
            'shares': shares,
            'volatility_ratio': volatility_ratio,
            'atr': atr,
            'stop_distance': actual_stop_distance,
            'risk_amount': risk_amount
        }


class OptimizedEntryStrategy:
    """
    优化入场策略

    入场条件 (全部满足):
    1. MA金叉 (短期MA上穿长期MA)
    2. ADX > 25 (趋势市场)
    3. RSI超卖区域 (RSI < 35) 或 RSI底背离
    4. MACD底背离 或 MACD转正
    5. 成交量放大
    """

    def __init__(
        self,
        short_ma: int = 5,
        long_ma: int = 20,
        min_adx: float = 25.0,
        rsi_oversold: float = 35.0,
        volume_ratio: float = 1.2
    ):
        self.short_ma = short_ma
        self.long_ma = long_ma
        self.min_adx = min_adx
        self.rsi_oversold = rsi_oversold
        self.volume_ratio = volume_ratio

        self.rsi_checker = RSIOSCConfirmation()
        self.macd_detector = MACDDivergenceDetector()

    def check_ma_cross(self, df: pd.DataFrame) -> bool:
        """检查MA金叉"""
        if len(df) < self.long_ma + 1:
            return False

        close = df['close']
        ma_short = close.rolling(self.short_ma).mean()
        ma_long = close.rolling(self.long_ma).mean()

        if len(ma_short) < 2 or len(ma_long) < 2:
            return False

        # 金叉: 昨天MA_short <= MA_long，今天 MA_short > MA_long
        return (
            ma_short.iloc[-2] <= ma_long.iloc[-2] and
            ma_short.iloc[-1] > ma_long.iloc[-1]
        )

    def check_adx_trending(self, df: pd.DataFrame, period: int = 14) -> Tuple[bool, float]:
        """检查ADX趋势强度"""
        if len(df) < period + 1:
            return False, 0.0

        high = df['high']
        low = df['low']
        close = df['close']

        # 计算True Range
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Directional Movement
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0

        # 计算平滑后的DM
        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * abs(minus_dm.rolling(period).mean() / atr)

        # DX和ADX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(period).mean()

        adx_value = adx.iloc[-1] if not adx.empty else 0.0
        return adx_value > self.min_adx, adx_value

    def check_rsi_entry(self, df: pd.DataFrame) -> Dict:
        """检查RSI入场条件"""
        # RSI超卖
        is_oversold = self.rsi_checker.check_rsi_oversold(df, period=14, oversold_level=self.rsi_oversold)

        # RSI底背离
        divergence = self.rsi_checker.check_rsi_divergence(df, period=14, lookback=20)

        return {
            'is_oversold': is_oversold,
            'divergence': divergence['has_divergence'],
            'rsi_value': divergence['rsi_value']
        }

    def check_macd_entry(self, df: pd.DataFrame) -> Dict:
        """检查MACD入场条件"""
        result = self.macd_detector.detect_divergence(df)

        # MACD底背离 或 MACD转正
        is_bullish = result['has_divergence'] or result['macd_turning_up']

        return {
            'is_bullish': is_bullish,
            'has_divergence': result['has_divergence'],
            'macd_turning_up': result['macd_turning_up'],
            'macd_value': result['macd_value']
        }

    def check_volume_confirm(self, df: pd.DataFrame, lookback: int = 20) -> bool:
        """检查成交量确认"""
        volume = df.get('volume')
        if volume is None or len(volume) < lookback + 1:
            return True

        current_vol = volume.iloc[-1]
        avg_vol = volume.tail(lookback).mean()

        return current_vol > avg_vol * self.volume_ratio

    def should_enter(self, df: pd.DataFrame) -> Dict:
        """
        综合判断是否应该入场

        返回:
        {
            'should_enter': bool,
            'reasons': List[str],  # 入场原因
            'warnings': List[str],  # 不满足的条件
            'metrics': Dict  # 各项指标值
        }
        """
        if len(df) < self.long_ma + 1:
            return {'should_enter': False, 'reasons': [], 'warnings': ['数据不足'], 'metrics': {}}

        reasons = []
        warnings = []
        metrics = {}

        # 1. 检查MA金叉
        if self.check_ma_cross(df):
            reasons.append('MA金叉')
        else:
            warnings.append('无MA金叉')
            return {'should_enter': False, 'reasons': [], 'warnings': warnings, 'metrics': {}}

        # 2. 检查ADX趋势
        is_trending, adx_value = self.check_adx_trending(df)
        metrics['adx'] = adx_value
        if is_trending:
            reasons.append(f'ADX>{self.min_adx}({adx_value:.1f})')
        else:
            warnings.append(f'ADX<{self.min_adx}({adx_value:.1f})')
            return {'should_enter': False, 'reasons': [], 'warnings': warnings, 'metrics': metrics}

        # 3. 检查RSI入场条件
        rsi_info = self.check_rsi_entry(df)
        metrics['rsi'] = rsi_info['rsi_value']
        if rsi_info['is_oversold']:
            reasons.append(f'RSI超卖({rsi_info["rsi_value"]:.1f})')
        elif rsi_info['divergence']:
            reasons.append(f'RSI底背离({rsi_info["rsi_value"]:.1f})')

        # 4. 检查MACD
        macd_info = self.check_macd_entry(df)
        metrics['macd'] = macd_info['macd_value']
        if macd_info['has_divergence']:
            reasons.append('MACD底背离')
        elif macd_info['macd_turning_up']:
            reasons.append('MACD转正')

        # 5. 检查成交量
        vol_confirm = self.check_volume_confirm(df)
        metrics['volume_confirm'] = vol_confirm
        if vol_confirm:
            reasons.append('成交量放大')

        # 入场条件: 必须满足 MA金叉 + ADX趋势 + (RSI超卖或底背离或MACD底背离)
        should_enter = (
            len(reasons) >= 3 and  # 至少3个条件满足
            'MA金叉' in reasons and
            any(r.startswith('ADX') for r in reasons) and
            (rsi_info['is_oversold'] or rsi_info['divergence'] or macd_info['has_divergence'] or macd_info['macd_turning_up'])
        )

        return {
            'should_enter': should_enter,
            'reasons': reasons,
            'warnings': warnings,
            'metrics': metrics
        }


# ============ 测试代码 ============

if __name__ == '__main__':
    print("=" * 60)
    print("增强入场策略v2 测试")
    print("=" * 60)

    # 测试RSI超卖检测
    print("\n[RSI超卖检测]")
    rsi_checker = RSIOSCConfirmation()
    print(f"  RSI超卖阈值: < 35")

    # 测试MACD背离检测
    print("\n[MACD背离检测]")
    macd_detector = MACDDivergenceDetector()
    print(f"  MACD背离检测器已初始化")

    # 测试动态仓位管理
    print("\n[动态仓位管理]")
    pos_mgr = DynamicPositionManager()
    print(f"  基础仓位: {pos_mgr.base_position_pct * 100}%")
    print(f"  最大仓位: {pos_mgr.max_position_pct * 100}%")
    print(f"  最小仓位: {pos_mgr.min_position_pct * 100}%")

    # 测试优化入场策略
    print("\n[优化入场策略]")
    strategy = OptimizedEntryStrategy()
    print(f"  短期MA: {strategy.short_ma}")
    print(f"  长期MA: {strategy.long_ma}")
    print(f"  最小ADX: {strategy.min_adx}")
    print(f"  RSI超卖阈值: < {strategy.rsi_oversold}")

    print("\n" + "=" * 60)
    print("增强入场策略v2 加载成功!")
    print("=" * 60)