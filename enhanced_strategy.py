"""
增强策略模块 - 优化入场信号 + 市场环境过滤
解决当前策略亏损问题：
1. 入场信号假突破 - 增加MACD/成交量/RSI确认
2. 止损过宽 - 止损5%，止盈8%
3. 市场环境不匹配 - 增加趋势/震荡过滤
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
import numpy as np
from strategy_framework import BaseStrategy, StockData


@dataclass
class MarketEnvironment:
    """市场环境分类"""
    trend_strength: float      # ADX趋势强度 (0-100)
    is_trending: bool          # 是否趋势市场
    is_ranging: bool           # 是否震荡市场
    bb_position: float         # 布林带位置 (0-1, 0.5为中心)
    volatility: float          # 波动率


class MarketEnvironmentClassifier:
    """市场环境分类器 - 判断趋势/震荡"""

    def __init__(self, adx_period: int = 14, bb_period: int = 20):
        self.adx_period = adx_period
        self.bb_period = bb_period

    def classify(self, df: pd.DataFrame) -> MarketEnvironment:
        """
        分类市场环境
        返回: MarketEnvironment
        """
        # 计算ADX趋势强度
        adx = self._calculate_adx(df)

        # 计算布林带位置
        bb_pos = self._calculate_bb_position(df)

        # 计算波动率
        volatility = self._calculate_volatility(df)

        # 判断趋势/震荡
        is_trending = adx > 25  # ADX>25认为是趋势市场
        is_ranging = adx < 20   # ADX<20认为是震荡市场

        return MarketEnvironment(
            trend_strength=adx,
            is_trending=is_trending,
            is_ranging=is_ranging,
            bb_position=bb_pos,
            volatility=volatility
        )

    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> float:
        """计算ADX趋势强度指标"""
        if len(df) < period + 1:
            return 0.0

        high = df['high']
        low = df['low']
        close = df['close']

        # 计算True Range
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # 计算Directional Movement
        plus_dm = high.diff()
        minus_dm = -low.diff()

        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0

        # 计算平滑后的DM
        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * abs(minus_dm.rolling(period).mean() / atr)

        # 计算DX和ADX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(period).mean()

        return adx.iloc[-1] if not adx.empty else 0.0

    def _calculate_bb_position(self, df: pd.DataFrame, period: int = 20) -> float:
        """计算布林带位置 (0-1之间)"""
        if len(df) < period:
            return 0.5

        close = df['close']
        middle = close.rolling(period).mean()
        std = close.rolling(period).std()
        upper = middle + 2 * std
        lower = middle - 2 * std

        # 位置 = (close - lower) / (upper - lower)
        bb_pos = (close - lower) / (upper - lower)
        return bb_pos.iloc[-1] if not bb_pos.empty else 0.5

    def _calculate_volatility(self, df: pd.DataFrame, period: int = 20) -> float:
        """计算波动率 (日收益率标准差年化)"""
        if len(df) < period + 1:
            return 0.0

        returns = df['close'].pct_change().dropna()
        volatility = returns.tail(period).std() * np.sqrt(252)
        return volatility if not np.isnan(volatility) else 0.0


class SignalConfirmation:
    """信号确认机制 - 减少假突破"""

    @staticmethod
    def check_macd_confirmation(df: pd.DataFrame, fast: int = 12, slow: int = 26) -> bool:
        """
        检查MACD确认 - MACD柱应在零轴上方
        减少在下跌趋势中的假金叉
        """
        if len(df) < slow + 2:
            return False

        close = df['close']
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        macd_histogram = macd_line - signal_line

        # MACD柱在零轴上方
        return macd_histogram.iloc[-1] > 0

    @staticmethod
    def check_volume_confirmation(df: pd.DataFrame, lookback: int = 20) -> bool:
        """
        检查成交量确认 - 突破时成交量应放大
        减少无量突破的假信号
        """
        if len(df) < lookback + 1:
            return False

        volume = df.get('volume')
        if volume is None:
            return True  # 无成交量数据，默认通过

        current_vol = volume.iloc[-1]
        avg_vol = volume.tail(lookback).mean()

        # 成交量应超过20日均量的1.2倍
        return current_vol > avg_vol * 1.2

    @staticmethod
    def check_rsi_filter(df: pd.DataFrame, period: int = 14) -> bool:
        """
        检查RSI过滤 - RSI不应在超买区域
        减少在超买区域的金叉假信号
        """
        if len(df) < period + 1:
            return True

        close = df['close']
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        current_rsi = rsi.iloc[-1]

        # RSI不应超过65 (超买区域)
        return current_rsi < 65

    @staticmethod
    def check_ma_alignment(df: pd.DataFrame, short_ma: int = 5, long_ma: int = 20) -> bool:
        """
        检查均线多头排列 - 短期MA应在长期MA上方
        确认上涨趋势健康
        """
        if len(df) < long_ma + 1:
            return False

        close = df['close']
        ma5 = close.rolling(short_ma).mean()
        ma20 = close.rolling(long_ma).mean()

        # 均线多头排列 (MA5 > MA20，且差距在扩大)
        return ma5.iloc[-1] > ma20.iloc[-1] and ma5.iloc[-1] > ma5.iloc[-2]


class EnhancedTrendStrategy(BaseStrategy):
    """
    增强型趋势跟踪策略

    优化点:
    1. 入场确认: MACD零轴上方 + 成交量放大 + RSI过滤
    2. 市场环境: ADX趋势判断，震荡市场减少交易
    3. 风险控制: 止损5%，止盈8%
    """

    def __init__(
        self,
        short_ma: int = 5,
        long_ma: int = 20,
        stop_loss_pct: float = 0.05,      # 止损5% (原7%)
        take_profit_pct: float = 0.08,    # 止盈8% (原15%)
        use_market_filter: bool = True,   # 是否使用市场环境过滤
        min_adx: float = 20.0            # 最小ADX阈值
    ):
        super().__init__(f"增强趋势(MA{short_ma}/{long_ma})")
        self.short_ma = short_ma
        self.long_ma = long_ma
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.use_market_filter = use_market_filter
        self.min_adx = min_adx

        self.market_classifier = MarketEnvironmentClassifier()
        self.confirmation = SignalConfirmation()

    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """选择符合条件的股票 - 增加市场环境过滤"""
        selected = []

        for code, stock in market_data.items():
            if len(stock.data) < self.long_ma + 1:
                continue

            df = stock.data

            # 市场环境过滤
            if self.use_market_filter:
                env = self.market_classifier.classify(df)
                # 震荡市场不入场
                if env.is_ranging:
                    continue

            # 检查所有确认条件
            if not self._passes_confirmations(df):
                continue

            # 检查均线金叉
            ma5 = df['close'].rolling(self.short_ma).mean()
            ma20 = df['close'].rolling(self.long_ma).mean()

            if len(ma5) < 2 or len(ma20) < 2:
                continue

            # 金叉: 昨天MA5<=MA20，今天MA5>MA20
            if ma5.iloc[-2] <= ma20.iloc[-2] and ma5.iloc[-1] > ma20.iloc[-1]:
                selected.append(code)

        return selected[:10]

    def _passes_confirmations(self, df: pd.DataFrame) -> bool:
        """检查所有入场确认条件"""
        # 1. MACD确认
        if not self.confirmation.check_macd_confirmation(df):
            return False

        # 2. 成交量确认
        if not self.confirmation.check_volume_confirmation(df):
            return False

        # 3. RSI过滤
        if not self.confirmation.check_rsi_filter(df):
            return False

        # 4. 均线多头排列
        if not self.confirmation.check_ma_alignment(df, self.short_ma, self.long_ma):
            return False

        return True

    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """
        生成交易信号 - 带确认机制
        - 金叉: MA5上穿MA20 + 所有确认条件
        - 死叉: MA5下穿MA20
        - 止损/止盈: 由外部风控模块处理
        """
        if len(df) < self.long_ma + 1:
            return ['HOLD']

        close = df['close']
        ma5 = close.rolling(self.short_ma).mean()
        ma20 = close.rolling(self.long_ma).mean()

        if len(ma5) < 2 or len(ma20) < 2:
            return ['HOLD']

        ma5_prev = ma5.iloc[-2]
        ma20_prev = ma20.iloc[-2]
        ma5_curr = ma5.iloc[-1]
        ma20_curr = ma20.iloc[-1]

        # 市场环境检查
        if self.use_market_filter:
            env = self.market_classifier.classify(df)
            if env.is_ranging:
                return ['HOLD']

        # 金叉确认
        if ma5_prev <= ma20_prev and ma5_curr > ma20_curr:
            # 再次确认所有条件
            if self._passes_confirmations(df):
                return ['BUY']

        # 死叉
        if ma5_prev >= ma20_prev and ma5_curr < ma20_curr:
            return ['SELL']

        return ['HOLD']


class ConservativeStrategy(BaseStrategy):
    """
    保守型策略 - 专门针对震荡市场

    特点:
    1. 只在明确趋势中使用 (ADX > 30)
    2. 需要多重确认
    3. 更严格的止损 (3%)
    4. 更合理的止盈 (6%)
    """

    def __init__(
        self,
        short_ma: int = 10,
        long_ma: int = 30,
        stop_loss_pct: float = 0.03,
        take_profit_pct: float = 0.06,
        min_adx: float = 30.0
    ):
        super().__init__(f"保守策略(MA{short_ma}/{long_ma})")
        self.short_ma = short_ma
        self.long_ma = long_ma
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.min_adx = min_adx

        self.market_classifier = MarketEnvironmentClassifier()
        self.confirmation = SignalConfirmation()

    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """只选择强趋势市场中的股票"""
        selected = []

        for code, stock in market_data.items():
            if len(stock.data) < self.long_ma + 1:
                continue

            df = stock.data
            env = self.market_classifier.classify(df)

            # 只在强趋势市场选股
            if env.trend_strength < self.min_adx:
                continue

            # 检查多重确认
            if not self._passes_all_confirmations(df):
                continue

            # 均线金叉
            ma10 = df['close'].rolling(self.short_ma).mean()
            ma30 = df['close'].rolling(self.long_ma).mean()

            if len(ma10) < 2 or len(ma30) < 2:
                continue

            if ma10.iloc[-2] <= ma30.iloc[-2] and ma10.iloc[-1] > ma30.iloc[-1]:
                selected.append(code)

        return selected[:10]

    def _passes_all_confirmations(self, df: pd.DataFrame) -> bool:
        """多重确认"""
        return (
            self.confirmation.check_macd_confirmation(df) and
            self.confirmation.check_volume_confirmation(df, lookback=20) and
            self.confirmation.check_rsi_filter(df, period=14) and
            self.confirmation.check_ma_alignment(df, self.short_ma, self.long_ma)
        )

    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """生成信号"""
        if len(df) < self.long_ma + 1:
            return ['HOLD']

        close = df['close']
        ma10 = close.rolling(self.short_ma).mean()
        ma30 = close.rolling(self.long_ma).mean()

        if len(ma10) < 2 or len(ma30) < 2:
            return ['HOLD']

        # 市场环境
        env = self.market_classifier.classify(df)
        if env.trend_strength < self.min_adx:
            return ['HOLD']

        ma10_prev = ma10.iloc[-2]
        ma30_prev = ma30.iloc[-2]
        ma10_curr = ma10.iloc[-1]
        ma30_curr = ma30.iloc[-1]

        # 金叉 + 确认
        if ma10_prev <= ma30_prev and ma10_curr > ma30_curr:
            if self._passes_all_confirmations(df):
                return ['BUY']

        # 死叉
        if ma10_prev >= ma30_prev and ma10_curr < ma30_curr:
            return ['SELL']

        return ['HOLD']


# ========== 优化后的风控参数 ==========

class OptimizedRiskManager:
    """
    优化后的风控管理器

    优化点:
    1. 止损从7%调整为5%
    2. 止盈从15%调整为8%
    3. 增加移动止损保护利润
    """

    def __init__(
        self,
        stop_loss_pct: float = 0.05,       # 止损5%
        take_profit_pct: float = 0.08,     # 止盈8%
        trailing_stop_pct: float = 0.03,    # 移动止损3%
        max_holding_days: int = 20         # 最大持仓天数
    ):
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.trailing_stop_pct = trailing_stop_pct
        self.max_holding_days = max_holding_days

        # 持仓跟踪
        self.entry_prices: Dict[str, float] = {}
        self.high_prices: Dict[str, float] = {}
        self.entry_dates: Dict[str, str] = {}

    def should_stop_loss(self, code: str, current_price: float) -> bool:
        """检查是否触发止损"""
        if code not in self.entry_prices:
            return False

        entry_price = self.entry_prices[code]
        stop_price = entry_price * (1 - self.stop_loss_pct)

        return current_price <= stop_price

    def should_take_profit(self, code: str, current_price: float) -> bool:
        """检查是否触发止盈"""
        if code not in self.entry_prices:
            return False

        entry_price = self.entry_prices[code]
        profit_price = entry_price * (1 + self.take_profit_pct)

        return current_price >= profit_price

    def should_trailing_stop(self, code: str, current_price: float) -> bool:
        """检查是否触发移动止损"""
        if code not in self.high_prices:
            return False

        high_price = self.high_prices[code]
        trailing_stop_price = high_price * (1 - self.trailing_stop_pct)

        return current_price <= trailing_stop_price

    def update_high_price(self, code: str, current_price: float):
        """更新最高价，用于移动止损"""
        if code not in self.high_prices:
            self.high_prices[code] = current_price
        else:
            self.high_prices[code] = max(self.high_prices[code], current_price)

    def should_max_holding(self, code: str, current_date: str) -> bool:
        """检查是否超过最大持仓天数"""
        if code not in self.entry_dates:
            return False

        entry_date = self.entry_dates[code]
        # 简化检查，实际应该用日期计算
        return current_date != entry_date  # 简单标记

    def record_entry(self, code: str, entry_price: float, entry_date: str):
        """记录入场信息"""
        self.entry_prices[code] = entry_price
        self.high_prices[code] = entry_price
        self.entry_dates[code] = entry_date

    def record_exit(self, code: str):
        """记录出场信息"""
        if code in self.entry_prices:
            del self.entry_prices[code]
        if code in self.high_prices:
            del self.high_prices[code]
        if code in self.entry_dates:
            del self.entry_dates[code]

    def get_stop_loss_price(self, code: str) -> float:
        """获取止损价格"""
        if code not in self.entry_prices:
            return 0.0
        return self.entry_prices[code] * (1 - self.stop_loss_pct)

    def get_take_profit_price(self, code: str) -> float:
        """获取止盈价格"""
        if code not in self.entry_prices:
            return 0.0
        return self.entry_prices[code] * (1 + self.take_profit_pct)


# ========== 策略对比工具 ==========

def compare_strategies(
    original_result: Dict,
    optimized_result: Dict
) -> Dict:
    """对比原策略和优化策略的效果"""

    comparison = {
        'total_return': {
            'original': original_result.get('total_return', 0),
            'optimized': optimized_result.get('total_return', 0),
            'improvement': optimized_result.get('total_return', 0) - original_result.get('total_return', 0)
        },
        'max_drawdown': {
            'original': original_result.get('max_drawdown', 0),
            'optimized': optimized_result.get('max_drawdown', 0),
            'improvement': original_result.get('max_drawdown', 0) - optimized_result.get('max_drawdown', 0)
        },
        'win_rate': {
            'original': original_result.get('win_rate', 0),
            'optimized': optimized_result.get('win_rate', 0),
            'improvement': optimized_result.get('win_rate', 0) - original_result.get('win_rate', 0)
        },
        'trade_count': {
            'original': original_result.get('trade_count', 0),
            'optimized': optimized_result.get('trade_count', 0)
        },
        'sharpe_ratio': {
            'original': original_result.get('sharpe_ratio', 0),
            'optimized': optimized_result.get('sharpe_ratio', 0)
        }
    }

    return comparison


if __name__ == "__main__":
    # 简单测试
    print("=" * 60)
    print("增强策略模块测试")
    print("=" * 60)

    print("\n[增强趋势策略] 参数:")
    strategy = EnhancedTrendStrategy()
    print(f"  止损: {strategy.stop_loss_pct * 100}%")
    print(f"  止盈: {strategy.take_profit_pct * 100}%")
    print(f"  市场过滤: {'开启' if strategy.use_market_filter else '关闭'}")
    print(f"  最小ADX: {strategy.min_adx}")

    print("\n[保守策略] 参数:")
    strategy2 = ConservativeStrategy()
    print(f"  止损: {strategy2.stop_loss_pct * 100}%")
    print(f"  止盈: {strategy2.take_profit_pct * 100}%")
    print(f"  最小ADX: {strategy2.min_adx}")

    print("\n[优化风控] 参数:")
    risk_mgr = OptimizedRiskManager()
    print(f"  止损: {risk_mgr.stop_loss_pct * 100}%")
    print(f"  止盈: {risk_mgr.take_profit_pct * 100}%")
    print(f"  移动止损: {risk_mgr.trailing_stop_pct * 100}%")

    print("\n✓ 增强策略模块加载成功")