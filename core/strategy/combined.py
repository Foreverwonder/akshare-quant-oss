"""
Combined Indicator Strategy
===========================
多指标共振策略 - 结合MA、MACD、RSI、KDJ
"""

from typing import List, Dict, Tuple
import pandas as pd

from .base import BaseStrategy, StockData


class CombinedIndicatorStrategy(BaseStrategy):
    """多指标共振策略 - 结合MA、MACD、RSI、KDJ"""

    def __init__(self):
        super().__init__("多指标共振策略")
        self.short_ma = 5
        self.long_ma = 20
        self.rsi_period = 14
        self.macd_fast = 12
        self.macd_slow = 26
        self.macd_signal = 9
        self.kdj_period = 9

    def _calculate_ma(self, close: pd.Series) -> Tuple[float, float, float]:
        """计算均线"""
        ma5 = close.rolling(5).mean().iloc[-1]
        ma20 = close.rolling(20).mean().iloc[-1]
        ma60 = close.rolling(60).mean().iloc[-1]
        return ma5, ma20, ma60

    def _calculate_rsi(self, prices: pd.Series) -> float:
        """计算RSI"""
        if len(prices) < self.rsi_period + 1:
            return 50.0
        deltas = prices.diff()
        gains = deltas.where(deltas > 0, 0.0)
        losses = -deltas.where(deltas < 0, 0.0)
        avg_gain = gains.ewm(alpha=1/self.rsi_period, adjust=False).mean()
        avg_loss = losses.ewm(alpha=1/self.rsi_period, adjust=False).mean()
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1] if not rsi.empty else 50.0

    def _calculate_macd(self, close: pd.Series) -> Tuple[float, float, float]:
        """计算MACD"""
        if len(close) < self.macd_slow:
            return 0, 0, 0
        ema_fast = close.ewm(span=self.macd_fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.macd_slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=self.macd_signal, adjust=False).mean()
        hist = macd_line - signal_line
        return macd_line.iloc[-1], signal_line.iloc[-1], hist.iloc[-1]

    def _calculate_kdj(self, df: pd.DataFrame) -> Tuple[float, float, float]:
        """计算KDJ"""
        if len(df) < self.kdj_period:
            return 50, 50, 50
        low = df['low'].rolling(window=self.kdj_period).min()
        high = df['high'].rolling(window=self.kdj_period).max()
        close = df['close']
        rsv = (close - low) / (high - low) * 100
        k = rsv.fillna(50).ewm(alpha=1/3, adjust=False).mean()
        d = k.ewm(alpha=1/3, adjust=False).mean()
        j = 3 * k - 2 * d
        return k.iloc[-1], d.iloc[-1], j.iloc[-1]

    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """多指标共振选股"""
        selected = []
        for code, stock in market_data.items():
            if len(stock.data) < 60:
                continue
            df = stock.data
            close = df['close']

            ma5, ma20, ma60 = self._calculate_ma(close)
            rsi = self._calculate_rsi(close)
            macd, signal, hist = self._calculate_macd(close)
            k, d, j = self._calculate_kdj(df)

            score = 0
            if ma5 > ma20:
                score += 1
            if rsi < 40:
                score += 1
            if hist > 0:
                score += 1
            if j < 30:
                score += 1

            if score >= 3:
                selected.append(code)

        return selected[:10]

    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """
        多指标共振信号
        - 买入: 均线多头 + RSI<50 + MACD金叉 + KDJ金叉（至少3个条件）
        - 卖出: 任意2个指标看空
        - 其他: 持有
        """
        if len(df) < 60:
            return ['HOLD']

        close = df['close']

        ma5, ma20, ma60 = self._calculate_ma(close)
        ma_bullish = ma5 > ma20 and ma20 > ma60

        rsi = self._calculate_rsi(close)
        rsi_oversold = rsi < 40
        rsi_overbought = rsi > 70

        macd, signal, hist = self._calculate_macd(close)
        macd_bullish = hist > 0
        macd_crossover = hist > 0 and (len(hist) < 2 or hist.iloc[-2] <= 0) if isinstance(hist, pd.Series) else False

        k, d, j = self._calculate_kdj(df)
        kdj_bullish = k > d
        kdj_crossover = k > d and len(k) >= 2 and k.iloc[-2] <= d.iloc[-2] if hasattr(k, 'iloc') else False

        buy_score = 0
        sell_score = 0

        if ma_bullish:
            buy_score += 1
        else:
            sell_score += 1

        if rsi < 50:
            buy_score += 1
        elif rsi > 50:
            sell_score += 1

        if macd_bullish:
            buy_score += 1
        else:
            sell_score += 1

        if kdj_bullish:
            buy_score += 1
        else:
            sell_score += 1

        if buy_score >= 4:
            return ['BUY']
        elif buy_score >= 3 and (macd_crossover or kdj_crossover):
            return ['BUY']
        elif sell_score >= 3:
            return ['SELL']
        elif rsi_overbought and sell_score >= 2:
            return ['SELL']

        return ['HOLD']
