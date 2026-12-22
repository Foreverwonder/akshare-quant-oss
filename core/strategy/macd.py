"""
MACD Strategy
=============
MACD策略 - 基于MACD金叉/死叉
"""

from typing import List, Dict, Tuple, Optional
import pandas as pd

from .base import BaseStrategy, StockData


class MACDStrategy(BaseStrategy):
    """MACD策略 - 基于MACD金叉/死叉"""

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        super().__init__(f"MACD策略({fast}/{slow}/{signal})")
        self.fast = fast
        self.slow = slow
        self.signal = signal

    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """选择MACD金叉的股票"""
        selected = []
        for code, stock in market_data.items():
            if len(stock.data) < self.slow:
                continue
            macd_line, signal_line, hist = self._calculate_macd(stock.data['close'])
            if macd_line is None:
                continue
            if hist > 0 and len(hist) >= 2 and hist[-2] <= 0:
                selected.append(code)
        return selected[:10]

    def _calculate_macd(self, prices: pd.Series) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """计算MACD指标"""
        if len(prices) < self.slow:
            return None, None, None

        ema_fast = prices.ewm(span=self.fast, adjust=False).mean()
        ema_slow = prices.ewm(span=self.slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=self.signal, adjust=False).mean()
        hist = macd_line - signal_line

        return macd_line.iloc[-1], signal_line.iloc[-1], hist.iloc[-1]

    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """MACD信号: 金叉买入, 死叉卖出"""
        if len(df) < self.slow + self.signal:
            return ['HOLD']

        close = df['close']
        ema_fast = close.ewm(span=self.fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=self.signal, adjust=False).mean()
        hist = macd_line - signal_line

        current_hist = hist.iloc[-1]
        prev_hist = hist.iloc[-2]

        if current_hist > 0 and prev_hist <= 0:
            return ['BUY']
        elif current_hist < 0 and prev_hist >= 0:
            return ['SELL']
        return ['HOLD']
