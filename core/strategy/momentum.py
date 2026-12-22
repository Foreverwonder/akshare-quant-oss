"""
Momentum Strategy
=================
动量策略 - 基于RSI指标
"""

from typing import List, Dict, Tuple
import pandas as pd

from .base import BaseStrategy, StockData


class MomentumStrategy(BaseStrategy):
    """动量策略 - 基于RSI指标"""

    def __init__(self, rsi_period: int = 7):
        super().__init__(f"动量策略(RSI{rsi_period})")
        self.rsi_period = rsi_period

    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """选择RSI超卖的股票"""
        selected = []
        for code, stock in market_data.items():
            if len(stock.data) < self.rsi_period:
                continue
            rsi = self._calculate_rsi(stock.data['close'])
            if rsi < 30:
                selected.append(code)
        return selected[:10]

    def _calculate_rsi(self, prices: pd.Series) -> float:
        """计算RSI指标"""
        if len(prices) < self.rsi_period + 1:
            return 50.0
        deltas = prices.diff()
        gains = deltas.where(deltas > 0, 0.0)
        losses = -deltas.where(deltas < 0, 0.0)
        avg_gain = gains.rolling(window=self.rsi_period).mean()
        avg_loss = losses.rolling(window=self.rsi_period).mean()
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1] if not rsi.empty else 50.0

    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """RSI信号: RSI<30买入, RSI>70卖出, 否则持有"""
        if len(df) < self.rsi_period + 1:
            return ['HOLD']
        rsi = self._calculate_rsi(df['close'])
        if rsi < 30:
            return ['BUY']
        elif rsi > 70:
            return ['SELL']
        return ['HOLD']
