"""
Bollinger Bands Strategy
========================
布林带策略 - 价格触及布林带边界时交易
"""

from typing import List, Dict, Tuple
import pandas as pd

from .base import BaseStrategy, StockData


class BollingerBandsStrategy(BaseStrategy):
    """布林带策略 - 价格触及布林带边界时交易"""

    def __init__(self, period: int = 20, std_dev: float = 2.0):
        super().__init__(f"布林带策略(周期{period},σ{std_dev})")
        self.period = period
        self.std_dev = std_dev

    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """选择价格接近布林带下轨的股票"""
        selected = []
        for code, stock in market_data.items():
            if len(stock.data) < self.period:
                continue
            lower, _, upper = self._calculate_bands(stock.data['close'])
            current_price = stock.data['close'].iloc[-1]
            if current_price <= lower:
                selected.append(code)
        return selected[:10]

    def _calculate_bands(self, prices: pd.Series) -> Tuple[float, float, float]:
        """计算布林带"""
        middle = prices.rolling(window=self.period).mean()
        std = prices.rolling(window=self.period).std()
        upper = middle + (std * self.std_dev)
        lower = middle - (std * self.std_dev)
        return lower.iloc[-1], middle.iloc[-1], upper.iloc[-1]

    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """布林带信号: 价格<下轨买入, 价格>上轨卖出, 否则持有"""
        if len(df) < self.period:
            return ['HOLD']
        lower, middle, upper = self._calculate_bands(df['close'])
        current_price = df['close'].iloc[-1]
        if current_price < lower:
            return ['BUY']
        elif current_price > upper:
            return ['SELL']
        return ['HOLD']
