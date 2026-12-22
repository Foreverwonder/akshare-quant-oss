"""
KDJ Strategy
============
KDJ随机指标策略
"""

from typing import List, Dict, Tuple, Optional
import pandas as pd

from .base import BaseStrategy, StockData


class KDJStrategy(BaseStrategy):
    """KDJ随机指标策略"""

    def __init__(self, k_period: int = 9, d_period: int = 3, j_period: int = 3):
        """
        KDJ指标策略
        - K: 快速随机指标 (默认9日)
        - D: 慢速随机指标 (默认3日)
        - J: K的3倍减2倍D
        """
        super().__init__(f"KDJ策略({k_period}/{d_period}/{j_period})")
        self.k_period = k_period
        self.d_period = d_period
        self.j_period = j_period

    def _calculate_kdj(self, df: pd.DataFrame) -> Tuple[Optional[pd.Series], Optional[pd.Series], Optional[pd.Series]]:
        """计算KDJ指标（向量化版本）"""
        if len(df) < self.k_period:
            return None, None, None

        low = df['low'].rolling(window=self.k_period).min()
        high = df['high'].rolling(window=self.k_period).max()
        close = df['close']

        rsv = (close - low) / (high - low) * 100
        rsv = rsv.fillna(50)  # 处理 high==low 导致的 0/0

        # 向量化EWM计算：alpha=1/3 等价于 (2/3)*prev + (1/3)*rsv
        k = rsv.ewm(alpha=1/3, adjust=False).mean()
        d = k.ewm(alpha=1/3, adjust=False).mean()
        j = 3 * k - 2 * d

        return k, d, j

    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """选择KDJ超卖（金叉）的股票"""
        selected = []
        for code, stock in market_data.items():
            if len(stock.data) < self.k_period + 5:
                continue
            k, d, j = self._calculate_kdj(stock.data)
            if k is None:
                continue
            if j.iloc[-1] < 20:
                selected.append(code)
        return selected[:10]

    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """KDJ信号: 金叉买入, 死叉卖出"""
        if len(df) < self.k_period + self.d_period + 5:
            return ['HOLD']

        k, d, j = self._calculate_kdj(df)
        if k is None or len(k) < 2 or len(d) < 2:
            return ['HOLD']

        k_curr, k_prev = k.iloc[-1], k.iloc[-2]
        d_curr, d_prev = d.iloc[-1], d.iloc[-2]

        if k_prev <= d_prev and k_curr > d_curr:
            return ['BUY']
        elif k_prev >= d_prev and k_curr < d_curr:
            return ['SELL']
        return ['HOLD']
