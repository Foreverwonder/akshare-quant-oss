"""
Base Strategy
============
策略基类定义，所有策略都应继承此类
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Tuple

import pandas as pd


@dataclass
class StockData:
    """股票数据容器"""
    code: str           # 股票代码
    name: str           # 股票名称
    data: pd.DataFrame  # OHLCV数据
    signals: List[str]  # 当前信号


class BaseStrategy(ABC):
    """策略基类

    所有策略必须实现:
    - select_stocks: 选股方法
    - generate_signals: 信号生成方法
    """

    def __init__(self, name: str = "BaseStrategy"):
        self.name = name
        self.positions: Dict[str, int] = {}  # code -> shares
        self.cash: float = 100000.0          # 默认初始资金10万
        self.initial_cash: float = 100000.0
        self.trades: List[Dict] = []

    @abstractmethod
    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """选股：返回候选股票代码列表"""
        pass

    @abstractmethod
    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """生成信号：返回信号列表 ['BUY', 'SELL', 'HOLD']"""
        pass

    def on_trade(self, direction: str, code: str, price: float, shares: int):
        """交易执行回调"""
        self.trades.append({
            'time': datetime.now(),
            'direction': direction,
            'code': code,
            'price': price,
            'shares': shares
        })

    def calculate_returns(self, prices: pd.Series) -> Tuple[float, float, float]:
        """计算收益率、最大回撤、夏普比率"""
        returns = prices.pct_change().dropna()
        cumulative = (1 + returns).cumprod()

        total_return = (cumulative.iloc[-1] - 1) * 100 if len(cumulative) > 0 else 0

        # 最大回撤
        peak = cumulative.expanding(min_periods=1).max()
        drawdown = (cumulative - peak) / peak
        max_drawdown = abs(drawdown.min()) * 100

        # 夏普比率 (年化)
        if returns.std() != 0:
            sharpe = (returns.mean() / returns.std()) * (252 ** 0.5)
        else:
            sharpe = 0.0

        return total_return, max_drawdown, sharpe
