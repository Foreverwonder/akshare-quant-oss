"""
交易模块
提供交易执行和券商对接接口
"""

from .executor import (
    Broker, SimulatedBroker, TradingExecutor,
    Order, Trade, OrderSide, OrderType
)

__all__ = [
    'Broker', 'SimulatedBroker', 'TradingExecutor',
    'Order', 'Trade', 'OrderSide', 'OrderType'
]