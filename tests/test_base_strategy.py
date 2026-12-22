"""
Test Base Strategy Module
========================
验证 base.py 可正常导入
"""

import pytest
from quant_system.core.strategy.base import BaseStrategy, StockData


class DummyStrategy(BaseStrategy):
    """测试用策略实现"""

    def select_stocks(self, market_data):
        return []

    def generate_signals(self, code, df):
        return ['HOLD']


class TestBaseStrategy:
    """BaseStrategy 测试"""

    def test_import_base_strategy(self):
        """验证可以导入 BaseStrategy"""
        assert BaseStrategy is not None

    def test_import_stock_data(self):
        """验证可以导入 StockData"""
        assert StockData is not None

    def test_strategy_instantiation(self):
        """验证策略可以实例化"""
        strategy = DummyStrategy("TestStrategy")
        assert strategy.name == "TestStrategy"
        assert strategy.cash == 100000.0
        assert strategy.initial_cash == 100000.0
        assert strategy.positions == {}
        assert strategy.trades == []

    def test_stock_data_creation(self):
        """验证 StockData 可以创建"""
        import pandas as pd
        df = pd.DataFrame({'close': [100, 101, 102]})
        stock = StockData(code="000001", name="测试", data=df, signals=[])
        assert stock.code == "000001"
        assert stock.name == "测试"
        assert len(stock.data) == 3

    def test_calculate_returns(self):
        """验证收益计算方法存在且可调用"""
        import pandas as pd
        strategy = DummyStrategy()
        prices = pd.Series([100, 102, 101, 103, 105])
        total, drawdown, sharpe = strategy.calculate_returns(prices)
        assert isinstance(total, float)
        assert isinstance(drawdown, float)
        assert isinstance(sharpe, float)

    def test_on_trade_callback(self):
        """验证交易回调"""
        strategy = DummyStrategy()
        strategy.on_trade("BUY", "000001", 100.0, 100)
        assert len(strategy.trades) == 1
        assert strategy.trades[0]['direction'] == "BUY"
        assert strategy.trades[0]['code'] == "000001"
