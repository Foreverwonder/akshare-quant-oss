"""
Strategy Module Tests
=====================
测试所有策略类的导入和基本功能
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from quant_system.core.strategy import (
    BaseStrategy,
    StockData,
    TrendFollowingStrategy,
    MACDStrategy,
    MomentumStrategy,
    BollingerBandsStrategy,
    KDJStrategy,
    MultiFactorStrategy,
    CombinedIndicatorStrategy,
)


def create_sample_data(days: int = 60, start_price: float = 100.0) -> pd.DataFrame:
    """创建样本OHLCV数据"""
    dates = [datetime.now() - timedelta(days=i) for i in range(days, 0, -1)]
    np.random.seed(42)

    prices = [start_price]
    for _ in range(days - 1):
        change = np.random.randn() * 2
        prices.append(prices[-1] * (1 + change / 100))

    df = pd.DataFrame({
        'date': dates,
        'open': [p * (1 + np.random.randn() * 0.01) for p in prices],
        'high': [p * (1 + abs(np.random.randn()) * 0.02) for p in prices],
        'low': [p * (1 - abs(np.random.randn()) * 0.02) for p in prices],
        'close': prices,
        'volume': [1000000 * (1 + np.random.randn() * 0.3) for _ in prices],
    })
    return df


class TestBaseStrategy:
    """测试BaseStrategy基类"""

    def test_stock_data_creation(self):
        """测试StockData创建"""
        df = create_sample_data(30)
        stock = StockData(code="000001", name="测试股票", data=df, signals=[])
        assert stock.code == "000001"
        assert stock.name == "测试股票"
        assert len(stock.data) == 30


class TestTrendFollowingStrategy:
    """测试趋势跟踪策略"""

    def test_import(self):
        """测试导入"""
        assert TrendFollowingStrategy is not None

    def test_initialization(self):
        """测试初始化"""
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)
        assert strategy.short_ma == 5
        assert strategy.long_ma == 20
        assert "趋势跟踪" in strategy.name

    def test_generate_signals(self):
        """测试信号生成"""
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)
        df = create_sample_data(30)
        signals = strategy.generate_signals("000001", df)
        assert signals in [['BUY'], ['SELL'], ['HOLD']]

    def test_select_stocks(self):
        """测试选股"""
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)
        df = create_sample_data(30)
        stock = StockData(code="000001", name="测试", data=df, signals=[])
        market_data = {"000001": stock}
        selected = strategy.select_stocks(market_data)
        assert isinstance(selected, list)


class TestMACDStrategy:
    """测试MACD策略"""

    def test_import(self):
        assert MACDStrategy is not None

    def test_initialization(self):
        strategy = MACDStrategy(fast=12, slow=26, signal=9)
        assert strategy.fast == 12
        assert strategy.slow == 26
        assert strategy.signal == 9

    def test_generate_signals(self):
        strategy = MACDStrategy()
        df = create_sample_data(40)
        signals = strategy.generate_signals("000001", df)
        assert signals in [['BUY'], ['SELL'], ['HOLD']]


class TestMomentumStrategy:
    """测试动量策略"""

    def test_import(self):
        assert MomentumStrategy is not None

    def test_initialization(self):
        strategy = MomentumStrategy(rsi_period=14)
        assert strategy.rsi_period == 14

    def test_generate_signals(self):
        strategy = MomentumStrategy(rsi_period=14)
        df = create_sample_data(30)
        signals = strategy.generate_signals("000001", df)
        assert signals in [['BUY'], ['SELL'], ['HOLD']]


class TestBollingerBandsStrategy:
    """测试布林带策略"""

    def test_import(self):
        assert BollingerBandsStrategy is not None

    def test_initialization(self):
        strategy = BollingerBandsStrategy(period=20, std_dev=2.0)
        assert strategy.period == 20
        assert strategy.std_dev == 2.0

    def test_generate_signals(self):
        strategy = BollingerBandsStrategy()
        df = create_sample_data(30)
        signals = strategy.generate_signals("000001", df)
        assert signals in [['BUY'], ['SELL'], ['HOLD']]


class TestKDJStrategy:
    """测试KDJ策略"""

    def test_import(self):
        assert KDJStrategy is not None

    def test_initialization(self):
        strategy = KDJStrategy(k_period=9, d_period=3, j_period=3)
        assert strategy.k_period == 9
        assert strategy.d_period == 3

    def test_generate_signals(self):
        strategy = KDJStrategy()
        df = create_sample_data(30)
        signals = strategy.generate_signals("000001", df)
        assert signals in [['BUY'], ['SELL'], ['HOLD']]


class TestMultiFactorStrategy:
    """测试多因子策略"""

    def test_import(self):
        assert MultiFactorStrategy is not None

    def test_initialization(self):
        strategy = MultiFactorStrategy()
        assert 'value' in strategy.factors

    def test_generate_signals(self):
        strategy = MultiFactorStrategy()
        df = create_sample_data(70)
        signals = strategy.generate_signals("000001", df)
        assert signals in [['BUY'], ['SELL'], ['HOLD']]


class TestCombinedIndicatorStrategy:
    """测试多指标共振策略"""

    def test_import(self):
        assert CombinedIndicatorStrategy is not None

    def test_initialization(self):
        strategy = CombinedIndicatorStrategy()
        assert strategy.short_ma == 5
        assert strategy.long_ma == 20

    def test_generate_signals(self):
        strategy = CombinedIndicatorStrategy()
        df = create_sample_data(70)
        signals = strategy.generate_signals("000001", df)
        assert signals in [['BUY'], ['SELL'], ['HOLD']]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
