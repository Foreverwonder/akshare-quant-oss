"""
Momentum Filter Strategy Tests
==============================
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.strategy.momentum_filter import (
    MomentumFilteredStrategy,
    MarketMomentumCalculator,
)
from core.strategy.momentum import MomentumStrategy
from core.strategy.base import StockData


def _make_ohlcv(n: int, start_price: float = 100.0, trend: float = 0.0) -> pd.DataFrame:
    """生成n天OHLCV数据，trend为每日涨幅（正值=上涨趋势）"""
    dates = pd.date_range(end=datetime.today(), periods=n, freq='D')
    close = [start_price]
    for i in range(1, n):
        noise = np.random.uniform(-0.002, 0.002)
        close.append(close[-1] * (1 + trend + noise))
    close = pd.Series(close, index=dates)
    return pd.DataFrame({
        'open': close * 0.99,
        'high': close * 1.02,
        'low': close * 0.98,
        'close': close,
        'volume': [1000000] * n,
    })


class TestMarketMomentumCalculator:
    """市场动量计算器测试"""

    def test_bullish_momentum(self):
        """上涨趋势:动量 > 0"""
        df = _make_ohlcv(30, start_price=100.0, trend=0.005)
        calc = MarketMomentumCalculator(lookback_period=20)
        momentum = calc.calculate_momentum(df)
        assert momentum > 0, f"Expected positive momentum for uptrend, got {momentum}"

    def test_bearish_momentum(self):
        """下跌趋势:动量 < 0"""
        df = _make_ohlcv(30, start_price=100.0, trend=-0.005)
        calc = MarketMomentumCalculator(lookback_period=20)
        momentum = calc.calculate_momentum(df)
        assert momentum < 0, f"Expected negative momentum for downtrend, got {momentum}"

    def test_flat_momentum(self):
        """横盘:动量接近0"""
        df = _make_ohlcv(30, start_price=100.0, trend=0.0)
        calc = MarketMomentumCalculator(lookback_period=20)
        momentum = calc.calculate_momentum(df)
        assert abs(momentum) < 5, f"Expected near-zero momentum for flat market, got {momentum}"

    def test_insufficient_data(self):
        """数据不足时返回0"""
        df = _make_ohlcv(5, start_price=100.0, trend=0.005)
        calc = MarketMomentumCalculator(lookback_period=20)
        momentum = calc.calculate_momentum(df)
        assert momentum == 0.0

    def test_nan_handling(self):
        """NaN值处理"""
        df = _make_ohlcv(30, start_price=100.0, trend=0.005)
        df.loc[df.index[10], 'close'] = np.nan
        calc = MarketMomentumCalculator(lookback_period=20)
        momentum = calc.calculate_momentum(df)
        assert np.isfinite(momentum), "Should handle NaN gracefully"

    def test_momentum_strength_classification(self):
        """动量强度分类"""
        calc = MarketMomentumCalculator(lookback_period=20)

        strong_bull = _make_ohlcv(30, start_price=100.0, trend=0.01)
        assert calc.get_momentum_strength(strong_bull) == "STRONG_BULL"

        weak_bull = _make_ohlcv(30, start_price=100.0, trend=0.001)
        assert calc.get_momentum_strength(weak_bull) == "WEAK_BULL"

        weak_bear = _make_ohlcv(30, start_price=100.0, trend=-0.001)
        assert calc.get_momentum_strength(weak_bear) == "WEAK_BEAR"

        strong_bear = _make_ohlcv(30, start_price=100.0, trend=-0.01)
        assert calc.get_momentum_strength(strong_bear) == "STRONG_BEAR"

    def test_is_bullish_momentum(self):
        """多头环境判断"""
        calc = MarketMomentumCalculator(lookback_period=20)

        bull_df = _make_ohlcv(30, start_price=100.0, trend=0.005)
        assert calc.is_bullish_momentum(bull_df, threshold=0.0) == True

        bear_df = _make_ohlcv(30, start_price=100.0, trend=-0.005)
        assert calc.is_bullish_momentum(bear_df, threshold=0.0) == False


class TestMomentumFilteredStrategy:
    """动量过滤策略测试"""

    def test_bull_market_buy_passed(self):
        """牛市:BUY信号通过"""
        benchmark_bull = _make_ohlcv(30, start_price=100.0, trend=0.005)

        wrapped = MomentumStrategy(rsi_period=7)
        strategy = MomentumFilteredStrategy(
            wrapped_strategy=wrapped,
            lookback_period=20
        )
        strategy.set_benchmark_data(benchmark_bull)

        stock_df = _make_ohlcv(30, start_price=50.0, trend=0.002)
        # RSI < 30 => 产生BUY信号
        stock_df.iloc[-7:, stock_df.columns.get_loc('close')] *= 0.85  # 压低价格

        signals = strategy.generate_signals("000001.XSHE", stock_df)
        # 市场多头,BUY应该通过
        assert 'BUY' in signals

    def test_bear_market_buy_blocked(self):
        """熊市:BUY信号被阻止"""
        benchmark_bear = _make_ohlcv(30, start_price=100.0, trend=-0.005)

        wrapped = MomentumStrategy(rsi_period=7)
        strategy = MomentumFilteredStrategy(
            wrapped_strategy=wrapped,
            lookback_period=20
        )
        strategy.set_benchmark_data(benchmark_bear)

        stock_df = _make_ohlcv(30, start_price=50.0, trend=0.002)

        signals = strategy.generate_signals("000001.XSHE", stock_df)
        # 市场空头,BUY应被降级为HOLD
        assert 'BUY' not in signals or signals == ['HOLD']

    def test_sell_always_allowed(self):
        """卖出信号始终允许(不限制止损/止盈)"""
        benchmark_bear = _make_ohlcv(30, start_price=100.0, trend=-0.005)

        wrapped = MomentumStrategy(rsi_period=7)
        strategy = MomentumFilteredStrategy(
            wrapped_strategy=wrapped,
            lookback_period=20,
            allow_sell_in_bear=True
        )
        strategy.set_benchmark_data(benchmark_bear)

        stock_df = _make_ohlcv(30, start_price=50.0, trend=-0.003)
        # RSI > 70 => 产生SELL信号
        stock_df.iloc[-7:, stock_df.columns.get_loc('close')] *= 1.15  # 拉高价格

        signals = strategy.generate_signals("000001.XSHE", stock_df)
        # SELL应该始终通过
        assert 'SELL' in signals

    def test_select_stocks_bull_market(self):
        """选股:牛市返回包装策略结果"""
        benchmark_bull = _make_ohlcv(30, start_price=100.0, trend=0.005)

        wrapped = MomentumStrategy(rsi_period=7)
        strategy = MomentumFilteredStrategy(
            wrapped_strategy=wrapped,
            lookback_period=20
        )

        market_data = {
            "000001.XSHE": StockData(
                code="000001.XSHE",
                name="平安银行",
                data=_make_ohlcv(30, start_price=50.0, trend=0.001),
                signals=[]
            ),
            "000002.XSHE": StockData(
                code="000002.XSHE",
                name="万科A",
                data=_make_ohlcv(30, start_price=30.0, trend=0.001),
                signals=[]
            ),
        }

        strategy.set_benchmark_data(benchmark_bull)
        selected = strategy.select_stocks(market_data)
        # 牛市环境,应该返回包装策略的选股结果
        assert isinstance(selected, list)

    def test_select_stocks_bear_market(self):
        """选股:熊市返回空列表(不建新仓)"""
        benchmark_bear = _make_ohlcv(30, start_price=100.0, trend=-0.005)

        wrapped = MomentumStrategy(rsi_period=7)
        strategy = MomentumFilteredStrategy(
            wrapped_strategy=wrapped,
            lookback_period=20
        )

        market_data = {
            "000001.XSHE": StockData(
                code="000001.XSHE",
                name="平安银行",
                data=_make_ohlcv(30, start_price=50.0, trend=-0.005),
                signals=[]
            ),
        }

        strategy.set_benchmark_data(benchmark_bear)
        selected = strategy.select_stocks(market_data)
        # 熊市不应建新仓
        assert selected == []

    def test_portfolio_momentum_filter(self):
        """持仓组合动量过滤"""
        benchmark_bull = _make_ohlcv(30, start_price=100.0, trend=0.005)

        positions = {
            "000001.XSHE": _make_ohlcv(30, start_price=50.0, trend=0.001),
            "000002.XSHE": _make_ohlcv(30, start_price=30.0, trend=-0.001),
        }

        wrapped = MomentumStrategy(rsi_period=7)
        strategy = MomentumFilteredStrategy(
            wrapped_strategy=wrapped,
            lookback_period=20
        )

        result = strategy.calculate_portfolio_momentum_filter(positions, benchmark_bull)

        # 牛市环境,持仓应继续持有
        assert all(sig in ('HOLD',) for sig in result.values())

    def test_no_wrapped_strategy(self):
        """无包装策略时返回空"""
        strategy = MomentumFilteredStrategy(
            wrapped_strategy=None,
            lookback_period=20
        )

        selected = strategy.select_stocks({})
        assert selected == []

    def test_get_market_regime(self):
        """市场状态查询"""
        benchmark_bull = _make_ohlcv(30, start_price=100.0, trend=0.005)

        wrapped = MomentumStrategy(rsi_period=7)
        strategy = MomentumFilteredStrategy(
            wrapped_strategy=wrapped,
            lookback_period=20
        )
        strategy.set_benchmark_data(benchmark_bull)

        momentum, strength = strategy.get_current_market_regime()
        assert isinstance(momentum, float)
        assert isinstance(strength, str)
        assert strength in ("STRONG_BULL", "WEAK_BULL", "WEAK_BEAR", "STRONG_BEAR", "UNKNOWN")


class TestMomentumFilterEdgeCases:
    """边界情况测试"""

    def test_empty_dataframe(self):
        """空DataFrame"""
        calc = MarketMomentumCalculator(lookback_period=20)
        empty_df = pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])
        momentum = calc.calculate_momentum(empty_df)
        assert momentum == 0.0

    def test_zero_price(self):
        """零价格"""
        df = _make_ohlcv(30, start_price=100.0, trend=0.005)
        df.iloc[-1, df.columns.get_loc('close')] = 0.0
        calc = MarketMomentumCalculator(lookback_period=20)
        momentum = calc.calculate_momentum(df)
        # Zero price should be handled gracefully (not crash, finite result)
        assert np.isfinite(momentum)

    def test_negative_price(self):
        """负价格"""
        df = _make_ohlcv(30, start_price=100.0, trend=0.005)
        df.iloc[-1, df.columns.get_loc('close')] = -10.0
        calc = MarketMomentumCalculator(lookback_period=20)
        momentum = calc.calculate_momentum(df)
        # 应该安全处理,不崩溃
        assert np.isfinite(momentum) or momentum == 0.0

    def test_extreme_momentum(self):
        """极端动量值"""
        df = _make_ohlcv(30, start_price=100.0, trend=0.05)  # 5%日涨幅
        calc = MarketMomentumCalculator(lookback_period=20)
        momentum = calc.calculate_momentum(df)
        assert momentum > 0
        # 极端值不应该崩溃
        assert np.isfinite(momentum)


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
