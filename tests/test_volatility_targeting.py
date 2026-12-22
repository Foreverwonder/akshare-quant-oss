"""
Tests for Volatility Targeting Strategy
"""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch

from core.strategy.volatility_targeting import (
    VolatilityTargetingStrategy, VolTargetSignal
)
from core.strategy.base import StockData


def _make_ohlcv(n_days=200, trend=0.0, vol=0.02, seed=42):
    """生成模拟OHLCV数据"""
    np.random.seed(seed)
    returns = np.random.normal(trend, vol, n_days)
    close = 100 * np.cumprod(1 + returns)
    
    high = close * (1 + np.abs(np.random.normal(0, vol * 0.5, n_days)))
    low = close * (1 - np.abs(np.random.normal(0, vol * 0.5, n_days)))
    volume = np.random.randint(1000, 10000, n_days).astype(float)
    
    return pd.DataFrame({
        'open': close * (1 + np.random.normal(0, 0.005, n_days)),
        'high': high,
        'low': low,
        'close': close,
        'volume': volume,
    })


class TestVolatilityTargetingInit:
    def test_default_params(self):
        strategy = VolatilityTargetingStrategy()
        assert strategy.target_vol == 0.12
        assert strategy.vol_lookback == 20
        assert strategy.atr_period == 14
        assert strategy.min_position == 0.2
        assert strategy.max_position == 2.0
        assert strategy.use_trend_filter is True
    
    def test_custom_params(self):
        strategy = VolatilityTargetingStrategy(
            target_vol=0.15, vol_lookback=30, max_position=1.5
        )
        assert strategy.target_vol == 0.15
        assert strategy.vol_lookback == 30
        assert strategy.max_position == 1.5


class TestVolatilityCalculation:
    def test_annualized_vol_reasonable(self):
        """年化波动率应该在合理范围内"""
        df = _make_ohlcv(n_days=200, vol=0.02)  # 日波动2%
        strategy = VolatilityTargetingStrategy()
        
        vol = strategy._calc_annualized_vol(df['close'], 20)
        # 日波动2% → 年化约 2%*sqrt(252) ≈ 31.7%
        assert 0.15 < vol < 0.50  # 合理区间
    
    def test_annualized_vol_low_volatility(self):
        """低波动市场的波动率应该低"""
        df = _make_ohlcv(n_days=200, vol=0.005)  # 日波动0.5%
        strategy = VolatilityTargetingStrategy()
        
        vol = strategy._calc_annualized_vol(df['close'], 20)
        assert vol < 0.15  # < 15%
    
    def test_atr_calculation(self):
        """ATR计算应该合理"""
        df = _make_ohlcv(n_days=100, vol=0.02)
        strategy = VolatilityTargetingStrategy()
        
        atr = strategy._calc_atr(df['high'], df['low'], df['close'], 14)
        assert atr > 0
    
    def test_volatility_score_regimes(self):
        """不同波动率应该被正确分类"""
        # 低波动
        low_vol_df = _make_ohlcv(n_days=200, vol=0.003, seed=1)
        strategy = VolatilityTargetingStrategy()
        
        _, regime = strategy._calc_volatility_score(low_vol_df)
        assert regime in ('low', 'normal')  # 可能有些波动
    
    def test_insufficient_data_returns_default(self):
        """数据不足时返回目标波动率"""
        df = _make_ohlcv(n_days=5)
        strategy = VolatilityTargetingStrategy()
        
        vol = strategy._calc_annualized_vol(df['close'], 20)
        assert vol == 0.12  # 默认目标值


class TestTrendDetection:
    def test_uptrend_detection(self):
        """强上升趋势应该被检测到"""
        df = _make_ohlcv(n_days=200, trend=0.003, vol=0.01, seed=42)
        strategy = VolatilityTargetingStrategy()
        
        direction, strength = strategy._detect_trend(df['close'])
        assert direction == 1
        assert strength > 0
    
    def test_downtrend_detection(self):
        """强下降趋势应该被检测到"""
        df = _make_ohlcv(n_days=200, trend=-0.003, vol=0.01, seed=42)
        strategy = VolatilityTargetingStrategy()
        
        direction, strength = strategy._detect_trend(df['close'])
        assert direction == -1
        assert strength > 0
    
    def test_no_trend_insufficient_data(self):
        """数据不足时无趋势"""
        df = _make_ohlcv(n_days=30)
        strategy = VolatilityTargetingStrategy()
        
        direction, strength = strategy._detect_trend(df['close'])
        assert direction == 0
        assert strength == 0.0


class TestSignalGeneration:
    def test_signal_data_insufficient(self):
        """数据不足时返回HOLD"""
        df = _make_ohlcv(n_days=30)
        strategy = VolatilityTargetingStrategy()
        
        signals = strategy.generate_signals("TEST", df)
        assert signals == ['HOLD']
    
    def test_bull_market_buy_signal(self):
        """牛市应该产生BUY信号"""
        df = _make_ohlcv(n_days=200, trend=0.002, vol=0.01, seed=42)
        strategy = VolatilityTargetingStrategy()
        
        signal = strategy.get_vol_target_signal(df)
        # 上升趋势中应该有正方向
        assert signal.direction >= 0
    
    def test_position_multiplier_in_range(self):
        """仓位乘数应该在允许范围内"""
        for vol in [0.005, 0.01, 0.02, 0.03]:
            df = _make_ohlcv(n_days=200, vol=vol, seed=int(vol * 1000))
            strategy = VolatilityTargetingStrategy()
            
            signal = strategy.get_vol_target_signal(df)
            assert strategy.min_position <= signal.position_multiplier <= strategy.max_position
    
    def test_high_volatility_reduces_position(self):
        """高波动率应该减少仓位"""
        # 低波动
        low_vol_df = _make_ohlcv(n_days=200, vol=0.005, seed=1)
        # 高波动
        high_vol_df = _make_ohlcv(n_days=200, vol=0.04, seed=1)
        
        strategy = VolatilityTargetingStrategy(use_trend_filter=False)
        
        low_signal = strategy.get_vol_target_signal(low_vol_df)
        high_signal = strategy.get_vol_target_signal(high_vol_df)
        
        # 高波动时仓位应该更低
        assert high_signal.position_multiplier <= low_signal.position_multiplier
    
    def test_stop_loss_below_current_price(self):
        """止损价应该低于当前价格"""
        df = _make_ohlcv(n_days=200, vol=0.02, seed=42)
        strategy = VolatilityTargetingStrategy()
        
        signal = strategy.get_vol_target_signal(df)
        current_price = df['close'].iloc[-1]
        
        assert signal.stop_loss < current_price
        assert signal.take_profit > current_price
    
    def test_stop_loss_atr_based(self):
        """止损应该基于ATR"""
        strategy = VolatilityTargetingStrategy(atr_stop_mult=3.0)
        df = _make_ohlcv(n_days=200, vol=0.02, seed=42)
        
        signal = strategy.get_vol_target_signal(df)
        atr = strategy._calc_atr(df['high'], df['low'], df['close'], 14)
        current_price = df['close'].iloc[-1]
        
        expected_stop = current_price - 3.0 * atr
        assert abs(signal.stop_loss - expected_stop) < 0.01


class TestSelectStocks:
    def test_select_stocks_returns_list(self):
        """选股应该返回列表"""
        dfs = {}
        for i in range(5):
            dfs[f"STOCK{i}"] = StockData(
                code=f"STOCK{i}",
                data=_make_ohlcv(n_days=200, trend=0.001, vol=0.015, seed=i),
                name=f"测试股票{i}",
                signals=[],
            )
        
        strategy = VolatilityTargetingStrategy()
        result = strategy.select_stocks(dfs)
        
        assert isinstance(result, list)
        assert len(result) <= 5
    
    def test_select_stocks_skips_insufficient_data(self):
        """选股跳过数据不足的标的"""
        dfs = {
            "GOOD": StockData(
                code="GOOD",
                data=_make_ohlcv(n_days=200, trend=0.002, seed=42),
                name="好股票",
                signals=[],
            ),
            "BAD": StockData(
                code="BAD",
                data=_make_ohlcv(n_days=30),  # 数据不足
                name="数据不足",
                signals=[],
            ),
        }
        
        strategy = VolatilityTargetingStrategy()
        result = strategy.select_stocks(dfs)
        
        assert "BAD" not in result


class TestPositionSizing:
    def test_get_position_size_returns_tuple(self):
        """get_position_size应该返回元组"""
        df = _make_ohlcv(n_days=200, vol=0.02, seed=42)
        strategy = VolatilityTargetingStrategy()
        
        result = strategy.get_position_size(df)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert result[0] > 0  # position_multiplier > 0
        assert result[1] > 0  # current_vol > 0
    
    def test_vol_target_formula(self):
        """验证仓位 = 目标波动率 / 实际波动率 的基本逻辑"""
        # 用极低波动测试: 仓位应该接近max_position
        very_stable_df = _make_ohlcv(n_days=200, trend=0.001, vol=0.003, seed=42)
        strategy = VolatilityTargetingStrategy(use_trend_filter=False)
        
        signal = strategy.get_vol_target_signal(very_stable_df)
        
        # 低波动时 vol_ratio 应该 > 1 (放大仓位)
        if signal.current_vol < strategy.target_vol:
            assert signal.vol_ratio >= 1.0


class TestEdgeCases:
    def test_constant_price_series(self):
        """恒定价格序列应该产生合理的信号"""
        n = 200
        df = pd.DataFrame({
            'open': [100.0] * n,
            'high': [100.1] * n,
            'low': [99.9] * n,
            'close': [100.0] * n,
            'volume': [5000.0] * n,
        })
        strategy = VolatilityTargetingStrategy()
        
        signal = strategy.get_vol_target_signal(df)
        # 不应该崩溃, 返回合理的默认值
        assert signal.current_vol >= 0
        assert signal.position_multiplier > 0
    
    def test_very_long_series(self):
        """超长序列不应崩溃"""
        df = _make_ohlcv(n_days=2000, vol=0.02, seed=42)
        strategy = VolatilityTargetingStrategy()
        
        signal = strategy.get_vol_target_signal(df)
        assert isinstance(signal, VolTargetSignal)
    
    def test_trend_filter_disabled(self):
        """禁用趋势过滤时应该忽略趋势方向"""
        df = _make_ohlcv(n_days=200, trend=-0.002, vol=0.01, seed=42)
        strategy_no_filter = VolatilityTargetingStrategy(use_trend_filter=False)
        
        signal = strategy_no_filter.get_vol_target_signal(df)
        assert isinstance(signal, VolTargetSignal)
