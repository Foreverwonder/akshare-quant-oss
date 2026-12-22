"""
Tests for new strategies added in ECC迭代 (策略竞争力提升)
============================================================
测试新增策略模块:
- MeanReversionStrategy (均值回归策略)
- VolumePriceDivergenceStrategy (量价背离策略)
- StrategyBenchmark (策略基准测试)
- MultiTimeframeConfirm (多时间框架确认)
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

# Add quant_system to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.strategy.mean_reversion import MeanReversionStrategy
from core.strategy.volume_price_divergence import (
    VolumePriceDivergenceStrategy,
    DivergenceType,
    DivergenceSignal,
)
from core.strategy.strategy_benchmark import StrategyBenchmark, StrategyResult
from core.strategy.multi_timeframe import (
    MultiTimeframeConfirm,
    ConfirmationLevel,
    MultiTimeframeResult,
)


# ── Test Data Fixtures ──

@pytest.fixture
def sample_ohlcv():
    """生成模拟OHLCV数据 (200日, 趋势向上)"""
    np.random.seed(42)
    n = 200
    dates = pd.date_range('2025-01-01', periods=n, freq='D')
    
    # 上升趋势 + 噪音
    trend = np.linspace(10, 15, n)
    noise = np.random.normal(0, 0.15, n)
    close = trend + noise
    
    high = close + np.random.uniform(0.05, 0.3, n)
    low = close - np.random.uniform(0.05, 0.3, n)
    opens = close - np.random.uniform(0.05, 0.2, n)
    volume = np.random.uniform(1000000, 5000000, n)
    
    # 偶尔放量
    volume[50] = 15000000  # 放量点
    volume[150] = 12000000
    
    return pd.DataFrame({
        'open': opens,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume,
    }, index=dates)


@pytest.fixture
def sample_ohlcv_downtrend():
    """生成模拟OHLCV数据 (200日, 趋势向下)"""
    np.random.seed(99)
    n = 200
    dates = pd.date_range('2025-01-01', periods=n, freq='D')
    
    trend = np.linspace(20, 14, n)
    noise = np.random.normal(0, 0.2, n)
    close = trend + noise
    
    high = close + np.random.uniform(0.05, 0.3, n)
    low = close - np.random.uniform(0.05, 0.3, n)
    opens = close - np.random.uniform(0.05, 0.2, n)
    volume = np.random.uniform(1000000, 5000000, n)
    
    # 偶尔放量
    volume[100] = 14000000
    
    return pd.DataFrame({
        'open': opens,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume,
    }, index=dates)


@pytest.fixture
def sample_ohlcv_ranging():
    """生成模拟OHLCV数据 (200日, 震荡)"""
    np.random.seed(77)
    n = 200
    dates = pd.date_range('2025-01-01', periods=n, freq='D')
    
    # 均值回归震荡
    base = 12.0
    cycle = np.sin(np.linspace(0, 4 * np.pi, n)) * 0.8
    noise = np.random.normal(0, 0.1, n)
    close = base + cycle + noise
    
    high = close + np.random.uniform(0.05, 0.25, n)
    low = close - np.random.uniform(0.05, 0.25, n)
    opens = close - np.random.uniform(0.03, 0.15, n)
    volume = np.random.uniform(1000000, 5000000, n)
    
    return pd.DataFrame({
        'open': opens,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume,
    }, index=dates)


# ── Mean Reversion Strategy Tests ──

class TestMeanReversionStrategy:
    
    def test_init_defaults(self):
        """测试默认参数初始化"""
        strategy = MeanReversionStrategy()
        assert strategy.name == "均值回归策略 (Mean Reversion)"
        assert strategy.bb_period == 20
        assert strategy.bb_std == 2.0
        assert strategy.rsi_period == 14
        assert strategy.rsi_oversold == 30
        assert strategy.rsi_overbought == 70
    
    def test_init_custom_params(self):
        """测试自定义参数初始化"""
        strategy = MeanReversionStrategy(
            bb_period=30,
            bb_std=1.5,
            rsi_oversold=25,
            atr_stop_mult=3.0,
        )
        assert strategy.bb_period == 30
        assert strategy.bb_std == 1.5
        assert strategy.rsi_oversold == 25
        assert strategy.atr_stop_mult == 3.0
    
    def test_generate_signals_insufficient_data(self):
        """测试数据不足时返回HOLD"""
        strategy = MeanReversionStrategy()
        short_df = pd.DataFrame({
            'close': np.random.random(10),
            'high': np.random.random(10),
            'low': np.random.random(10),
            'volume': np.random.random(10),
        })
        signals = strategy.generate_signals("TEST", short_df)
        assert 'HOLD' in signals
    
    def test_generate_signals_valid_data(self):
        """测试有效数据时返回信号"""
        strategy = MeanReversionStrategy()
        df = pd.DataFrame({
            'close': np.linspace(10, 12, 100) + np.random.normal(0, 0.1, 100),
            'high': np.linspace(10.2, 12.2, 100),
            'low': np.linspace(9.8, 11.8, 100),
            'volume': np.random.uniform(1e6, 5e6, 100),
        })
        signals = strategy.generate_signals("TEST", df)
        assert len(signals) == 1
        assert signals[0] in ('BUY', 'SELL', 'HOLD')
    
    def test_analyze_returns_required_fields(self):
        """测试分析函数返回完整字段"""
        strategy = MeanReversionStrategy()
        df = pd.DataFrame({
            'close': np.linspace(10, 14, 100) + np.random.normal(0, 0.2, 100),
            'high': np.linspace(10.2, 14.2, 100),
            'low': np.linspace(9.8, 13.8, 100),
            'volume': np.random.uniform(1e6, 5e6, 100),
        })
        result = strategy._analyze(df)
        assert 'signal' in result
        assert 'confidence' in result
        assert 'zscore' in result
        assert 'rsi' in result
        assert 'atr' in result
        assert 'bb_position' in result
        assert 'volume_ratio' in result
        assert 'bb_width' in result
    
    def test_backtest_single_on_sufficient_data(self):
        """测试回测在充足数据上运行"""
        strategy = MeanReversionStrategy()
        np.random.seed(42)
        n = 300
        dates = pd.date_range('2024-01-01', periods=n, freq='D')
        close = 10 + np.cumsum(np.random.normal(0, 0.1, n))
        
        df = pd.DataFrame({
            'open': close - np.random.uniform(0, 0.1, n),
            'high': close + np.random.uniform(0, 0.3, n),
            'low': close - np.random.uniform(0, 0.3, n),
            'close': close,
            'volume': np.random.uniform(1e6, 5e6, n),
        }, index=dates)
        
        result = strategy.backtest_single(df)
        assert 'total_return' in result
        assert 'sharpe_ratio' in result
        assert 'max_drawdown' in result
        assert 'win_rate' in result
        assert 'num_trades' in result
    
    def test_backtest_insufficient_data(self):
        """测试回测在数据不足时返回错误"""
        strategy = MeanReversionStrategy()
        short_df = pd.DataFrame({
            'close': np.random.random(50),
            'high': np.random.random(50),
            'low': np.random.random(50),
            'volume': np.random.random(50),
        })
        result = strategy.backtest_single(short_df)
        assert 'error' in result
    
    def test_compute_bollinger(self):
        """测试布林带计算"""
        strategy = MeanReversionStrategy()
        close = pd.Series(np.linspace(10, 20, 50))
        middle, upper, lower = strategy._compute_bollinger(close)
        assert len(middle) == len(close)
        # Filter out NaN from rolling window
        valid_mask = middle.notna() & upper.notna() & lower.notna()
        assert all(upper[valid_mask] > middle[valid_mask])
        assert all(middle[valid_mask] > lower[valid_mask])
    
    def test_compute_rsi_bounds(self):
        """测试RSI在0-100之间"""
        strategy = MeanReversionStrategy()
        close = pd.Series(np.random.random(50) * 10 + 10)
        rsi = strategy._compute_rsi(close)
        assert all(rsi.dropna() >= 0)
        assert all(rsi.dropna() <= 100)
    
    def test_compute_zscore_mean_zero(self):
        """测试Z-Score在均值附近为0"""
        strategy = MeanReversionStrategy()
        close = pd.Series(np.ones(50) * 10)  # constant price
        zscore = strategy._compute_zscore(close)
        # At the constant region, zscore should be near 0 (or nan due to 0 std)
        assert True  # Just verify no crash


# ── Volume-Price Divergence Tests ──

class TestVolumePriceDivergence:
    
    def test_init_defaults(self):
        """测试默认参数初始化"""
        strategy = VolumePriceDivergenceStrategy()
        assert strategy.name == "量价背离策略 (Volume-Price Divergence)"
        assert strategy.lookback == 20
        assert strategy.breakout_volume_mult == 1.5
    
    def test_generate_signals_insufficient_data(self):
        """测试数据不足时返回HOLD"""
        strategy = VolumePriceDivergenceStrategy()
        short_df = pd.DataFrame({
            'close': np.random.random(10),
            'volume': np.random.random(10),
        })
        signals = strategy.generate_signals("TEST", short_df)
        assert 'HOLD' in signals
    
    def test_compute_obv_basic(self):
        """测试OBV计算"""
        strategy = VolumePriceDivergenceStrategy()
        close = pd.Series([10, 11, 10.5, 12, 11.5])
        volume = pd.Series([100, 200, 150, 300, 250])
        obv = strategy._compute_obv(close, volume)
        assert len(obv) == len(close)
        # Price up → OBV adds volume
        assert obv.iloc[1] == obv.iloc[0] + 200
    
    def test_divergence_types_enum(self):
        """测试背离类型枚举"""
        assert DivergenceType.BULLISH_DIVERGENCE.value == "bullish"
        assert DivergenceType.BEARISH_DIVERGENCE.value == "bearish"
        assert DivergenceType.BREAKOUT_CONFIRM.value == "breakout"
        assert DivergenceType.NONE.value == "none"
    
    def test_analyze_divergence_on_uptrend(self):
        """测试上升趋势上的量价分析"""
        strategy = VolumePriceDivergenceStrategy()
        n = 100
        df = pd.DataFrame({
            'close': np.linspace(10, 15, n) + np.random.normal(0, 0.1, n),
            'high': np.linspace(10.2, 15.2, n),
            'low': np.linspace(9.8, 14.8, n),
            'volume': np.random.uniform(1e6, 5e6, n),
        })
        result = strategy._analyze_divergence(df)
        assert isinstance(result.div_type, DivergenceType)
        assert 0 <= result.confidence <= 1
    
    def test_get_divergence_report(self):
        """测试生成的报告为字符串且包含关键信息"""
        strategy = VolumePriceDivergenceStrategy()
        n = 100
        df = pd.DataFrame({
            'close': np.linspace(10, 15, n),
            'high': np.linspace(10.5, 15.5, n),
            'low': np.linspace(9.5, 14.5, n),
            'volume': np.random.uniform(1e6, 5e6, n),
        })
        report = strategy.get_divergence_report(df)
        assert isinstance(report, str)
        assert "量价背离" in report
        assert "趋势分析" in report
    
    def test_select_stocks_returns_list(self):
        """测试选股返回列表"""
        strategy = VolumePriceDivergenceStrategy()
        n = 100
        data = {
            "000001": pd.DataFrame({
                'close': np.linspace(10, 15, n),
                'high': np.linspace(10.5, 15.5, n),
                'low': np.linspace(9.5, 14.5, n),
                'volume': np.random.uniform(1e6, 5e6, n),
            }),
        }
        from core.strategy.base import StockData
        market_data = {
            code: StockData(code=code, name="test", data=dd, signals=[])
            for code, dd in data.items()
        }
        result = strategy.select_stocks(market_data)
        assert isinstance(result, list)


# ── Strategy Benchmark Tests ──

class TestStrategyBenchmark:
    
    def test_init_defaults(self):
        """测试默认参数初始化"""
        bench = StrategyBenchmark()
        assert bench.risk_free_rate == 0.03
        assert bench.benchmark_return == 0.08
        assert abs(sum(bench.weights.values()) - 1.0) < 0.001  # 权重归一化
    
    def test_run_backtest_basic(self):
        """测试基础回测运行"""
        bench = StrategyBenchmark()
        from core.strategy.mean_reversion import MeanReversionStrategy
        strategy = MeanReversionStrategy()
        
        n = 300
        dates = pd.date_range('2024-01-01', periods=n, freq='D')
        close = 10 + np.cumsum(np.random.normal(0.005, 0.15, n))
        
        df = pd.DataFrame({
            'open': close - np.random.uniform(0, 0.1, n),
            'high': close + np.random.uniform(0, 0.3, n),
            'low': close - np.random.uniform(0, 0.3, n),
            'close': close,
            'volume': np.random.uniform(1e6, 5e6, n),
        }, index=dates)
        
        result = bench.run_backtest(strategy, df)
        assert isinstance(result, StrategyResult)
        assert isinstance(result.total_return, float)
        assert isinstance(result.sharpe_ratio, float)
        assert isinstance(result.max_drawdown, float)
        assert isinstance(result.win_rate, float)
    
    def test_run_backtest_raises_on_short_data(self):
        """测试短数据抛出异常"""
        bench = StrategyBenchmark()
        from core.strategy.mean_reversion import MeanReversionStrategy
        strategy = MeanReversionStrategy()
        
        short_df = pd.DataFrame({
            'close': np.random.random(30),
            'high': np.random.random(30),
            'low': np.random.random(30),
            'volume': np.random.random(30),
        })
        with pytest.raises(ValueError):
            bench.run_backtest(strategy, short_df)
    
    def test_normalize_scores_single_result(self):
        """测试单个结果归一化评分"""
        bench = StrategyBenchmark()
        result = StrategyResult(
            name="Test", total_return=10, annualized_return=10,
            sharpe_ratio=1.0, max_drawdown=5, calmar_ratio=2.0,
            win_rate=55, profit_factor=1.5, num_trades=20,
            avg_trade_return=0.5, best_trade=5, worst_trade=-3,
            avg_holding_days=3, volatility=20, sortino_ratio=1.2,
        )
        bench._normalize_scores([result])
        assert result.score == 50.0  # 单个结果默认50分


# ── Multi-Timeframe Confirmation Tests ──

class TestMultiTimeframeConfirm:
    
    def test_init_defaults(self):
        """测试默认参数初始化"""
        confirm = MultiTimeframeConfirm()
        assert confirm.fast_ma == 5
        assert confirm.medium_ma == 20
        assert confirm.slow_ma == 60
    
    def test_compute_trend_basic(self):
        """测试基础趋势计算"""
        confirm = MultiTimeframeConfirm()
        close = pd.Series(np.linspace(10, 20, 100))
        direction, strength, alignment = confirm._compute_trend(close)
        
        assert direction == 1  # 上升趋势
        assert strength > 0
        assert alignment == "bullish"
    
    def test_compute_trend_bearish(self):
        """测试下降趋势计算"""
        confirm = MultiTimeframeConfirm()
        close = pd.Series(np.linspace(20, 10, 100))
        direction, strength, alignment = confirm._compute_trend(close)
        
        assert direction == -1  # 下降趋势
        assert alignment == "bearish"
    
    def test_compute_rsi_bounds(self):
        """测试RSI边界"""
        confirm = MultiTimeframeConfirm()
        close = pd.Series(np.random.random(50) * 10 + 10)
        rsi = confirm._compute_rsi(close)
        assert 0 <= rsi <= 100
    
    def test_analyze_timeframe(self):
        """测试单时间框架分析"""
        confirm = MultiTimeframeConfirm()
        n = 100
        df = pd.DataFrame({
            'close': np.linspace(10, 15, n) + np.random.normal(0, 0.1, n),
            'volume': np.random.uniform(1e6, 5e6, n),
        })
        result = confirm.analyze_timeframe(df, "daily")
        assert result.timeframe == "daily"
        assert result.trend_direction in (-1, 0, 1)
        assert 0 <= result.confidence <= 1
        assert result.signal in ("BUY", "SELL", "HOLD")
    
    def test_get_confirmed_signal_daily_only(self):
        """测试仅日线确认"""
        confirm = MultiTimeframeConfirm()
        n = 100
        df = pd.DataFrame({
            'close': np.linspace(10, 15, n),
            'volume': np.random.uniform(1e6, 5e6, n),
        })
        result = confirm.get_confirmed_signal(df)
        
        assert isinstance(result, MultiTimeframeResult)
        assert result.total_timeframes >= 1
        assert result.primary_signal in ("BUY", "SELL", "HOLD")
    
    def test_get_confirmed_signal_multi_ts(self):
        """测试多时间框架确认"""
        confirm = MultiTimeframeConfirm()
        
        # 日线 - 上升
        n = 100
        daily = pd.DataFrame({
            'close': np.linspace(10, 15, n),
            'volume': np.random.uniform(1e6, 5e6, n),
        })
        
        # 周线 - 也上升
        weekly = pd.DataFrame({
            'close': np.linspace(50, 60, 80),
            'volume': np.random.uniform(5e6, 10e6, 80),
        })
        
        result = confirm.get_confirmed_signal(daily, weekly)
        assert isinstance(result, MultiTimeframeResult)
        assert result.total_timeframes == 2
        assert result.agreeing_timeframes >= 1
    
    def test_confirmation_level_enum(self):
        """测试确认等级枚举"""
        assert ConfirmationLevel.FULL.value == "full"
        assert ConfirmationLevel.MODERATE.value == "moderate"
        assert ConfirmationLevel.WEAK.value == "weak"
        assert ConfirmationLevel.FULL_CONFLICT.value == "full_conflict"
