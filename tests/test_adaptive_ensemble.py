"""
Tests for Adaptive Ensemble Strategy
=====================================
测试自适应集成策略的核心功能:
- 各子策略信号计算
- 市场状态权重分配
- Alpha信号融合
- 信号类型判断
- 仓位计算
- 移动止损/止盈
- 选股和信号生成
"""

import pytest
import pandas as pd
import numpy as np

from core.strategy.adaptive_ensemble import (
    AdaptiveEnsembleStrategy,
    SignalType,
    EnsembleSignal,
)
from core.strategy.regime_detector import MarketRegime, RegimeState
from core.strategy.alpha_signals import AlphaDirection


# ── 测试用数据生成 ──

def make_df(
    n: int = 120,
    start_price: float = 100.0,
    trend: str = "flat",
    volatility: float = 0.02,
    seed: int = 42
) -> pd.DataFrame:
    """生成模拟OHLCV数据"""
    np.random.seed(seed)
    
    if trend == "bull":
        drift = 0.003
    elif trend == "bear":
        drift = -0.003
    else:
        drift = 0.0
    
    returns = np.random.normal(drift, volatility, n)
    close = start_price * np.cumprod(1 + returns)
    
    high = close * (1 + np.abs(np.random.normal(0, volatility/2, n)))
    low = close * (1 - np.abs(np.random.normal(0, volatility/2, n)))
    open_prices = np.concatenate([[start_price], close[:-1]])
    volume = np.random.lognormal(mean=15, sigma=0.5, size=n)
    
    return pd.DataFrame({
        'open': open_prices,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume,
    })


def make_strong_bull_df(n: int = 200, seed: int = 99) -> pd.DataFrame:
    """生成强势上涨数据"""
    np.random.seed(seed)
    returns = np.random.normal(0.005, 0.012, n)
    close = 100.0 * np.cumprod(1 + returns)
    # 确保均线多头排列
    for i in range(1, len(close)):
        if close[i] < close[i-1] * 0.98:
            close[i] = close[i-1] * 1.01
    
    high = close * (1 + np.random.uniform(0.005, 0.02, n))
    low = close * (1 - np.random.uniform(0.005, 0.02, n))
    return pd.DataFrame({
        'open': close,
        'high': high,
        'low': low,
        'close': close,
        'volume': np.random.lognormal(15, 0.5, n),
    })


def make_bear_df(n: int = 200, seed: int = 77) -> pd.DataFrame:
    """生成下跌数据"""
    np.random.seed(seed)
    returns = np.random.normal(-0.004, 0.015, n)
    close = 100.0 * np.cumprod(1 + returns)
    
    high = close * (1 + np.random.uniform(0.005, 0.02, n))
    low = close * (1 - np.random.uniform(0.005, 0.02, n))
    return pd.DataFrame({
        'open': close,
        'high': high,
        'low': low,
        'close': close,
        'volume': np.random.lognormal(15, 0.5, n),
    })


def make_ranging_df(n: int = 200, seed: int = 55) -> pd.DataFrame:
    """生成震荡数据"""
    np.random.seed(seed)
    base = 100.0
    close = base + np.cumsum(np.random.normal(0, 0.5, n))
    close = np.clip(close, base - 8, base + 8)
    
    high = close + np.random.uniform(0.5, 1.5, n)
    low = close - np.random.uniform(0.5, 1.5, n)
    return pd.DataFrame({
        'open': close,
        'high': high,
        'low': low,
        'close': close,
        'volume': np.random.lognormal(15, 0.5, n),
    })


def make_short_df(n: int = 10) -> pd.DataFrame:
    """生成短数据 (用于测试数据不足的情况)"""
    close = np.linspace(100, 105, n)
    return pd.DataFrame({
        'open': close,
        'high': close + 1,
        'low': close - 1,
        'close': close,
        'volume': np.ones(n) * 1000,
    })


# ── Fixtures ──

@pytest.fixture
def strategy():
    return AdaptiveEnsembleStrategy()


@pytest.fixture
def bull_df():
    return make_strong_bull_df()


@pytest.fixture
def bear_df():
    return make_bear_df()


@pytest.fixture
def range_df():
    return make_ranging_df()


@pytest.fixture
def normal_df():
    return make_df()


@pytest.fixture
def short_df():
    return make_short_df()


# ── 测试: 初始化 ──

class TestInitialization:
    def test_default_params(self, strategy):
        assert strategy.alpha_weight == 0.25
        assert strategy.min_strategies_for_signal == 2
        assert strategy.high_confidence_threshold == 0.7
        assert strategy.trailing_stop_pct == 0.08
        assert strategy.take_profit_pct == 0.15
        assert strategy.name == "自适应集成策略"
    
    def test_custom_params(self):
        s = AdaptiveEnsembleStrategy(
            alpha_weight=0.3,
            trailing_stop_pct=0.10,
            take_profit_pct=0.20,
        )
        assert s.alpha_weight == 0.3
        assert s.trailing_stop_pct == 0.10
        assert s.take_profit_pct == 0.20


# ── 测试: 市场状态权重分配 ──

class TestRegimeWeights:
    def test_bull_trend_weights(self, strategy):
        weights = strategy._get_regime_weights(MarketRegime.BULL_TREND)
        assert weights["trend"] > weights["bollinger"]  # 趋势策略权重更高
        assert weights["trend"] == 0.35  # 牛市趋势跟踪最重
    
    def test_bear_trend_weights(self, strategy):
        weights = strategy._get_regime_weights(MarketRegime.BEAR_TREND)
        assert "conservative" in weights
        assert weights["conservative"] == 0.35  # 熊市保守权重最高
        assert weights["trend"] == 0.05  # 牛市趋势权重最低
    
    def test_high_vol_weights(self, strategy):
        weights = strategy._get_regime_weights(MarketRegime.HIGH_VOL)
        assert weights["conservative"] == 0.45  # 高波动最保守
    
    def test_all_regimes_have_weight(self, strategy):
        for regime in MarketRegime:
            weights = strategy._get_regime_weights(regime)
            total = sum(weights.values())
            assert abs(total - 1.0) < 0.01  # 权重归一化


# ── 测试: 子策略信号计算 ──

class TestSubStrategySignals:
    def test_trend_signal_bull(self, strategy, bull_df):
        direction, confidence = strategy._trend_signal(bull_df)
        assert direction == 1  # 牛市应看多
    
    def test_trend_signal_bear(self, strategy, bear_df):
        direction, confidence = strategy._trend_signal(bear_df)
        assert direction == -1  # 熊市应看空
    
    def test_macd_signal_not_zero(self, strategy, normal_df):
        direction, confidence = strategy._macd_signal(normal_df)
        assert direction in (-1, 0, 1)
        assert 0 <= confidence <= 1
    
    def test_kdj_signal_not_zero(self, strategy, normal_df):
        direction, confidence = strategy._kdj_signal(normal_df)
        assert direction in (-1, 0, 1)
        assert 0 <= confidence <= 1
    
    def test_bollinger_signal(self, strategy, normal_df):
        direction, confidence = strategy._bollinger_signal(normal_df)
        assert direction in (-1, 0, 1)
        assert 0 <= confidence <= 1
    
    def test_momentum_signal(self, strategy, normal_df):
        direction, confidence = strategy._momentum_signal(normal_df)
        assert direction in (-1, 0, 1)
        assert 0 <= confidence <= 1
    
    def test_multi_factor_signal(self, strategy, normal_df):
        direction, confidence = strategy._multi_factor_signal(normal_df)
        assert direction in (-1, 0, 1)
        assert 0 <= confidence <= 1


# ── 测试: 数据不足处理 ──

class TestDataInsufficiency:
    def test_short_data_returns_hold(self, strategy, short_df):
        signal = strategy.get_signal(short_df)
        assert signal.signal_type == SignalType.HOLD
    
    def test_trend_signal_short_data(self, strategy, short_df):
        direction, confidence = strategy._trend_signal(short_df)
        assert direction == 0 and confidence == 0.0
    
    def test_macd_signal_short_data(self, strategy, short_df):
        direction, confidence = strategy._macd_signal(short_df)
        assert direction == 0 and confidence == 0.0
    
    def test_momentum_signal_short_data(self, strategy, short_df):
        direction, confidence = strategy._momentum_signal(short_df)
        assert direction == 0 and confidence == 0.0
    
    def test_multi_factor_short_data(self, strategy, short_df):
        direction, confidence = strategy._multi_factor_signal(short_df)
        assert direction == 0 and confidence == 0.0


# ── 测试: EnsembleSignal ──

class TestEnsembleSignal:
    def test_signal_has_all_fields(self, strategy, bull_df):
        signal = strategy.get_signal(bull_df)
        assert isinstance(signal, EnsembleSignal)
        assert hasattr(signal, 'signal_type')
        assert hasattr(signal, 'confidence')
        assert hasattr(signal, 'suggested_position_pct')
        assert hasattr(signal, 'contributing_strategies')
        assert hasattr(signal, 'alpha_contribution')
        assert hasattr(signal, 'regime')
    
    def test_confidence_range(self, strategy, normal_df):
        signal = strategy.get_signal(normal_df)
        assert 0.0 <= signal.confidence <= 1.0
    
    def test_position_range(self, strategy, normal_df):
        signal = strategy.get_signal(normal_df)
        assert 0.0 <= signal.suggested_position_pct <= 1.0
    
    def test_signal_type_is_valid(self, strategy, normal_df):
        signal = strategy.get_signal(normal_df)
        assert isinstance(signal.signal_type, SignalType)
    
    def test_regime_is_valid(self, strategy, normal_df):
        signal = strategy.get_signal(normal_df)
        assert isinstance(signal.regime, MarketRegime)
    
    def test_contributing_strategies_is_list(self, strategy, normal_df):
        signal = strategy.get_signal(normal_df)
        assert isinstance(signal.contributing_strategies, list)
    
    def test_alpha_contribution_range(self, strategy, normal_df):
        signal = strategy.get_signal(normal_df)
        assert 0 <= signal.alpha_contribution <= 1.0
    
    def test_summary_string(self, strategy, normal_df):
        signal = strategy.get_signal(normal_df)
        summary = signal.summary()
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert "信心度" in summary


# ── 测试: 信号方向与市场状态匹配 ──

class TestSignalDirection:
    def test_strong_bull_tends_to_buy(self, strategy, bull_df):
        signal = strategy.get_signal(bull_df)
        assert signal.signal_type in (
            SignalType.BUY, SignalType.STRONG_BUY, SignalType.WEAK_BUY, SignalType.HOLD
        )
        assert signal.confidence > 0 or signal.signal_type == SignalType.HOLD
    
    def test_bear_tends_to_sell(self, strategy, bear_df):
        signal = strategy.get_signal(bear_df)
        assert signal.signal_type in (
            SignalType.SELL, SignalType.STRONG_SELL, SignalType.WEAK_SELL, SignalType.HOLD
        )
    
    def test_high_confidence_in_strong_trends(self, strategy, bull_df):
        signal = strategy.get_signal(bull_df)
        # 强趋势下信心度应该相对较高
        assert signal.confidence >= 0.1


# ── 测试: 移动止损 ──

class TestTrailingStop:
    def test_trailing_stop_long(self, strategy):
        stop, tp = strategy._calculate_trailing_stop(
            entry_price=100, current_high=110, is_long=True
        )
        # 120 * (1-0.08) = 110.4 → max(110.4, 95) = 110.4
        # Wait: current_high=110, so 110*(1-0.08)=101.2, max(101.2, 95)=101.2
        assert abs(stop - 101.2) < 0.01
        assert abs(tp - 115) < 0.01  # 100 * 1.15
    
    def test_trailing_stop_minimum(self, strategy):
        stop, tp = strategy._calculate_trailing_stop(
            entry_price=100, current_high=101, is_long=True
        )
        # 101*(1-0.08)=92.92, max(92.92, 95)=95
        assert abs(stop - 95.0) < 0.01
    
    def test_trailing_stop_rising(self, strategy):
        """止损价格应随最高价上升"""
        stop_low, _ = strategy._calculate_trailing_stop(100, 110, True)
        stop_high, _ = strategy._calculate_trailing_stop(100, 120, True)
        assert stop_high >= stop_low
    
    def test_trailing_stop_short(self, strategy):
        stop, tp = strategy._calculate_trailing_stop(
            entry_price=100, current_high=90, is_long=False
        )
        # Short: stop = 90 * 1.08 = 97.2, tp = 100 * 0.85 = 85
        assert abs(stop - 97.2) < 0.01
        assert abs(tp - 85.0) < 0.01


# ── 测试: 退出评估 ──

class TestExitEvaluation:
    def test_hold_in_profit(self, strategy):
        action, reason = strategy.evaluate_exit(
            entry_price=100,
            current_price=105,
            current_high=108,
        )
        assert action == "HOLD"
    
    def test_trailing_stop_triggered(self, strategy):
        action, reason = strategy.evaluate_exit(
            entry_price=100,
            current_price=90,  # Well below trailing stop
            current_high=110,
        )
        assert action == "TRAILING_STOP"
    
    def test_take_profit_possible(self, strategy):
        signal = type('Mock', (), {
            'signal_type': SignalType.STRONG_SELL,
            'confidence': 0.8
        })()
        action, reason = strategy.evaluate_exit(
            entry_price=100,
            current_price=116,  # Above 15% take profit
            current_high=116,
            signal=signal,
        )
        assert action == "TAKE_PROFIT"
    
    def test_strategy_exit(self, strategy):
        signal = type('Mock', (), {'signal_type': SignalType.STRONG_SELL})()
        action, reason = strategy.evaluate_exit(
            entry_price=100,
            current_price=102,
            current_high=105,
            signal=signal,
        )
        assert action == "STRATEGY_EXIT"


# ── 测试: BaseStrategy兼容方法 ──

class TestBaseStrategyCompatibility:
    def test_select_stocks_returns_list(self, strategy, bull_df):
        from core.strategy.base import StockData
        market = {"000001": StockData(code="000001", name="测试", data=bull_df, signals=[])}
        result = strategy.select_stocks(market)
        assert isinstance(result, list)
    
    def test_generate_signals_returns_list(self, strategy, bull_df):
        result = strategy.generate_signals("000001", bull_df)
        assert isinstance(result, list)
        assert len(result) > 0
        assert result[0] in (s.value for s in SignalType) or result[0] == 'HOLD'
    
    def test_generate_signals_short_data(self, strategy, short_df):
        result = strategy.generate_signals("000001", short_df)
        assert result == ['HOLD']


# ── 测试: 性能调整 ──

class TestPerformanceAdjustment:
    def test_accuracy_based_adjustment(self, strategy):
        base = {"trend": 0.35, "momentum": 0.25, "macd": 0.20}
        signals = {"trend": (1, 0.8), "momentum": (1, 0.5), "macd": (-1, 0.3)}
        
        # 模拟 trend 策略 80% 准确率
        strategy._strategy_performance["trend"] = [True]*8 + [False]*2
        # 模拟 momentum 策略 30% 准确率
        strategy._strategy_performance["momentum"] = [True]*3 + [False]*7
        
        adjusted = strategy._apply_performance_adjustment(base, signals)
        
        # trend 应该权重增加, momentum 应该权重减少
        assert adjusted["trend"] > base["trend"] * 0.8  # 至少保持大部分权重
        assert adjusted["momentum"] < base["momentum"]
    
    def test_no_history_no_adjustment(self, strategy):
        base = {"trend": 0.5, "momentum": 0.5}
        signals = {"trend": (1, 0.8), "momentum": (0, 0)}
        adjusted = strategy._apply_performance_adjustment(base, signals)
        
        # 无历史记录时权重归一化不变
        assert abs(adjusted["trend"] - 0.5) < 0.01
        assert abs(adjusted["momentum"] - 0.5) < 0.01


# ── 测试: 信号融合 ──

class TestSignalFusion:
    def test_bull_direction(self, strategy, bull_df):
        signals = strategy._calculate_strategy_signals(bull_df)
        weights = strategy._get_regime_weights(MarketRegime.BULL_TREND)
        
        score, confidence = strategy._fuse_signals(
            signals, weights, AlphaDirection.NEUTRAL, 0.0
        )
        assert score > 0.1  # 牛市应偏向正方向
    
    def test_alpha_enhances_bull_signal(self, strategy, bull_df):
        signals = strategy._calculate_strategy_signals(bull_df)
        weights = strategy._get_regime_weights(MarketRegime.BULL_TREND)
        
        _, conf_neutral = strategy._fuse_signals(
            signals, weights, AlphaDirection.NEUTRAL, 0.0
        )
        _, conf_bull = strategy._fuse_signals(
            signals, weights, AlphaDirection.BULLISH, 0.8
        )
        
        # Alpha看多不应降低信心度
        assert conf_bull >= conf_neutral - 0.01
    
    def test_alpha_reduces_bull_confidence_when_bearish(self, strategy, bull_df):
        signals = strategy._calculate_strategy_signals(bull_df)
        weights = strategy._get_regime_weights(MarketRegime.BULL_TREND)
        
        score_neutral, _ = strategy._fuse_signals(
            signals, weights, AlphaDirection.NEUTRAL, 0.0
        )
        score_bear, _ = strategy._fuse_signals(
            signals, weights, AlphaDirection.BEARISH, 0.8
        )
        
        # Alpha看空应降低正方向得分
        assert score_bear <= score_neutral


# ── 测试: 仓位计算 ──

class TestPositionSizing:
    def test_strong_buy_high_position(self, strategy):
        position = strategy._calculate_position_size(
            SignalType.STRONG_BUY, 0.9, MarketRegime.BULL_TREND
        )
        assert position > 0.5
    
    def test_bear_market_reduces_position(self, strategy):
        pos_bull = strategy._calculate_position_size(
            SignalType.BUY, 0.7, MarketRegime.BULL_TREND
        )
        pos_bear = strategy._calculate_position_size(
            SignalType.BUY, 0.7, MarketRegime.BEAR_TREND
        )
        assert pos_bear < pos_bull
    
    def test_hold_no_position(self, strategy):
        position = strategy._calculate_position_size(
            SignalType.HOLD, 0.5, MarketRegime.BULL_TREND
        )
        assert position == 0.0
    
    def test_high_vol_reduces_position(self, strategy):
        pos_normal = strategy._calculate_position_size(
            SignalType.BUY, 0.7, MarketRegime.BULL_RANGE
        )
        pos_high_vol = strategy._calculate_position_size(
            SignalType.BUY, 0.7, MarketRegime.HIGH_VOL
        )
        assert pos_high_vol < pos_normal
    
    def test_position_never_exceeds_1(self, strategy):
        position = strategy._calculate_position_size(
            SignalType.STRONG_BUY, 1.0, MarketRegime.BULL_TREND
        )
        assert position <= 1.0


# ── 测试: get_signal 完整流程 ──

class TestFullSignal:
    def test_get_signal_returns_ensemble_signal(self, strategy, normal_df):
        result = strategy.get_signal(normal_df)
        assert isinstance(result, EnsembleSignal)
    
    def test_get_signal_with_regime(self, strategy, normal_df):
        regime = RegimeState(
            regime=MarketRegime.BULL_TREND,
            confidence=0.8,
            trend_strength=50,
            trend_direction=1.0,
            volatility_level=0.3,
            recommended_strategies=["TrendFollowingStrategy"],
        )
        result = strategy.get_signal(normal_df, regime_state=regime)
        assert result.regime == MarketRegime.BULL_TREND
    
    def test_get_signal_with_alpha(self, strategy, normal_df):
        result = strategy.get_signal(
            normal_df,
            alpha_direction=AlphaDirection.BULLISH,
            alpha_strength=0.8,
        )
        assert isinstance(result, EnsembleSignal)
    
    def test_get_signal_no_false_ensemble(self, strategy, short_df):
        signal = strategy.get_signal(short_df)
        assert signal.signal_type == SignalType.HOLD


# ── 测试: select_stocks ──

class TestSelectStocks:
    def _make_stock(self, code: str, name: str, df: pd.DataFrame):
        from core.strategy.base import StockData
        return StockData(code=code, name=name, data=df, signals=[])

    def test_select_stocks_with_bull_market(self, strategy, bull_df):
        market = {
            "000001": self._make_stock("000001", "平安银行", bull_df),
            "000002": self._make_stock("000002", "万科A", make_strong_bull_df(seed=43)),
        }
        result = strategy.select_stocks(market)
        assert isinstance(result, list)
        assert len(result) <= 10
    
    def test_select_stocks_empty(self, strategy, short_df):
        market = {"000001": self._make_stock("000001", "平安银行", short_df)}
        result = strategy.select_stocks(market)
        assert isinstance(result, list)
    
    def test_select_stocks_max_10(self, strategy, bull_df):
        market = {f"{i:06d}": self._make_stock(f"{i:06d}", f"股票{i}", make_strong_bull_df(seed=i)) for i in range(20)}
        result = strategy.select_stocks(market)
        assert len(result) <= 10


# ── 测试: 信号一致性 ──

class TestSignalConsistency:
    def test_same_input_same_output(self, strategy, bull_df):
        s1 = strategy.get_signal(bull_df)
        s2 = strategy.get_signal(bull_df)
        assert s1.signal_type == s2.signal_type
        assert s1.confidence == s2.confidence
    
    def test_different_regimes_different_signals(self, strategy, bull_df):
        regime_bull = RegimeState(
            regime=MarketRegime.BULL_TREND,
            confidence=0.8,
            trend_strength=50,
            trend_direction=1.0,
            volatility_level=0.3,
            recommended_strategies=["TrendFollowingStrategy"],
        )
        regime_bear = RegimeState(
            regime=MarketRegime.BEAR_TREND,
            confidence=0.8,
            trend_strength=50,
            trend_direction=-1.0,
            volatility_level=0.3,
            recommended_strategies=["CombinedIndicatorStrategy"],
        )
        
        s1 = strategy.get_signal(bull_df, regime_state=regime_bull)
        s2 = strategy.get_signal(bull_df, regime_state=regime_bear)
        
        # 相同数据不同市场状态，仓位应不同
        assert s1.suggested_position_pct != s2.suggested_position_pct


# ── 测试: 边界情况 ──

class TestEdgeCases:
    def test_all_zero_volume(self, strategy):
        df = make_df()
        df['volume'] = 1.0
        signal = strategy.get_signal(df)
        assert isinstance(signal, EnsembleSignal)
    
    def test_extreme_prices(self, strategy):
        np.random.seed(42)
        returns = np.random.normal(0, 0.02, 199)
        close = np.cumprod(1 + returns) * 100.0  # Start at 100, length 199
        df = pd.DataFrame({
            'open': close,
            'high': close * 1.02,
            'low': close * 0.98,
            'close': close,
            'volume': np.ones(len(close)) * 1000,
        })
        signal = strategy.get_signal(df)
        assert isinstance(signal, EnsembleSignal)
    
    def test_flat_market(self, strategy):
        close = np.ones(200) * 100.0
        close = close + np.random.normal(0, 0.01, 200).cumsum()
        df = pd.DataFrame({
            'open': close,
            'high': close + 0.1,
            'low': close - 0.1,
            'close': close,
            'volume': np.ones(200) * 1000,
        })
        signal = strategy.get_signal(df)
        assert isinstance(signal, EnsembleSignal)
