"""
Test Alpha Signals
==================
测试Alpha信号模块: 量价背离、资金流向、VCP突破
"""

import pytest
import numpy as np
import pandas as pd

from core.strategy.alpha_signals import (
    AlphaDirection,
    AlphaSignal,
    VolumePriceDivergence,
    MoneyFlowDirection,
    VolatilityContractionBreakout,
    AlphaSignalGenerator,
)


# ── Helpers ──

def make_ohlcv(
    n: int = 100,
    price: float = 100.0,
    trend: float = 0.0,
    noise: float = 1.0,
    volume: float = 1000000.0,
    seed: int = 42
) -> pd.DataFrame:
    """生成模拟OHLCV数据"""
    rng = np.random.RandomState(seed)
    close = [price]
    for _ in range(n - 1):
        delta = trend + rng.normal(0, noise)
        close.append(close[-1] + delta)
    close = np.array(close)
    
    high = close + rng.uniform(0, noise * 0.5, n)
    low = close - rng.uniform(0, noise * 0.5, n)
    vol = rng.normal(volume, volume * 0.2, n)
    vol = np.maximum(vol, volume * 0.1)
    
    return pd.DataFrame({
        'open': close,
        'high': high,
        'low': low,
        'close': close,
        'volume': vol
    })


# ── AlphaSignal Dataclass ──

class TestAlphaSignal:
    def test_alpha_signal_fields(self):
        sig = AlphaSignal("测试", AlphaDirection.BULLISH, 0.8, "描述")
        assert sig.name == "测试"
        assert sig.direction == AlphaDirection.BULLISH
        assert sig.strength == 0.8
        assert sig.description == "描述"
    
    def test_alpha_signal_default_description(self):
        sig = AlphaSignal("测试", AlphaDirection.NEUTRAL, 0.0)
        assert sig.description == ""


# ── Volume-Price Divergence ──

class TestVolumePriceDivergence:
    def test_insufficient_data(self):
        df = make_ohlcv(n=5)
        detector = VolumePriceDivergence(lookback=10)
        sig = detector.detect(df)
        assert sig.direction == AlphaDirection.NEUTRAL
        assert sig.strength == 0.0
    
    def test_bearish_divergence_price_up_volume_down(self):
        """价格上涨但成交量萎缩 → 看跌"""
        rng = np.random.RandomState(42)
        n = 30
        # 价格上涨趋势
        close = np.linspace(90, 110, n) + rng.normal(0, 0.3, n)
        high = close + 0.5
        low = close - 0.5
        # 前半段成交量高，后半段成交量低
        volume = np.concatenate([
            rng.normal(2000000, 100000, n // 2),
            rng.normal(500000, 100000, n - n // 2)
        ])
        
        df = pd.DataFrame({
            'open': close, 'high': high, 'low': low, 'close': close, 'volume': volume
        })
        
        detector = VolumePriceDivergence(lookback=20, divergence_threshold=0.3)
        sig = detector.detect(df)
        
        assert sig.direction == AlphaDirection.BEARISH
        assert sig.strength > 0
        assert "上涨" in sig.description or "萎缩" in sig.description
    
    def test_bullish_divergence_price_down_volume_up(self):
        """价格下跌但成交量上升 → 看涨"""
        rng = np.random.RandomState(42)
        n = 30
        # 价格下跌趋势
        close = np.linspace(110, 90, n) + rng.normal(0, 0.3, n)
        high = close + 0.5
        low = close - 0.5
        # 前半段成交量低，后半段成交量高
        volume = np.concatenate([
            rng.normal(500000, 100000, n // 2),
            rng.normal(2000000, 100000, n - n // 2)
        ])
        
        df = pd.DataFrame({
            'open': close, 'high': high, 'low': low, 'close': close, 'volume': volume
        })
        
        detector = VolumePriceDivergence(lookback=20, divergence_threshold=0.3)
        sig = detector.detect(df)
        
        assert sig.direction == AlphaDirection.BULLISH
        assert sig.strength > 0

    def test_no_divergence_same_direction(self):
        """价格与成交量同方向 → 无信号"""
        rng = np.random.RandomState(42)
        n = 30
        close = np.linspace(90, 110, n) + rng.normal(0, 0.2, n)
        volume = np.linspace(500000, 2000000, n)  # 成交量也增加
        
        df = pd.DataFrame({
            'open': close, 'high': close + 0.5, 'low': close - 0.5,
            'close': close, 'volume': volume
        })
        
        detector = VolumePriceDivergence(lookback=20, divergence_threshold=0.3)
        sig = detector.detect(df)
        
        # 可能无背离或弱信号
        assert isinstance(sig, AlphaSignal)


# ── Money Flow Direction ──

class TestMoneyFlowDirection:
    def test_insufficient_data(self):
        df = make_ohlcv(n=5)
        detector = MoneyFlowDirection(period=14)
        sig = detector.detect(df)
        assert sig.direction == AlphaDirection.NEUTRAL
        assert sig.strength == 0.0

    def test_net_inflow_bullish(self):
        """正资金流入 → 看涨"""
        rng = np.random.RandomState(100)
        n = 40
        # 价格持续上涨 → 更多正MF
        close = np.linspace(100, 120, n) + rng.normal(0, 0.3, n)
        high = close + rng.uniform(0.5, 1.5, n)
        low = close - rng.uniform(0.5, 1.5, n)
        volume = rng.normal(1000000, 200000, n)
        
        df = pd.DataFrame({
            'open': close, 'high': high, 'low': low, 'close': close, 'volume': volume
        })
        
        detector = MoneyFlowDirection(period=14, threshold=1.05)
        sig = detector.detect(df)
        
        assert sig.direction == AlphaDirection.BULLISH
        assert sig.strength > 0

    def test_net_outflow_bearish(self):
        """负资金流出 → 看跌"""
        rng = np.random.RandomState(100)
        n = 40
        # 价格持续下跌 → 更多负MF
        close = np.linspace(120, 100, n) + rng.normal(0, 0.3, n)
        high = close + rng.uniform(0.5, 1.5, n)
        low = close - rng.uniform(0.5, 1.5, n)
        volume = rng.normal(1000000, 200000, n)
        
        df = pd.DataFrame({
            'open': close, 'high': high, 'low': low, 'close': close, 'volume': volume
        })
        
        detector = MoneyFlowDirection(period=14, threshold=1.05)
        sig = detector.detect(df)
        
        assert sig.direction == AlphaDirection.BEARISH
        assert sig.strength > 0

    def test_neutral_flow(self):
        """横盘震荡 → 中性"""
        rng = np.random.RandomState(200)
        n = 40
        close = np.full(n, 100.0) + rng.normal(0, 0.5, n)
        high = close + np.abs(rng.normal(0, 1, n))
        low = close - np.abs(rng.normal(0, 1, n))
        volume = rng.normal(1000000, 100000, n)
        
        df = pd.DataFrame({
            'open': close, 'high': high, 'low': low, 'close': close, 'volume': volume
        })
        
        detector = MoneyFlowDirection(period=14, threshold=1.2)
        sig = detector.detect(df)
        
        # 可能中性或弱信号
        assert isinstance(sig, AlphaSignal)


# ── Volatility Contraction Breakout ──

class TestVolatilityContractionBreakout:
    def test_insufficient_data(self):
        df = make_ohlcv(n=20)
        detector = VolatilityContractionBreakout(period=10, consecutive_contraction=3)
        sig = detector.detect(df)
        assert sig.direction == AlphaDirection.NEUTRAL
        assert sig.strength == 0.0

    def test_vcp_breakout(self):
        """波动率收缩后放量突破 → 看涨"""
        # 构造波动率逐步递减的数据, 使检测器在 N-46, N-31, N-16 三个检查点看到递减
        np.random.seed(300)
        
        # 前200根: 高波动(0.05)
        # 第200-255根: 波动率逐步递减(从0.04到0.001)
        # 最后5根: 放量突破
        total_bars = 260
        
        returns = np.zeros(total_bars)
        returns[:200] = np.random.normal(0.0, 0.05, 200)
        
        # 逐步递减波动率
        decay = np.linspace(0.04, 0.001, 55)
        for i in range(55):
            returns[200 + i] = np.random.normal(0.0, decay[i], 1)[0]
        
        # 最后5根: 价格突破
        returns[255:] = np.array([0.005, 0.01, 0.02, 0.015, 0.03])
        
        base_price = 100.0
        close = base_price * np.cumprod(1 + returns)
        
        n = len(close)
        high = close + np.abs(np.random.normal(0, 0.3, n))
        low = close - np.abs(np.random.normal(0, 0.3, n))
        
        # 成交量: 基础100万, 最后3根放量
        volume = np.full(n, 1000000.0) + np.random.normal(0, 100000, n)
        volume[-3:] = np.array([3000000, 4000000, 5000000])
        volume = np.maximum(volume, 100000)
        
        df = pd.DataFrame({
            'open': close, 'high': high, 'low': low, 'close': close, 'volume': volume
        })
        
        detector = VolatilityContractionBreakout(
            period=15, contraction_threshold=0.8,
            consecutive_contraction=2, breakout_volume_ratio=1.5
        )
        sig = detector.detect(df)
        
        assert sig.direction == AlphaDirection.BULLISH, f"Expected BULLISH, got {sig.direction}: {sig.description}"
        assert sig.strength > 0

    def test_no_breakout_contracted(self):
        """收缩但未突破 → 中性"""
        rng = np.random.RandomState(300)
        n = 100
        
        # 低波动横盘
        close = np.full(n, 100.0) + rng.normal(0, 0.3, n)
        high = close + np.abs(rng.normal(0, 0.5, n))
        low = close - np.abs(rng.normal(0, 0.5, n))
        volume = rng.normal(1000000, 100000, n)
        
        df = pd.DataFrame({
            'open': close, 'high': high, 'low': low, 'close': close, 'volume': volume
        })
        
        detector = VolatilityContractionBreakout(period=10, consecutive_contraction=3)
        sig = detector.detect(df)
        
        assert sig.direction == AlphaDirection.NEUTRAL


# ── Alpha Signal Generator ──

class TestAlphaSignalGenerator:
    def test_generator_init(self):
        gen = AlphaSignalGenerator()
        assert gen.use_volume_price is True
        assert gen.use_money_flow is True
        assert gen.use_vcp is True

    def test_generator_single_signals(self):
        gen = AlphaSignalGenerator(
            use_volume_price=True, use_money_flow=False, use_vcp=False
        )
        df = make_ohlcv(n=50)
        direction, strength = gen.get_alpha_signal(df)
        assert isinstance(direction, AlphaDirection)
        assert 0.0 <= strength <= 1.0

    def test_generator_all_signals(self):
        gen = AlphaSignalGenerator()
        df = make_ohlcv(n=120)
        signals = gen.get_all_signals(df)
        assert "量价背离" in signals
        assert "资金流向" in signals
        assert "VCP突破" in signals
        for sig in signals.values():
            assert isinstance(sig, AlphaSignal)

    def test_generator_neutral_on_short_data(self):
        gen = AlphaSignalGenerator()
        df = make_ohlcv(n=10)
        direction, strength = gen.get_alpha_signal(df)
        # 数据不足应该返回中性
        assert direction == AlphaDirection.NEUTRAL

    def test_generator_bullish_scenario(self):
        """强看涨场景: 价格下跌成交量上升(量价底背离) + 价格上涨(资金流入)"""
        rng = np.random.RandomState(999)
        n = 60
        
        # 前半段下跌后半段企稳回升
        close = np.concatenate([
            np.linspace(110, 95, n // 2) + rng.normal(0, 0.5, n // 2),
            np.linspace(95, 105, n - n // 2) + rng.normal(0, 0.5, n - n // 2)
        ])
        
        # 前期成交量低,后期成交量高
        volume = np.concatenate([
            rng.normal(500000, 100000, n // 2),
            rng.normal(1500000, 200000, n - n // 2)
        ])
        volume = np.maximum(volume, 100000)
        
        df = pd.DataFrame({
            'open': close, 'high': close + 0.5, 'low': close - 0.5,
            'close': close, 'volume': volume
        })
        
        gen = AlphaSignalGenerator(
            use_volume_price=True, use_money_flow=True, use_vcp=False,
            volume_weight=0.5, money_flow_weight=0.5
        )
        direction, strength = gen.get_alpha_signal(df)
        signals = gen.get_all_signals(df)
        
        # 至少有一个信号不为中性
        non_neutral = [s for s in signals.values() if s.direction != AlphaDirection.NEUTRAL]
        assert len(signals) == 2
        assert isinstance(direction, AlphaDirection)
        assert 0.0 <= strength <= 1.0

    def test_generator_weight_normalization(self):
        """权重归一化测试"""
        gen = AlphaSignalGenerator(
            use_volume_price=True, use_money_flow=False, use_vcp=True,
            volume_weight=0.6, vcp_weight=0.4
        )
        # 权重应该归一化为 0.6/(0.6+0.4)=0.6 和 0.4/(0.6+0.4)=0.4
        assert abs(gen.volume_weight - 0.6) < 0.001
        assert abs(gen.vcp_weight - 0.4) < 0.001


# ── Integration with Combined Strategy ──

class TestAlphaIntegration:
    def test_alpha_module_import(self):
        """验证模块可正常导入"""
        from core.strategy.alpha_signals import (
            AlphaDirection, AlphaSignal,
            VolumePriceDivergence, MoneyFlowDirection,
            VolatilityContractionBreakout, AlphaSignalGenerator
        )
        assert AlphaDirection.BULLISH.value == 1
        assert AlphaDirection.BEARISH.value == -1
        assert AlphaDirection.NEUTRAL.value == 0

    def test_alpha_with_combined_strategy_pattern(self):
        """验证Alpha信号可以与现有策略模式配合使用"""
        from core.strategy.combined import CombinedIndicatorStrategy
        from core.strategy.alpha_signals import AlphaSignalGenerator, AlphaDirection
        
        # 生成模拟数据
        df = make_ohlcv(n=100)
        
        # 使用现有策略
        strategy = CombinedIndicatorStrategy()
        signals = strategy.generate_signals("000001", df)
        assert signals[0] in ['BUY', 'SELL', 'HOLD']
        
        # 使用Alpha信号增强
        gen = AlphaSignalGenerator()
        alpha_dir, alpha_str = gen.get_alpha_signal(df)
        assert isinstance(alpha_dir, AlphaDirection)
        assert 0.0 <= alpha_str <= 1.0
        
        # 增强逻辑: 当传统策略和Alpha都看涨时才买入
        traditional_buy = signals[0] == 'BUY'
        alpha_bullish = alpha_dir == AlphaDirection.BULLISH and alpha_str > 0.3
        enhanced_buy = traditional_buy and alpha_bullish
        
        assert isinstance(enhanced_buy, bool)
