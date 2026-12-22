#!/usr/bin/env python
"""Tests for SignalConfidenceCalculator"""
import sys
sys.path.insert(0, '.')

import pytest
import pandas as pd
import numpy as np
from signals.signal_confidence_calculator import SignalConfidenceCalculator


class TestSignalConfidenceCalculator:
    """Test signal confidence calculation"""

    @pytest.fixture
    def calculator(self):
        """Create a calculator instance"""
        return SignalConfidenceCalculator()

    @pytest.fixture
    def sample_data(self):
        """Create sample OHLCV data"""
        np.random.seed(42)
        dates = pd.date_range('2024-01-01', periods=30, freq='D')
        base_price = 100
        prices = base_price + np.cumsum(np.random.randn(30) * 2)
        volumes = np.random.randint(1000000, 5000000, size=30)
        return pd.DataFrame({
            'open': prices - 1,
            'high': prices + 2,
            'low': prices - 2,
            'close': prices,
            'volume': volumes
        }, index=dates)

    def test_initialization(self):
        """Test calculator initializes with correct defaults"""
        calc = SignalConfidenceCalculator()
        assert calc.min_data_points == 20
        assert calc.volume_weight == 0.3
        assert calc.trend_weight == 0.3
        assert calc.momentum_weight == 0.4

    def test_initialization_custom_weights(self):
        """Test calculator accepts custom weights"""
        calc = SignalConfidenceCalculator(
            volume_weight=0.2,
            trend_weight=0.4,
            momentum_weight=0.4
        )
        assert calc.volume_weight == 0.2
        assert calc.trend_weight == 0.4
        assert calc.momentum_weight == 0.4

    def test_hold_signal_returns_05(self, calculator, sample_data):
        """HOLD signals should always return 0.5 confidence"""
        confidence = calculator.calculate_confidence(sample_data, 'HOLD')
        assert confidence == 0.5

    def test_insufficient_data(self, calculator):
        """Should return 0.5 when insufficient data"""
        short_data = pd.DataFrame({
            'close': [100, 101, 102],
            'volume': [1000, 1100, 1200]
        })
        confidence = calculator.calculate_confidence(short_data, 'BUY')
        assert confidence == 0.5

    def test_buy_signal_returns_between_0_and_1(self, calculator, sample_data):
        """BUY signal should return confidence between 0 and 1"""
        confidence = calculator.calculate_confidence(sample_data, 'BUY')
        assert 0.0 <= confidence <= 1.0

    def test_sell_signal_returns_between_0_and_1(self, calculator, sample_data):
        """SELL signal should return confidence between 0 and 1"""
        confidence = calculator.calculate_confidence(sample_data, 'SELL')
        assert 0.0 <= confidence <= 1.0

    def test_batch_calculate(self, calculator):
        """Test batch calculation of multiple signals"""
        signals = {
            '600519': ['BUY'],
            '000858': ['SELL'],
            '601318': ['HOLD']
        }
        results = calculator.batch_calculate(signals)
        
        assert len(results) == 3
        assert '600519' in results
        assert '000858' in results
        assert '601318' in results
        assert results['601318'] == 0.5  # HOLD is always 0.5

    def test_batch_calculate_with_empty_signals(self, calculator):
        """Test batch calculation handles empty signals"""
        signals = {
            '600519': [],
            '000858': None
        }
        results = calculator.batch_calculate(signals)
        
        assert len(results) == 2
        assert results['600519'] == 0.5  # empty list -> HOLD -> 0.5

    def test_volume_confidence_normal(self, calculator, sample_data):
        """Test volume confidence with normal volume"""
        score = calculator._volume_confidence(sample_data)
        assert 0.0 <= score <= 1.0

    def test_volume_confidence_no_volume_column(self, calculator):
        """Test volume confidence when volume column missing"""
        data = pd.DataFrame({'close': [100, 101, 102, 103, 104]})
        score = calculator._volume_confidence(data)
        assert score == 0.5

    def test_trend_confidence_buy_uptrend(self, calculator):
        """Test trend confidence for BUY in uptrend"""
        dates = pd.date_range('2024-01-01', periods=25, freq='D')
        # Uptrend: recent prices higher than older prices
        prices = [100 + i * 2 for i in range(25)]
        df = pd.DataFrame({'close': prices}, index=dates)
        
        score = calculator._trend_confidence(df, 'BUY')
        assert score > 0.5  # Uptrend supports BUY

    def test_trend_confidence_sell_downtrend(self, calculator):
        """Test trend confidence for SELL in downtrend"""
        dates = pd.date_range('2024-01-01', periods=25, freq='D')
        # Downtrend: recent prices lower than older prices
        prices = [100 - i * 2 for i in range(25)]
        df = pd.DataFrame({'close': prices}, index=dates)
        
        score = calculator._trend_confidence(df, 'SELL')
        assert score > 0.5  # Downtrend supports SELL

    def test_momentum_confidence_buy_positive_momentum(self, calculator):
        """Test momentum confidence for BUY with positive momentum"""
        dates = pd.date_range('2024-01-01', periods=10, freq='D')
        # Positive momentum: increasing prices
        prices = [100 + i * 3 for i in range(10)]
        df = pd.DataFrame({'close': prices}, index=dates)
        
        score = calculator._momentum_confidence(df, 'BUY')
        assert score >= 0.5

    def test_momentum_confidence_sell_negative_momentum(self, calculator):
        """Test momentum confidence for SELL with negative momentum"""
        dates = pd.date_range('2024-01-01', periods=10, freq='D')
        # Negative momentum: decreasing prices
        prices = [100 - i * 3 for i in range(10)]
        df = pd.DataFrame({'close': prices}, index=dates)
        
        score = calculator._momentum_confidence(df, 'SELL')
        assert score >= 0.5

    def test_confidence_capped_at_1(self, calculator):
        """Test confidence is capped at 1.0"""
        # Create very strong signal
        dates = pd.date_range('2024-01-01', periods=50, freq='D')
        prices = [100 + i * 5 for i in range(50)]  # Strong uptrend
        volumes = [10000000 for _ in range(50)]  # High volume
        df = pd.DataFrame({'close': prices, 'volume': volumes}, index=dates)
        
        confidence = calculator.calculate_confidence(df, 'BUY')
        assert confidence <= 1.0

    def test_confidence_capped_at_0(self, calculator):
        """Test confidence is capped at 0.0"""
        # Create very weak signal
        dates = pd.date_range('2024-01-01', periods=50, freq='D')
        prices = [100 - i * 5 for i in range(50)]  # Strong downtrend
        volumes = [100 for _ in range(50)]  # Very low volume
        df = pd.DataFrame({'close': prices, 'volume': volumes}, index=dates)
        
        # For BUY in downtrend, score should be low but not negative
        confidence = calculator.calculate_confidence(df, 'BUY')
        assert confidence >= 0.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
