"""
Tests for StockSelector integration with SignalConfidenceCalculator
"""
import sys
import os
# Fix: ensure project root is in path before standard library selectors is loaded
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from stock_selectors.stock_selector import StockSelector
from signals.signal_confidence_calculator import SignalConfidenceCalculator


class TestStockSelectorConfidenceIntegration:
    """Test confidence score integration in StockSelector"""

    @pytest.fixture
    def mock_data(self):
        """Create mock stock data for testing"""
        np.random.seed(42)
        dates = pd.date_range('2024-01-01', periods=50, freq='D')
        base_price = 100
        prices = base_price + np.cumsum(np.random.randn(50) * 2)
        volumes = np.random.randint(1000000, 5000000, size=50)
        return pd.DataFrame({
            'open': prices - 1,
            'high': prices + 2,
            'low': prices - 2,
            'close': prices,
            'volume': volumes
        }, index=dates)

    @pytest.fixture
    def selector(self):
        """Create a StockSelector instance"""
        return StockSelector(top_n=20)

    def test_selector_has_confidence_calculator(self, selector):
        """StockSelector should have a confidence calculator"""
        assert hasattr(selector, 'confidence_calculator')
        assert isinstance(selector.confidence_calculator, SignalConfidenceCalculator)

    def test_add_confidence_scores_adds_field(self, selector, mock_data):
        """_add_confidence_scores should add confidence field"""
        candidates = [{'code': '600519', 'strength': 5.0}]
        stock_data = {'600519': mock_data}
        
        result = selector._add_confidence_scores(candidates, stock_data, 'BUY')
        
        assert 'confidence' in result[0]
        assert isinstance(result[0]['confidence'], float)
        assert 0.0 <= result[0]['confidence'] <= 1.0

    def test_add_confidence_scores_handles_missing_data(self, selector):
        """_add_confidence_scores should handle missing stock data"""
        candidates = [{'code': '600519', 'strength': 5.0}]
        stock_data = {}  # No data for the stock
        
        result = selector._add_confidence_scores(candidates, stock_data, 'BUY')
        
        # Should default to 0.5 confidence when no data
        assert result[0]['confidence'] == 0.5

    def test_add_confidence_scores_with_multiple_candidates(self, selector, mock_data):
        """_add_confidence_scores should add confidence to all candidates"""
        candidates = [
            {'code': '600519', 'strength': 5.0},
            {'code': '000858', 'strength': 3.0},
            {'code': '601318', 'strength': 2.0}
        ]
        stock_data = {
            '600519': mock_data,
            '000858': mock_data.copy(),
            '601318': mock_data.copy()
        }
        
        result = selector._add_confidence_scores(candidates, stock_data, 'BUY')
        
        assert len(result) == 3
        for r in result:
            assert 'confidence' in r
            assert 0.0 <= r['confidence'] <= 1.0

    @patch('stock_selectors.stock_selector.fetch_historical_data')
    @patch('stock_selectors.stock_selector.get_index_components')
    @patch('stock_selectors.stock_selector.fetch_stock_names')
    def test_select_by_trend_includes_confidence(
        self, mock_names, mock_components, mock_fetch, selector, mock_data
    ):
        """select_by_trend should include confidence scores"""
        mock_components.return_value = ['600519', '000858']
        mock_names.return_value = {'600519': '贵州茅台', '000858': '五粮液'}
        
        # Return uptrend data
        uptrend_data = mock_data.copy()
        uptrend_data['close'] = np.linspace(100, 150, 50)  # Strong uptrend
        
        mock_fetch.return_value = uptrend_data
        
        result = selector.select_by_trend()
        
        if len(result) > 0:
            assert 'confidence' in result[0]
            assert 'strength' in result[0]
            assert 0.0 <= result[0]['confidence'] <= 1.0

    @patch('stock_selectors.stock_selector.fetch_historical_data')
    @patch('stock_selectors.stock_selector.get_index_components')
    @patch('stock_selectors.stock_selector.fetch_stock_names')
    def test_select_by_volume_includes_confidence(
        self, mock_names, mock_components, mock_fetch, selector, mock_data
    ):
        """select_by_volume should include confidence scores"""
        mock_components.return_value = ['600519', '000858']
        mock_names.return_value = {'600519': '贵州茅台', '000858': '五粮液'}
        
        # Return high volume data
        high_volume_data = mock_data.copy()
        high_volume_data['volume'] = np.linspace(5000000, 10000000, 50)  # Increasing volume
        
        mock_fetch.return_value = high_volume_data
        
        result = selector.select_by_volume()
        
        if len(result) > 0:
            assert 'confidence' in result[0]
            assert 'volume_ratio' in result[0]

    @patch('stock_selectors.stock_selector.fetch_historical_data')
    @patch('stock_selectors.stock_selector.get_index_components')
    @patch('stock_selectors.stock_selector.fetch_stock_names')
    def test_select_by_momentum_includes_confidence(
        self, mock_names, mock_components, mock_fetch, selector, mock_data
    ):
        """select_by_momentum should include confidence scores"""
        mock_components.return_value = ['600519', '000858']
        mock_names.return_value = {'600519': '贵州茅台', '000858': '五粮液'}
        
        # Return positive momentum data
        momentum_data = mock_data.copy()
        momentum_data['close'] = np.linspace(100, 130, 50)  # Positive momentum
        
        mock_fetch.return_value = momentum_data
        
        result = selector.select_by_momentum()
        
        if len(result) > 0:
            assert 'confidence' in result[0]
            assert 'momentum' in result[0]

    def test_confidence_calculation_uses_buy_signal(self, selector, mock_data):
        """Confidence should be calculated for BUY signal by default"""
        candidates = [{'code': '600519'}]
        stock_data = {'600519': mock_data}
        
        with patch.object(
            selector.confidence_calculator, 
            'calculate_confidence', 
            wraps=selector.confidence_calculator.calculate_confidence
        ) as mock_calc:
            selector._add_confidence_scores(candidates, stock_data, 'BUY')
            mock_calc.assert_called_once()
            call_args = mock_calc.call_args
            assert call_args[0][1] == 'BUY'  # signal parameter

    def test_confidence_value_is_reasonable(self, selector, mock_data):
        """Confidence values should be reasonable for known patterns"""
        # Uptrend with high volume should give high confidence for BUY
        uptrend_data = mock_data.copy()
        uptrend_data['close'] = np.linspace(100, 150, 50)
        uptrend_data['volume'] = np.linspace(5000000, 10000000, 50)
        
        candidates = [{'code': '600519'}]
        stock_data = {'600519': uptrend_data}
        
        result = selector._add_confidence_scores(candidates, stock_data, 'BUY')
        
        # In uptrend with volume increase, confidence should be above 0.5
        assert result[0]['confidence'] >= 0.5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
