"""
测试基本面分析与选股系统集成
"""

import sys
import os
# Fix: ensure project root is in path before standard library selectors is loaded
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import pytest
from unittest.mock import patch, MagicMock
from stock_selectors.stock_selector import StockSelector
from data.financial_data import (
    FundamentalScore,
    ValuationMetrics,
    FundamentalScorer
)


class TestStockSelectorFundamental:
    """测试 StockSelector 的基本面选股功能"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.selector = StockSelector(top_n=50)

    def test_select_by_fundamental_returns_list(self):
        """测试 select_by_fundamental 返回列表"""
        # Mock the get_top_fundamental_stocks to avoid network calls
        mock_scores = [
            FundamentalScore(
                code="000001",
                name="平安银行",
                total_score=75.5,
                profitability_score=80.0,
                growth_score=70.0,
                valuation_score=75.0,
                risk_score=77.0,
                rank=1
            ),
            FundamentalScore(
                code="000002",
                name="万科A",
                total_score=70.0,
                profitability_score=75.0,
                growth_score=65.0,
                valuation_score=70.0,
                risk_score=70.0,
                rank=2
            ),
        ]

        with patch('stock_selectors.stock_selector.get_top_fundamental_stocks', return_value=mock_scores):
            result = self.selector.select_by_fundamental(codes=["000001", "000002"], top_n=10)

        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0]['code'] == "000001"
        assert result[0]['total_score'] == 75.5
        assert result[0]['rank'] == 1

    def test_select_by_fundamental_with_empty_codes(self):
        """测试空代码列表"""
        with patch('stock_selectors.stock_selector.get_top_fundamental_stocks', return_value=[]):
            result = self.selector.select_by_fundamental(codes=[], top_n=10)

        assert result == []

    def test_select_by_fundamental_exception_handling(self):
        """测试异常处理"""
        with patch('stock_selectors.stock_selector.get_top_fundamental_stocks', side_effect=Exception("Network error")):
            result = self.selector.select_by_fundamental(codes=["000001"], top_n=10)

        assert result == []

    def test_get_top_stocks_fundamental_method(self):
        """测试 get_top_stocks 支持 fundamental 方法"""
        mock_scores = [
            FundamentalScore(
                code="000001",
                name="测试",
                total_score=80.0,
                profitability_score=80.0,
                growth_score=80.0,
                valuation_score=80.0,
                risk_score=80.0,
                rank=1
            ),
        ]

        with patch('stock_selectors.stock_selector.get_top_fundamental_stocks', return_value=mock_scores):
            result = self.selector.get_top_stocks(method='fundamental', top=5)

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]['code'] == "000001"


class TestFundamentalRecommend:
    """测试综合推荐功能"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.selector = StockSelector(top_n=50)

    @patch('stock_selectors.stock_selector.fetch_historical_data')
    @patch('stock_selectors.stock_selector.fetch_stock_names')
    @patch('stock_selectors.stock_selector.get_top_fundamental_stocks')
    def test_recommend_combines_fundamental_and_technical(
        self,
        mock_fundamental,
        mock_names,
        mock_historical
    ):
        """测试推荐功能结合基本面和技术面"""
        # Mock fundamental scores
        mock_fundamental.return_value = [
            FundamentalScore(
                code="000001",
                name="平安银行",
                total_score=75.0,
                profitability_score=80.0,
                growth_score=70.0,
                valuation_score=75.0,
                risk_score=75.0,
                rank=1
            ),
        ]

        # Mock stock names
        mock_names.return_value = {"000001": "平安银行"}

        # Mock historical data for trend calculation
        import pandas as pd
        mock_df = pd.DataFrame({
            'close': [10.0, 10.5, 11.0, 11.5, 12.0] * 20,
            'volume': [1000000] * 100
        })
        mock_historical.return_value = mock_df

        # Note: run_recommend is in main.py, here we test the selector directly
        fundamental_stocks = self.selector.select_by_fundamental(codes=["000001"], top_n=10)

        assert len(fundamental_stocks) == 1
        assert 'total_score' in fundamental_stocks[0]
        assert 'profitability_score' in fundamental_stocks[0]


class TestCombinedSelector:
    """测试综合选股功能 (select_combined)"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.selector = StockSelector(top_n=50)

    @patch('stock_selectors.stock_selector.fetch_historical_data')
    @patch('stock_selectors.stock_selector.fetch_stock_names')
    @patch('stock_selectors.stock_selector.get_top_fundamental_stocks')
    def test_select_combined_returns_list(
        self,
        mock_fundamental,
        mock_names,
        mock_historical
    ):
        """测试 select_combined 返回列表"""
        # Mock fundamental scores
        mock_fundamental.return_value = [
            FundamentalScore(
                code="000001",
                name="平安银行",
                total_score=75.0,
                profitability_score=80.0,
                growth_score=70.0,
                valuation_score=75.0,
                risk_score=75.0,
                rank=1
            ),
        ]

        # Mock stock names
        mock_names.return_value = {"000001": "平安银行"}

        # Mock historical data
        import pandas as pd
        mock_df = pd.DataFrame({
            'close': [10.0, 10.5, 11.0, 11.5, 12.0] * 20,
            'volume': [1000000] * 100
        })
        mock_historical.return_value = mock_df

        result = self.selector.select_combined(codes=["000001"], top_n=10)

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]['code'] == "000001"
        assert 'tech_score' in result[0]
        assert 'fundamental_score' in result[0]
        assert 'combined_score' in result[0]

    @patch('stock_selectors.stock_selector.fetch_historical_data')
    @patch('stock_selectors.stock_selector.fetch_stock_names')
    @patch('stock_selectors.stock_selector.get_top_fundamental_stocks')
    def test_select_combined_filters_low_fundamental(
        self,
        mock_fundamental,
        mock_names,
        mock_historical
    ):
        """测试 select_combined 过滤低基本面评分股票"""
        # Mock low fundamental score
        mock_fundamental.return_value = [
            FundamentalScore(
                code="000001",
                name="垃圾股",
                total_score=20.0,  # 低分
                profitability_score=20.0,
                growth_score=20.0,
                valuation_score=20.0,
                risk_score=20.0,
                rank=100
            ),
        ]

        mock_names.return_value = {"000001": "垃圾股"}

        import pandas as pd
        mock_df = pd.DataFrame({
            'close': [10.0, 10.5, 11.0, 11.5, 12.0] * 20,
            'volume': [1000000] * 100
        })
        mock_historical.return_value = mock_df

        # min_fundamental_score=30.0 应该过滤掉这只股票
        result = self.selector.select_combined(
            codes=["000001"],
            top_n=10,
            min_fundamental_score=30.0
        )

        assert len(result) == 0

    @patch('stock_selectors.stock_selector.fetch_historical_data')
    @patch('stock_selectors.stock_selector.fetch_stock_names')
    @patch('stock_selectors.stock_selector.get_top_fundamental_stocks')
    def test_select_combined_combines_scores(
        self,
        mock_fundamental,
        mock_names,
        mock_historical
    ):
        """测试 select_combined 正确合并技术面和基本面得分"""
        mock_fundamental.return_value = [
            FundamentalScore(
                code="000001",
                name="好股票",
                total_score=80.0,
                profitability_score=80.0,
                growth_score=80.0,
                valuation_score=80.0,
                risk_score=80.0,
                rank=1
            ),
        ]

        mock_names.return_value = {"000001": "好股票"}

        # Create uptrend data (good technical score)
        import pandas as pd
        mock_df = pd.DataFrame({
            'close': [10.0, 10.5, 11.0, 11.5, 12.0] * 20,  # Uptrend
            'volume': [1000000] * 100
        })
        mock_historical.return_value = mock_df

        result = self.selector.select_combined(
            codes=["000001"],
            top_n=10,
            tech_weight=0.5,
            fundamental_weight=0.5
        )

        assert len(result) == 1
        # Combined score should be between tech and fundamental scores
        assert 50 <= result[0]['combined_score'] <= 100
        # With equal weights, combined score should be close to average
        assert abs(result[0]['combined_score'] - 70) < 10  # (high tech + high fund) / 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])