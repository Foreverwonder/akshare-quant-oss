"""
测试基本面分析模块
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from unittest.mock import patch, MagicMock
from data.financial_data import (
    ValuationMetrics,
    FundamentalScore,
    FinancialData,
    FundamentalScorer,
    get_fundamental_score,
    get_top_fundamental_stocks
)


class TestValuationMetrics:
    """测试估值指标数据类"""

    def test_metrics_creation(self):
        """测试创建估值指标"""
        metrics = ValuationMetrics(code="000001", name="平安银行")
        assert metrics.code == "000001"
        assert metrics.name == "平安银行"
        assert metrics.pe is None
        assert metrics.pb is None
        assert metrics.timestamp is not None

    def test_metrics_with_values(self):
        """测试带值的估值指标"""
        metrics = ValuationMetrics(
            code="000001",
            name="平安银行",
            pe=8.5,
            pb=0.9,
            roe=15.2,
            gross_margin=30.5,
            net_margin=25.0
        )
        assert metrics.pe == 8.5
        assert metrics.pb == 0.9
        assert metrics.roe == 15.2

    def test_to_dict(self):
        """测试转换为字典"""
        metrics = ValuationMetrics(code="000001", name="测试")
        d = metrics.to_dict()
        assert d['code'] == "000001"
        assert d['name'] == "测试"
        assert 'timestamp' in d


class TestFundamentalScore:
    """测试基本面评分数据类"""

    def test_score_creation(self):
        """测试创建评分"""
        score = FundamentalScore(code="000001", name="测试")
        assert score.code == "000001"
        assert score.total_score == 0.0
        assert score.rank is None

    def test_score_with_metrics(self):
        """测试带指标的评分"""
        metrics = ValuationMetrics(code="000001", name="测试")
        score = FundamentalScore(
            code="000001",
            name="测试",
            total_score=85.5,
            profitability_score=90.0,
            growth_score=80.0,
            valuation_score=85.0,
            risk_score=85.0,
            valuation_metrics=metrics
        )
        assert score.total_score == 85.5
        assert score.valuation_metrics is not None


class TestFundamentalScorer:
    """测试基本面评分引擎"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.scorer = FundamentalScorer()

    def test_profitability_score_high_roe(self):
        """测试高ROE盈利得分"""
        metrics = ValuationMetrics(code="000001", name="测试", roe=25.0)
        score = self.scorer.calculate_profitability_score(metrics)
        assert score > 0

    def test_profitability_score_low_roe(self):
        """测试低ROE盈利得分"""
        metrics = ValuationMetrics(code="000001", name="测试", roe=3.0)
        score = self.scorer.calculate_profitability_score(metrics)
        assert score >= 0

    def test_growth_score_positive(self):
        """测试正增长得分"""
        metrics = ValuationMetrics(
            code="000001",
            name="测试",
            revenue_growth=25.0,
            profit_growth=30.0
        )
        score = self.scorer.calculate_growth_score(metrics)
        assert score >= 40  # 应该有较高分数

    def test_growth_score_negative(self):
        """测试负增长得分"""
        metrics = ValuationMetrics(
            code="000001",
            name="测试",
            revenue_growth=-10.0,
            profit_growth=-15.0
        )
        score = self.scorer.calculate_growth_score(metrics)
        assert score == 0

    def test_valuation_score_low_pe(self):
        """测试低PE估值得分"""
        metrics = ValuationMetrics(code="000001", name="测试", pe=8.0, pb=1.0)
        score = self.scorer.calculate_valuation_score(metrics)
        assert score > 0

    def test_valuation_score_high_pe(self):
        """测试高PE估值得分"""
        metrics = ValuationMetrics(code="000001", name="测试", pe=80.0, pb=10.0)
        score = self.scorer.calculate_valuation_score(metrics)
        assert score < 30  # 应该低分

    def test_risk_score_low_debt(self):
        """测试低负债风险得分"""
        metrics = ValuationMetrics(
            code="000001",
            name="测试",
            debt_ratio=20.0,
            current_ratio=2.5
        )
        score = self.scorer.calculate_risk_score(metrics)
        assert score >= 40

    def test_risk_score_high_debt(self):
        """测试高负债风险得分"""
        metrics = ValuationMetrics(
            code="000001",
            name="测试",
            debt_ratio=85.0,
            current_ratio=0.5
        )
        score = self.scorer.calculate_risk_score(metrics)
        assert score < 30

    def test_total_score_calculation(self):
        """测试总分计算"""
        metrics = ValuationMetrics(
            code="000001",
            name="测试",
            pe=10.0,
            pb=1.5,
            roe=18.0,
            gross_margin=35.0,
            net_margin=20.0,
            revenue_growth=25.0,
            profit_growth=30.0,
            debt_ratio=40.0,
            current_ratio=1.8
        )
        score = self.scorer.calculate_total_score(metrics)
        assert 0 <= score.total_score <= 100
        assert score.profitability_score >= 0
        assert score.growth_score >= 0
        assert score.valuation_score >= 0
        assert score.risk_score >= 0

    def test_rank_stocks(self):
        """测试股票排名"""
        scores = [
            FundamentalScore(code="A", name="A", total_score=70.0),
            FundamentalScore(code="B", name="B", total_score=90.0),
            FundamentalScore(code="C", name="C", total_score=80.0),
        ]
        ranked = self.scorer.rank_stocks(scores)
        assert ranked[0].code == "B"
        assert ranked[0].rank == 1
        assert ranked[1].code == "C"
        assert ranked[1].rank == 2
        assert ranked[2].code == "A"
        assert ranked[2].rank == 3


class TestFinancialData:
    """测试基本面数据获取器"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.fd = FinancialData()

    def test_cache_functionality(self):
        """测试缓存功能"""
        import pandas as pd
        df = pd.DataFrame({'a': [1, 2, 3]})
        self.fd._set_cached("test_key", df)
        cached = self.fd._get_cached("test_key")
        assert cached is not None

    @patch('data.financial_data._akshare_available', False)
    def test_get_valuation_metrics_no_akshare(self):
        """测试无akshare时返回默认指标"""
        metrics = self.fd.get_valuation_metrics("000001", "测试")
        assert metrics.code == "000001"
        assert metrics.name == "测试"


class TestMockedFinancialData:
    """测试带有mock的财务数据"""

    def test_get_financial_indicators_no_akshare(self):
        """测试无akshare时返回None"""
        fd = FinancialData()
        fd._cache.clear()
        result = fd.get_financial_indicators("000001")
        # Without akshare, should return None
        assert result is None


class TestValuationMetricsValidation:
    """测试估值指标数据验证"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.ValidMetrics = ValuationMetrics(
            code="000001", name="测试",
            pe=10.0, pb=1.2, roe=15.0, gross_margin=30.0,
            net_margin=20.0, revenue_growth=15.0, profit_growth=20.0,
            debt_ratio=50.0, current_ratio=2.0
        )

    def test_is_valid_with_valid_metrics(self):
        """测试正常指标返回True"""
        assert self.ValidMetrics.is_valid() is True

    def test_is_valid_with_all_none(self):
        """测试全部为None时返回False"""
        metrics = ValuationMetrics(code="000001", name="空指标")
        assert metrics.is_valid() is False

    def test_is_valid_with_negative_pe(self):
        """测试负PE返回False"""
        metrics = ValuationMetrics(code="000001", name="测试", pe=-5.0)
        assert metrics.is_valid() is False

    def test_is_valid_with_extreme_pe(self):
        """测试极端PE值返回False"""
        metrics = ValuationMetrics(code="000001", name="测试", pe=99999.0)
        assert metrics.is_valid() is False

    def test_is_valid_with_negative_pb(self):
        """测试负PB返回False"""
        metrics = ValuationMetrics(code="000001", name="测试", pb=-0.5)
        assert metrics.is_valid() is False

    def test_is_valid_with_extreme_pb(self):
        """测试极端PB值返回False"""
        metrics = ValuationMetrics(code="000001", name="测试", pb=200.0)
        assert metrics.is_valid() is False

    def test_is_valid_with_extreme_roe(self):
        """测试极端ROE值返回False"""
        metrics = ValuationMetrics(code="000001", name="测试", roe=500.0)
        assert metrics.is_valid() is False

    def test_is_valid_with_extreme_negative_roe(self):
        """测试极端负ROE值返回False"""
        metrics = ValuationMetrics(code="000001", name="测试", roe=-200.0)
        assert metrics.is_valid() is False

    def test_is_valid_with_extreme_growth(self):
        """测试极端增长值返回False"""
        metrics = ValuationMetrics(code="000001", name="测试", revenue_growth=2000.0)
        assert metrics.is_valid() is False

    def test_is_valid_with_negative_growth(self):
        """测试极端负增长返回False"""
        metrics = ValuationMetrics(code="000001", name="测试", profit_growth=-200.0)
        assert metrics.is_valid() is False

    def test_is_valid_with_invalid_debt_ratio(self):
        """测试无效资产负债率返回False"""
        metrics = ValuationMetrics(code="000001", name="测试", debt_ratio=150.0)
        assert metrics.is_valid() is False

    def test_is_valid_with_zero_current_ratio(self):
        """测试零流动比率返回False"""
        metrics = ValuationMetrics(code="000001", name="测试", current_ratio=0.0)
        assert metrics.is_valid() is False

    def test_is_valid_with_negative_current_ratio(self):
        """测试负流动比率返回False"""
        metrics = ValuationMetrics(code="000001", name="测试", current_ratio=-1.0)
        assert metrics.is_valid() is False

    def test_validate_valid_metrics_passes(self):
        """测试有效指标通过验证"""
        self.ValidMetrics.validate()  # Should not raise

    def test_validate_all_none_raises(self):
        """测试全None指标抛出ValueError"""
        metrics = ValuationMetrics(code="000001", name="空指标")
        with pytest.raises(ValueError, match="Invalid ValuationMetrics"):
            metrics.validate()

    def test_validate_extreme_pe_raises(self):
        """测试极端PE值抛出ValueError"""
        metrics = ValuationMetrics(code="000001", name="测试", pe=99999.0)
        with pytest.raises(ValueError, match="Invalid ValuationMetrics"):
            metrics.validate()


class TestFundamentalScorerWithValidation:
    """测试基本面评分引擎 - 包含验证逻辑"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.scorer = FundamentalScorer()

    def test_calculate_total_score_with_invalid_metrics_returns_none(self):
        """测试无效指标返回None"""
        metrics = ValuationMetrics(code="000001", name="空指标")
        score = self.scorer.calculate_total_score(metrics)
        assert score is None

    def test_calculate_total_score_with_valid_metrics_returns_score(self):
        """测试有效指标返回评分"""
        metrics = ValuationMetrics(
            code="000001", name="测试",
            pe=10.0, pb=1.2, roe=15.0, gross_margin=30.0,
            net_margin=20.0, revenue_growth=15.0, profit_growth=20.0,
            debt_ratio=50.0, current_ratio=2.0
        )
        score = self.scorer.calculate_total_score(metrics)
        assert score is not None
        assert 0 <= score.total_score <= 100


class TestGetTopFundamentalStocksWithNoneScores:
    """测试 get_top_fundamental_stocks 正确处理 None 评分 (返回无效指标时的防护)"""

    def test_get_top_fundamental_stocks_filters_none_scores(self):
        """测试 get_top_fundamental_stocks 在部分股票评分无效时仍能正常排序"""
        import time
        from unittest.mock import patch

        # Mock get_valuation_metrics to return one valid and one invalid metrics
        def mock_get_valuation(code):
            if code == "valid":
                return ValuationMetrics(
                    code="valid", name="有效股票",
                    pe=10.0, pb=1.0, roe=15.0, gross_margin=30.0,
                    net_margin=20.0, revenue_growth=15.0, profit_growth=20.0,
                    debt_ratio=50.0, current_ratio=2.0
                )
            else:
                return ValuationMetrics(code="invalid", name="无效股票")  # All None, invalid

        scorer = FundamentalScorer()
        with patch.object(FinancialData, 'get_valuation_metrics', side_effect=mock_get_valuation):
            with patch('time.sleep'):
                result = get_top_fundamental_stocks(["valid", "invalid"], top_n=10)

        # Should only contain the valid stock (invalid filtered out)
        assert len(result) == 1
        assert result[0].code == "valid"
        # rank_stocks should not raise TypeError on None
        assert all(s is not None for s in result)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
