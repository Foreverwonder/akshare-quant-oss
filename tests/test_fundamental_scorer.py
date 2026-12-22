"""
测试多因子基本面评分模块
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from unittest.mock import patch, MagicMock
from data.financial_data import ValuationMetrics
from core.fundamental.scorer import (
    FundamentalScorer,
    PercentileScorer,
    StockFundamentalScore,
    FactorScores,
    FundamentalScoreResult,
)


class TestFactorScores:
    """测试因子得分数据类"""

    def test_creation(self):
        """测试创建因子得分"""
        scores = FactorScores(
            profitability=80.0,
            growth=75.0,
            valuation=70.0,
            risk=85.0
        )
        assert scores.profitability == 80.0
        assert scores.growth == 75.0
        assert scores.valuation == 70.0
        assert scores.risk == 85.0

    def test_default_values(self):
        """测试默认值"""
        scores = FactorScores()
        assert scores.profitability == 0.0
        assert scores.growth == 0.0
        assert scores.valuation == 0.0
        assert scores.risk == 0.0


class TestStockFundamentalScore:
    """测试股票基本面得分"""

    def test_creation(self):
        """测试创建股票得分"""
        metrics = ValuationMetrics(code="000001", name="测试股票")
        score = StockFundamentalScore(
            code="000001",
            name="测试股票",
            metrics=metrics,
            total_score=85.5
        )
        assert score.code == "000001"
        assert score.name == "测试股票"
        assert score.total_score == 85.5
        assert score.rank is None

    def test_to_dict(self):
        """测试转换为字典"""
        metrics = ValuationMetrics(code="000001", name="测试")
        score = StockFundamentalScore(
            code="000001",
            name="测试",
            metrics=metrics,
            total_score=85.5
        )
        d = score.to_dict()
        assert d['code'] == "000001"
        assert d['name'] == "测试"
        assert d['total_score'] == 85.5
        assert 'profitability_score' in d
        assert 'growth_score' in d
        assert 'valuation_score' in d
        assert 'risk_score' in d


class TestFundamentalScoreResult:
    """测试基本面评分结果"""

    def test_creation(self):
        """测试创建评分结果"""
        result = FundamentalScoreResult(
            code="000001",
            name="测试",
            total_score=80.0,
            profitability_score=85.0,
            growth_score=75.0,
            valuation_score=80.0,
            risk_score=82.0
        )
        assert result.code == "000001"
        assert result.total_score == 80.0
        assert result.rank is None

    def test_to_dict(self):
        """测试转换为字典"""
        result = FundamentalScoreResult(
            code="000001",
            name="测试",
            total_score=80.0,
            profitability_score=85.0,
            growth_score=75.0,
            valuation_score=80.0,
            risk_score=82.0
        )
        d = result.to_dict()
        assert d['code'] == "000001"
        assert d['total_score'] == 80.0
        assert d['profitability_score'] == 85.0


class TestPercentileScorer:
    """测试百分位评分器"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.scorer = PercentileScorer()

    def test_creation_default_weights(self):
        """测试默认权重创建"""
        scorer = PercentileScorer()
        assert scorer.weights['profitability'] == 0.30
        assert scorer.weights['growth'] == 0.25
        assert scorer.weights['valuation'] == 0.25
        assert scorer.weights['risk'] == 0.20

    def test_creation_custom_weights(self):
        """测试自定义权重创建"""
        weights = {
            'profitability': 0.40,
            'growth': 0.20,
            'valuation': 0.20,
            'risk': 0.20
        }
        scorer = PercentileScorer(weights=weights)
        assert scorer.weights == weights

    def test_invalid_weights_raises(self):
        """测试无效权重抛出异常"""
        weights = {
            'profitability': 0.50,
            'growth': 0.50,
            'valuation': 0.50,
            'risk': 0.50
        }
        with pytest.raises(ValueError):
            PercentileScorer(weights=weights)

    def test_compute_percentile(self):
        """测试百分位计算"""
        values = [10, 20, 30, 40, 50]
        percentile = self.scorer._compute_percentile(30, values)
        assert percentile == 40.0  # 2 out of 5 are less than 30

    def test_compute_percentile_empty(self):
        """测试空列表返回默认值"""
        percentile = self.scorer._compute_percentile(50, [])
        assert percentile == 50.0

    def test_compute_percentile_all_none(self):
        """测试全None值返回默认值"""
        percentile = self.scorer._compute_percentile(50, [None, None, None])
        assert percentile == 50.0

    def test_score_higher_better(self):
        """测试越高越好的评分"""
        values = [10, 20, 30, 40, 50]
        score = self.scorer._score_higher_better(40, values)
        assert score == 60.0  # 3 out of 5 are less than 40

    def test_score_lower_better(self):
        """测试越低越好的评分"""
        values = [10, 20, 30, 40, 50]
        score = self.scorer._score_lower_better(20, values)
        # 20 is at 20th percentile, so 100 - 20 = 80
        assert score == 80.0

    def test_score_bounded_in_range(self):
        """测试有界评分在范围内"""
        values = [10, 20, 30, 40, 50]
        score = self.scorer._score_bounded(25, values, low=20, high=40)
        assert score == 75.0

    def test_score_bounded_below_range(self):
        """测试有界评分低于范围"""
        values = [10, 20, 30, 40, 50]
        score = self.scorer._score_bounded(5, values, low=20, high=40)
        assert score < 75.0

    def test_score_bounded_above_range(self):
        """测试有界评分高于范围"""
        values = [10, 20, 30, 40, 50]
        score = self.scorer._score_bounded(55, values, low=20, high=40)
        assert score < 75.0

    def test_calculate_profitability_score(self):
        """测试盈利能力评分"""
        metrics = ValuationMetrics(
            code="000001",
            name="测试",
            roe=25.0,
            gross_margin=40.0,
            net_margin=20.0
        )
        all_metrics = [
            ValuationMetrics(code="000001", name="测试1", roe=20.0, gross_margin=30.0, net_margin=15.0),
            ValuationMetrics(code="000002", name="测试2", roe=15.0, gross_margin=25.0, net_margin=10.0),
            ValuationMetrics(code="000003", name="测试3", roe=30.0, gross_margin=50.0, net_margin=25.0),
            metrics,
        ]
        score = self.scorer.calculate_profitability_score(metrics, all_metrics)
        assert 0 <= score <= 100

    def test_calculate_growth_score(self):
        """测试成长能力评分"""
        metrics = ValuationMetrics(
            code="000001",
            name="测试",
            revenue_growth=30.0,
            profit_growth=25.0
        )
        all_metrics = [
            ValuationMetrics(code="000001", name="测试1", revenue_growth=20.0, profit_growth=15.0),
            ValuationMetrics(code="000002", name="测试2", revenue_growth=10.0, profit_growth=5.0),
            metrics,
        ]
        score = self.scorer.calculate_growth_score(metrics, all_metrics)
        assert 0 <= score <= 100

    def test_calculate_valuation_score(self):
        """测试估值评分"""
        metrics = ValuationMetrics(
            code="000001",
            name="测试",
            pe=10.0,
            pb=1.5
        )
        all_metrics = [
            ValuationMetrics(code="000001", name="测试1", pe=15.0, pb=2.0),
            ValuationMetrics(code="000002", name="测试2", pe=25.0, pb=5.0),
            metrics,
        ]
        score = self.scorer.calculate_valuation_score(metrics, all_metrics)
        assert 0 <= score <= 100

    def test_calculate_risk_score(self):
        """测试风险评分"""
        metrics = ValuationMetrics(
            code="000001",
            name="测试",
            debt_ratio=30.0,
            current_ratio=2.0
        )
        all_metrics = [
            ValuationMetrics(code="000001", name="测试1", debt_ratio=50.0, current_ratio=1.5),
            ValuationMetrics(code="000002", name="测试2", debt_ratio=70.0, current_ratio=1.0),
            metrics,
        ]
        score = self.scorer.calculate_risk_score(metrics, all_metrics)
        assert 0 <= score <= 100

    def test_score_stock(self):
        """测试单只股票评分"""
        metrics = ValuationMetrics(
            code="000001",
            name="测试",
            pe=10.0,
            pb=1.5,
            roe=20.0,
            gross_margin=35.0,
            net_margin=18.0,
            revenue_growth=25.0,
            profit_growth=20.0,
            debt_ratio=40.0,
            current_ratio=1.8
        )
        all_metrics = [metrics]
        score = self.scorer.score_stock(metrics, all_metrics)
        assert isinstance(score, StockFundamentalScore)
        assert score.code == "000001"
        assert score.name == "测试"
        assert 0 <= score.total_score <= 100

    def test_rank_stocks(self):
        """测试股票排名"""
        scores = [
            StockFundamentalScore(code="A", name="A股票", total_score=70.0),
            StockFundamentalScore(code="B", name="B股票", total_score=90.0),
            StockFundamentalScore(code="C", name="C股票", total_score=80.0),
        ]
        ranked = self.scorer.rank_stocks(scores)
        assert ranked[0].code == "B"
        assert ranked[0].rank == 1
        assert ranked[1].code == "C"
        assert ranked[1].rank == 2
        assert ranked[2].code == "A"
        assert ranked[2].rank == 3


class TestFundamentalScorer:
    """测试基本面评分器（绝对阈值模式）"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.scorer = FundamentalScorer()

    def test_creation_percentile_false(self):
        """测试非百分位模式创建"""
        scorer = FundamentalScorer(use_percentile=False)
        assert scorer.use_percentile is False
        assert scorer._scorer is None

    def test_creation_percentile_true(self):
        """测试百分位模式创建"""
        scorer = FundamentalScorer(use_percentile=True)
        assert scorer.use_percentile is True
        assert scorer._scorer is not None
        assert isinstance(scorer._scorer, PercentileScorer)

    def test_custom_weights(self):
        """测试自定义权重"""
        weights = {
            'profitability': 0.35,
            'growth': 0.30,
            'valuation': 0.20,
            'risk': 0.15
        }
        scorer = FundamentalScorer(use_percentile=False, weights=weights)
        assert scorer.weights == weights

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
        assert score >= 40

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
        assert score < 30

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

    def test_calculate_total_score(self):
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
        result = self.scorer.calculate_total_score(metrics)
        assert isinstance(result, FundamentalScoreResult)
        assert 0 <= result.total_score <= 100
        assert result.profitability_score >= 0
        assert result.growth_score >= 0
        assert result.valuation_score >= 0
        assert result.risk_score >= 0

    def test_rank_stocks(self):
        """测试股票排名"""
        scores = [
            FundamentalScoreResult(code="A", name="A", total_score=70.0,
                                   profitability_score=0, growth_score=0,
                                   valuation_score=0, risk_score=0),
            FundamentalScoreResult(code="B", name="B", total_score=90.0,
                                   profitability_score=0, growth_score=0,
                                   valuation_score=0, risk_score=0),
            FundamentalScoreResult(code="C", name="C", total_score=80.0,
                                   profitability_score=0, growth_score=0,
                                   valuation_score=0, risk_score=0),
        ]
        ranked = self.scorer.rank_stocks(scores)
        assert ranked[0].code == "B"
        assert ranked[0].rank == 1
        assert ranked[1].code == "C"
        assert ranked[1].rank == 2
        assert ranked[2].code == "A"
        assert ranked[2].rank == 3

    def test_score_stock_percentile(self):
        """测试百分位模式评分"""
        scorer = FundamentalScorer(use_percentile=True)
        metrics = ValuationMetrics(
            code="000001",
            name="测试",
            pe=10.0,
            pb=1.5,
            roe=20.0,
            gross_margin=35.0,
            net_margin=18.0,
            revenue_growth=25.0,
            profit_growth=20.0,
            debt_ratio=40.0,
            current_ratio=1.8
        )
        all_metrics = [metrics]
        score = scorer.score_stock_percentile(metrics, all_metrics)
        assert isinstance(score, StockFundamentalScore)
        assert 0 <= score.total_score <= 100

    def test_rank_stocks_percentile(self):
        """测试百分位模式股票排名"""
        scorer = FundamentalScorer(use_percentile=True)
        scores = [
            StockFundamentalScore(code="A", name="A股票", total_score=70.0),
            StockFundamentalScore(code="B", name="B股票", total_score=90.0),
            StockFundamentalScore(code="C", name="C股票", total_score=80.0),
        ]
        ranked = scorer.rank_stocks_percentile(scores)
        assert ranked[0].code == "B"
        assert ranked[0].rank == 1


class TestIntegration:
    """集成测试"""

    def test_full_scoring_workflow(self):
        """测试完整评分流程"""
        # 创建测试数据
        stocks = [
            ValuationMetrics(
                code="000001",
                name="股票A",
                pe=10.0, pb=1.5, roe=20.0,
                gross_margin=35.0, net_margin=18.0,
                revenue_growth=25.0, profit_growth=20.0,
                debt_ratio=40.0, current_ratio=1.8
            ),
            ValuationMetrics(
                code="000002",
                name="股票B",
                pe=25.0, pb=3.0, roe=12.0,
                gross_margin=25.0, net_margin=10.0,
                revenue_growth=10.0, profit_growth=5.0,
                debt_ratio=60.0, current_ratio=1.2
            ),
            ValuationMetrics(
                code="000003",
                name="股票C",
                pe=15.0, pb=2.0, roe=16.0,
                gross_margin=30.0, net_margin=15.0,
                revenue_growth=18.0, profit_growth=15.0,
                debt_ratio=50.0, current_ratio=1.5
            ),
        ]

        # 测试绝对阈值模式
        scorer = FundamentalScorer(use_percentile=False)
        scores = [scorer.calculate_total_score(m) for m in stocks]
        ranked = scorer.rank_stocks(scores)
        assert len(ranked) == 3
        assert ranked[0].rank == 1

        # 测试百分位模式
        scorer_p = FundamentalScorer(use_percentile=True)
        scores_p = [scorer_p.score_stock_percentile(m, stocks) for m in stocks]
        ranked_p = scorer_p.rank_stocks_percentile(scores_p)
        assert len(ranked_p) == 3
        assert ranked_p[0].rank == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])