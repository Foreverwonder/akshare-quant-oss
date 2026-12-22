"""
Multi-Factor Fundamental Scorer
================================
Percentile-based scoring for relative stock ranking
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import bisect
import statistics

from data.financial_data import ValuationMetrics


@dataclass
class FactorScores:
    """Individual factor scores from percentile ranking"""
    profitability: float = 0.0
    growth: float = 0.0
    valuation: float = 0.0
    risk: float = 0.0


@dataclass
class StockFundamentalScore:
    """Fundamental score with percentile-based ranking"""
    code: str
    name: str
    metrics: Optional[ValuationMetrics] = None
    raw_factors: FactorScores = field(default_factory=FactorScores)
    percentile_factors: FactorScores = field(default_factory=FactorScores)
    total_score: float = 0.0
    rank: Optional[int] = None

    def to_dict(self) -> Dict:
        return {
            'code': self.code,
            'name': self.name,
            'total_score': round(self.total_score, 2),
            'profitability_score': round(self.percentile_factors.profitability, 2),
            'growth_score': round(self.percentile_factors.growth, 2),
            'valuation_score': round(self.percentile_factors.valuation, 2),
            'risk_score': round(self.percentile_factors.risk, 2),
            'rank': self.rank,
            'metrics': self.metrics.to_dict() if self.metrics else None,
        }


class PercentileScorer:
    """
    Percentile-based fundamental scorer.

    Scores stocks relative to each other using percentile ranks,
    enabling fair comparison across different market conditions.
    """

    # Default weights for factor combination
    DEFAULT_WEIGHTS = {
        'profitability': 0.30,
        'growth': 0.25,
        'valuation': 0.25,
        'risk': 0.20,
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """
        Initialize scorer with optional custom weights.

        Args:
            weights: Dict with keys 'profitability', 'growth', 'valuation', 'risk'
                     Values should sum to 1.0
        """
        self.weights = weights or self.DEFAULT_WEIGHTS.copy()
        self._validate_weights()

    def _validate_weights(self) -> None:
        """Validate that weights sum to 1.0"""
        total = sum(self.weights.values())
        if abs(total - 1.0) > 0.001:
            raise ValueError(f"Weights must sum to 1.0, got {total}")

    def _compute_percentile(self, value: float, all_values: List[float]) -> float:
        """
        Compute percentile rank of a value within a list.

        Args:
            value: The value to rank
            all_values: All values in the population

        Returns:
            Percentile score (0-100)
        """
        if not all_values or len(all_values) == 0:
            return 50.0  # Default to median

        valid_values = [v for v in all_values if v is not None]
        if not valid_values:
            return 50.0

        sorted_values = sorted(valid_values)
        # Use bisect for O(log n) lookup instead of O(n) linear scan
        rank = bisect.bisect_left(sorted_values, value)
        percentile = (rank / len(sorted_values)) * 100
        return percentile

    def _compute_percentile_sorted(self, value: float, sorted_values: List[float]) -> float:
        """
        Compute percentile rank using pre-sorted values (O(log n) lookup).

        Args:
            value: The value to rank
            sorted_values: Pre-sorted list of valid values (no None)

        Returns:
            Percentile score (0-100)
        """
        if not sorted_values:
            return 50.0
        rank = bisect.bisect_left(sorted_values, value)
        return (rank / len(sorted_values)) * 100

    def _prepare_sorted_values(self, all_values: List[float]) -> List[float]:
        """Prepare sorted list of valid values, filtering None."""
        if not all_values:
            return []
        return sorted(v for v in all_values if v is not None)

    def _compute_profitability_raw(
        self, metrics: ValuationMetrics, all_metrics: List[ValuationMetrics]
    ) -> Tuple[float, List[float]]:
        """
        Compute raw profitability score from ROE, gross_margin, net_margin.

        Returns:
            Tuple of (raw_score, all_raw_scores for percentile calculation)
        """
        weights = [0.4, 0.3, 0.3]  # ROE, gross_margin, net_margin
        metrics_attrs = ['roe', 'gross_margin', 'net_margin']

        scores = []
        all_scores = []
        for attr, w in zip(metrics_attrs, weights):
            values = [getattr(m, attr, None) for m in all_metrics]
            current = getattr(metrics, attr, None)

            if current is not None:
                score = self._score_higher_better(current, values) * w
                scores.append(score)
            all_scores.extend([v for v in values if v is not None])

        if not scores:
            return 0.0, all_scores
        return sum(scores), all_scores

    def _score_higher_better(self, value: float, all_values: List[float]) -> float:
        """Score where higher values are better (percentile-based)"""
        return self._compute_percentile(value, all_values)

    def _score_lower_better(self, value: float, all_values: List[float]) -> float:
        """Score where lower values are better (percentile-based)"""
        # For metrics like PE, PB where lower is better,
        # invert the percentile (100 - percentile)
        percentile = self._compute_percentile(value, all_values)
        return 100 - percentile

    def _score_bounded(
        self, value: float, all_values: List[float], low: float, high: float
    ) -> float:
        """
        Score for bounded metrics where values in [low, high] are preferred.

        Values outside bounds get penalized.
        """
        if value is None:
            return 50.0

        if low <= value <= high:
            return 75.0  # Preferred range

        percentile = self._compute_percentile(value, all_values)
        if value < low:
            # Too low, may indicate issues
            return max(25.0, percentile * 0.5)
        else:
            # Too high, overvalued or risky
            return max(25.0, (100 - percentile) * 0.5)

    def calculate_profitability_score(
        self,
        metrics: ValuationMetrics,
        all_metrics: List[ValuationMetrics]
    ) -> float:
        """
        Calculate profitability score using percentile ranking.

        Args:
            metrics: Single stock's valuation metrics
            all_metrics: All stocks' metrics for relative ranking

        Returns:
            Profitability score (0-100)
        """
        # Pre-sort values once for O(log n) reuse
        roe_values = self._prepare_sorted_values([m.roe for m in all_metrics])
        gm_values = self._prepare_sorted_values([m.gross_margin for m in all_metrics])
        nm_values = self._prepare_sorted_values([m.net_margin for m in all_metrics])

        roe_score = self._compute_percentile_sorted(metrics.roe, roe_values) if metrics.roe is not None else 50.0
        gm_score = self._compute_percentile_sorted(metrics.gross_margin, gm_values) if metrics.gross_margin is not None else 50.0
        nm_score = self._compute_percentile_sorted(metrics.net_margin, nm_values) if metrics.net_margin is not None else 50.0

        # Weighted average: ROE has highest weight
        total = roe_score * 0.4 + gm_score * 0.3 + nm_score * 0.3
        return total

    def calculate_growth_score(
        self,
        metrics: ValuationMetrics,
        all_metrics: List[ValuationMetrics]
    ) -> float:
        """
        Calculate growth score using percentile ranking.

        Args:
            metrics: Single stock's valuation metrics
            all_metrics: All stocks' metrics for relative ranking

        Returns:
            Growth score (0-100)
        """
        # Pre-sort values once for O(log n) reuse
        rg_values = self._prepare_sorted_values([m.revenue_growth for m in all_metrics])
        pg_values = self._prepare_sorted_values([m.profit_growth for m in all_metrics])

        rg_score = self._compute_percentile_sorted(metrics.revenue_growth, rg_values) if metrics.revenue_growth is not None else 50.0
        pg_score = self._compute_percentile_sorted(metrics.profit_growth, pg_values) if metrics.profit_growth is not None else 50.0

        # Equal weight for revenue and profit growth
        return (rg_score + pg_score) / 2

    def calculate_valuation_score(
        self,
        metrics: ValuationMetrics,
        all_metrics: List[ValuationMetrics]
    ) -> float:
        """
        Calculate valuation score using percentile ranking.

        For PE and PB, lower is better (inverted percentile).

        Args:
            metrics: Single stock's valuation metrics
            all_metrics: All stocks' metrics for relative ranking

        Returns:
            Valuation score (0-100), higher = cheaper valuation
        """
        # Pre-sort values once for O(log n) reuse
        pe_values = self._prepare_sorted_values([m.pe for m in all_metrics if m.pe is not None and m.pe > 0])
        pb_values = self._prepare_sorted_values([m.pb for m in all_metrics if m.pb is not None and m.pb > 0])

        pe_score = (100 - self._compute_percentile_sorted(metrics.pe, pe_values)) if metrics.pe is not None and metrics.pe > 0 else 50.0
        pb_score = (100 - self._compute_percentile_sorted(metrics.pb, pb_values)) if metrics.pb is not None and metrics.pb > 0 else 50.0

        # PE and PB have equal weight
        return (pe_score + pb_score) / 2

    def calculate_risk_score(
        self,
        metrics: ValuationMetrics,
        all_metrics: List[ValuationMetrics]
    ) -> float:
        """
        Calculate risk score using percentile ranking.

        Lower debt_ratio and higher current_ratio are better.

        Args:
            metrics: Single stock's valuation metrics
            all_metrics: All stocks' metrics for relative ranking

        Returns:
            Risk score (0-100), higher = lower risk
        """
        # Pre-sort values once for O(log n) reuse
        dr_values = self._prepare_sorted_values([m.debt_ratio for m in all_metrics])
        cr_values = self._prepare_sorted_values([m.current_ratio for m in all_metrics])

        # Lower debt_ratio is better (invert percentile)
        dr_score = (100 - self._compute_percentile_sorted(metrics.debt_ratio, dr_values)) if metrics.debt_ratio is not None else 50.0
        # Higher current_ratio is better
        cr_score = self._compute_percentile_sorted(metrics.current_ratio, cr_values) if metrics.current_ratio is not None else 50.0

        # Equal weight for debt and liquidity risk
        return (dr_score + cr_score) / 2

    def score_stock(
        self,
        metrics: ValuationMetrics,
        all_metrics: List[ValuationMetrics]
    ) -> StockFundamentalScore:
        """
        Calculate all factor scores for a single stock.

        Args:
            metrics: The stock's valuation metrics
            all_metrics: All stocks' metrics for relative ranking

        Returns:
            StockFundamentalScore with all factor scores
        """
        raw = FactorScores(
            profitability=self.calculate_profitability_score(metrics, all_metrics),
            growth=self.calculate_growth_score(metrics, all_metrics),
            valuation=self.calculate_valuation_score(metrics, all_metrics),
            risk=self.calculate_risk_score(metrics, all_metrics),
        )

        total = (
            raw.profitability * self.weights['profitability'] +
            raw.growth * self.weights['growth'] +
            raw.valuation * self.weights['valuation'] +
            raw.risk * self.weights['risk']
        )

        return StockFundamentalScore(
            code=metrics.code,
            name=metrics.name,
            metrics=metrics,
            raw_factors=raw,
            percentile_factors=raw,  # Raw scores are already percentile-based
            total_score=total,
        )

    def rank_stocks(
        self, scores: List[StockFundamentalScore]
    ) -> List[StockFundamentalScore]:
        """
        Rank stocks by total score (descending).

        Args:
            scores: List of StockFundamentalScore objects

        Returns:
            Sorted list with rank assigned
        """
        sorted_scores = sorted(scores, key=lambda x: x.total_score, reverse=True)
        for i, score in enumerate(sorted_scores, 1):
            score.rank = i
        return sorted_scores


class FundamentalScorer:
    """
    Fundamental scoring with both absolute and percentile-based methods.

    This class provides a unified interface for fundamental scoring:
    - Absolute scoring: Fixed thresholds for good/bad ranges
    - Percentile scoring: Relative ranking within a stock pool
    """

    # Absolute scoring weights (same as percentile)
    WEIGHTS = {
        'profitability': 0.30,
        'growth': 0.25,
        'valuation': 0.25,
        'risk': 0.20,
    }

    def __init__(self, use_percentile: bool = False, weights: Optional[Dict[str, float]] = None):
        """
        Initialize the fundamental scorer.

        Args:
            use_percentile: If True, use percentile-based scoring; else absolute
            weights: Optional custom weights for factor combination
        """
        self.use_percentile = use_percentile
        self.weights = weights or self.WEIGHTS.copy()

        if use_percentile:
            self._scorer = PercentileScorer(weights=self.weights)
        else:
            self._scorer = None

    def calculate_profitability_score(self, metrics: ValuationMetrics) -> float:
        """Calculate profitability score (absolute thresholds)."""
        score = 0.0
        count = 0

        if metrics.roe is not None:
            if metrics.roe >= 20:
                score += 40
            elif metrics.roe >= 15:
                score += 30
            elif metrics.roe >= 10:
                score += 20
            elif metrics.roe >= 5:
                score += 10
            count += 1

        if metrics.gross_margin is not None:
            if metrics.gross_margin >= 50:
                score += 30
            elif metrics.gross_margin >= 30:
                score += 20
            elif metrics.gross_margin >= 15:
                score += 10
            count += 1

        if metrics.net_margin is not None:
            if metrics.net_margin >= 20:
                score += 30
            elif metrics.net_margin >= 10:
                score += 20
            elif metrics.net_margin >= 5:
                score += 10
            count += 1

        return score if count == 0 else score / count * (3 / count)

    def calculate_growth_score(self, metrics: ValuationMetrics) -> float:
        """Calculate growth score (absolute thresholds)."""
        score = 0.0
        count = 0

        if metrics.revenue_growth is not None:
            if metrics.revenue_growth >= 30:
                score += 50
            elif metrics.revenue_growth >= 20:
                score += 40
            elif metrics.revenue_growth >= 10:
                score += 30
            elif metrics.revenue_growth >= 0:
                score += 20
            count += 1

        if metrics.profit_growth is not None:
            if metrics.profit_growth >= 30:
                score += 50
            elif metrics.profit_growth >= 20:
                score += 40
            elif metrics.profit_growth >= 10:
                score += 30
            elif metrics.profit_growth >= 0:
                score += 20
            count += 1

        return score / count if count > 0 else 0.0

    def calculate_valuation_score(self, metrics: ValuationMetrics) -> float:
        """Calculate valuation score (absolute thresholds)."""
        score = 0.0
        count = 0

        if metrics.pe is not None and metrics.pe > 0:
            if 5 <= metrics.pe <= 15:
                score += 50
            elif 15 < metrics.pe <= 25:
                score += 35
            elif metrics.pe < 5:
                score += 40
            elif 25 < metrics.pe <= 40:
                score += 20
            else:
                score += 0
            count += 1

        if metrics.pb is not None and metrics.pb > 0:
            if metrics.pb <= 1:
                score += 50
            elif metrics.pb <= 2:
                score += 40
            elif metrics.pb <= 5:
                score += 30
            elif metrics.pb <= 8:
                score += 15
            else:
                score += 0
            count += 1

        return score / count if count > 0 else 50.0

    def calculate_risk_score(self, metrics: ValuationMetrics) -> float:
        """Calculate risk score (absolute thresholds)."""
        score = 0.0
        count = 0

        if metrics.debt_ratio is not None:
            if metrics.debt_ratio <= 30:
                score += 50
            elif metrics.debt_ratio <= 50:
                score += 40
            elif metrics.debt_ratio <= 70:
                score += 25
            else:
                score += 0
            count += 1

        if metrics.current_ratio is not None:
            if metrics.current_ratio >= 2:
                score += 50
            elif metrics.current_ratio >= 1.5:
                score += 40
            elif metrics.current_ratio >= 1:
                score += 25
            else:
                score += 0
            count += 1

        return score / count if count > 0 else 50.0

    def calculate_total_score(self, metrics: ValuationMetrics) -> 'FundamentalScoreResult':
        """
        Calculate total fundamental score.

        Args:
            metrics: ValuationMetrics for the stock

        Returns:
            FundamentalScoreResult dataclass
        """
        from data.financial_data import FundamentalScore

        profitability = self.calculate_profitability_score(metrics)
        growth = self.calculate_growth_score(metrics)
        valuation = self.calculate_valuation_score(metrics)
        risk = self.calculate_risk_score(metrics)

        total = (
            profitability * self.weights['profitability'] +
            growth * self.weights['growth'] +
            valuation * self.weights['valuation'] +
            risk * self.weights['risk']
        )

        return FundamentalScoreResult(
            code=metrics.code,
            name=metrics.name,
            total_score=round(total, 2),
            profitability_score=round(profitability, 2),
            growth_score=round(growth, 2),
            valuation_score=round(valuation, 2),
            risk_score=round(risk, 2),
        )

    def score_stock_percentile(
        self,
        metrics: ValuationMetrics,
        all_metrics: List[ValuationMetrics]
    ) -> StockFundamentalScore:
        """
        Score a stock using percentile-based ranking.

        Args:
            metrics: The stock's metrics
            all_metrics: All stocks in the pool for relative ranking

        Returns:
            StockFundamentalScore with percentile-based scores
        """
        return self._scorer.score_stock(metrics, all_metrics)

    def rank_stocks(
        self, scores: List['FundamentalScoreResult']
    ) -> List['FundamentalScoreResult']:
        """
        Rank stocks by total score (descending).

        Args:
            scores: List of FundamentalScoreResult objects

        Returns:
            Sorted list with rank assigned
        """
        sorted_scores = sorted(scores, key=lambda x: x.total_score, reverse=True)
        for i, score in enumerate(sorted_scores, 1):
            score.rank = i
        return sorted_scores

    def rank_stocks_percentile(
        self, scores: List[StockFundamentalScore]
    ) -> List[StockFundamentalScore]:
        """
        Rank stocks using percentile scorer.

        Args:
            scores: List of StockFundamentalScore objects

        Returns:
            Sorted list with rank assigned
        """
        return self._scorer.rank_stocks(scores)


@dataclass
class FundamentalScoreResult:
    """Result of fundamental scoring (absolute thresholds)."""
    code: str
    name: str
    total_score: float
    profitability_score: float
    growth_score: float
    valuation_score: float
    risk_score: float
    rank: Optional[int] = None

    def to_dict(self) -> Dict:
        return {
            'code': self.code,
            'name': self.name,
            'total_score': self.total_score,
            'profitability_score': self.profitability_score,
            'growth_score': self.growth_score,
            'valuation_score': self.valuation_score,
            'risk_score': self.risk_score,
            'rank': self.rank,
        }
