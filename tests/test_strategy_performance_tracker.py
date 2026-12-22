"""
Tests for Strategy Performance Tracker
"""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime

from core.strategy.performance_tracker import (
    StrategyPerformanceTracker,
    StrategyMetrics,
)


def _make_equity(start: float, n_days: int, seed: int = 42) -> pd.Series:
    np.random.seed(seed)
    dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=n_days)
    daily_return = np.random.normal(0.001, 0.02, n_days)
    equity = start * np.cumprod(1 + daily_return)
    return pd.Series(equity, index=dates)


def _make_benchmark(start: float, n_days: int, seed: int = 99) -> pd.Series:
    np.random.seed(seed)
    dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=n_days)
    daily_return = np.random.normal(0.0005, 0.015, n_days)
    equity = start * np.cumprod(1 + daily_return)
    return pd.Series(equity, index=dates)


class TestStrategyPerformanceTracker:

    def test_compute_metrics_basic(self):
        tracker = StrategyPerformanceTracker()
        equity = _make_equity(10000, 252, seed=42)
        m = tracker.compute_metrics(equity, strategy_name="TestStrategy")
        assert m.strategy_name == "TestStrategy"
        assert isinstance(m.total_return, float)
        assert isinstance(m.sharpe_ratio, float)
        assert 0 <= m.max_drawdown <= 1
        assert 0 <= m.win_rate <= 1

    def test_compute_metrics_with_benchmark(self):
        tracker = StrategyPerformanceTracker()
        equity = _make_equity(10000, 252, seed=42)
        benchmark = _make_benchmark(10000, 252, seed=99)
        m = tracker.compute_metrics(equity, benchmark, "WithBenchmark")
        assert m.benchmark_name == "HS300"
        assert isinstance(m.vs_benchmark, float)

    def test_compute_metrics_flat_line(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=100)
        equity = pd.Series(10000.0, index=dates)
        m = tracker.compute_metrics(equity, strategy_name="Flat")
        assert m.sharpe_ratio == 0.0
        assert m.total_return == 0.0

    def test_compute_metrics_negative_return(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=100)
        np.random.seed(0)
        daily = np.random.normal(-0.002, 0.02, 100)
        equity = pd.Series(10000 * np.cumprod(1 + daily), index=dates)
        m = tracker.compute_metrics(equity, strategy_name="Loser")
        assert m.total_return < 0
        assert m.annualized_return < 0

    def test_compute_metrics_short_history(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=1)
        equity = pd.Series([10000], index=dates)
        with pytest.raises(ValueError):
            tracker.compute_metrics(equity)

    def test_compute_metrics_high_sharpe(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=252)
        np.random.seed(7)
        daily = np.full(252, 0.001) + np.random.normal(0, 0.001, 252)
        equity = pd.Series(10000 * np.cumprod(1 + daily), index=dates)
        m = tracker.compute_metrics(equity, strategy_name="HighSharpe")
        assert m.sharpe_ratio > 1.0

    def test_compute_metrics_zero_std(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=100)
        equity = pd.Series(10000 * 1.001 ** np.arange(100), index=dates)
        m = tracker.compute_metrics(equity, strategy_name="Constant")
        assert m.sharpe_ratio == 0.0

    def test_win_rate(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=100)
        np.random.seed(5)
        wins = np.random.random(100) < 0.7
        daily = np.where(wins, 0.01, -0.01)
        equity = pd.Series(10000 * np.cumprod(1 + daily), index=dates)
        m = tracker.compute_metrics(equity)
        assert 0.6 <= m.win_rate <= 0.8

    def test_profit_factor(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=100)
        np.random.seed(3)
        gains = np.random.choice([0.01, 0.02, 0.03], 60, p=[0.5, 0.3, 0.2])
        losses = np.random.choice([-0.01, -0.02], 40, p=[0.6, 0.4])
        daily = np.concatenate([gains, losses])
        np.random.shuffle(daily)
        equity = pd.Series(10000 * np.cumprod(1 + daily), index=dates)
        m = tracker.compute_metrics(equity)
        assert m.profit_factor > 0

    def test_max_drawdown_calculation(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=200)
        np.random.seed(11)
        values = [10000]
        for i in range(199):
            if 50 <= i < 100:
                values.append(values[-1] * 0.99)
            else:
                values.append(values[-1] * 1.001)
        equity = pd.Series(values, index=dates)
        m = tracker.compute_metrics(equity)
        assert m.max_drawdown > 0

    def test_rank_strategies(self):
        tracker = StrategyPerformanceTracker()
        results = [
            tracker.compute_metrics(_make_equity(10000, 252, seed=i), strategy_name=f"Strategy_{i}")
            for i in range(5)
        ]
        df = tracker.rank_strategies(results)
        assert len(df) == 5
        assert "夏普比率" in df.columns
        sharpes = df["夏普比率"].tolist()
        assert sharpes == sorted(sharpes, reverse=True)
        assert df.index[0] == 1

    def test_rank_strategies_empty(self):
        tracker = StrategyPerformanceTracker()
        df = tracker.rank_strategies([])
        assert len(df) == 0

    def test_generate_report(self):
        tracker = StrategyPerformanceTracker()
        equity = _make_equity(10000, 252, seed=42)
        m = tracker.compute_metrics(equity, strategy_name="ReportTest")
        report = tracker.generate_report([m], "Test Report")
        assert "Test Report" in report
        assert "ReportTest" in report
        assert "夏普比率" in report
        assert "年化收益" in report

    def test_generate_report_multiple_strategies(self):
        tracker = StrategyPerformanceTracker()
        results = [
            tracker.compute_metrics(_make_equity(10000, 252, seed=i), strategy_name=f"Strat_{i}")
            for i in range(3)
        ]
        report = tracker.generate_report(results)
        assert "策略排名" in report
        assert "汇总统计" in report

    def test_save_report(self, tmp_path):
        tracker = StrategyPerformanceTracker()
        equity = _make_equity(10000, 100, seed=7)
        m = tracker.compute_metrics(equity, strategy_name="SaveTest")
        report = tracker.generate_report([m])
        path = tmp_path / "report.md"
        tracker.save_report(report, str(path))
        content = path.read_text(encoding="utf-8")
        assert "SaveTest" in content

    def test_strategy_metrics_to_dict(self):
        tracker = StrategyPerformanceTracker()
        equity = _make_equity(10000, 100, seed=7)
        m = tracker.compute_metrics(equity, strategy_name="DictTest")
        d = m.to_dict()
        assert "策略名称" in d
        assert d["策略名称"] == "DictTest"
        assert "夏普比率" in d

    def test_calmar_ratio(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=252)
        np.random.seed(20)
        daily = np.random.normal(0.001, 0.015, 252)
        equity = pd.Series(10000 * np.cumprod(1 + daily), index=dates)
        m = tracker.compute_metrics(equity)
        assert m.calmar_ratio != 0 or m.annualized_return == 0


class TestEdgeCases:

    def test_single_day_positive(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=2)
        equity = pd.Series([10000, 10100], index=dates)
        m = tracker.compute_metrics(equity)
        assert abs(m.total_return - 0.01) < 0.001

    def test_single_day_negative(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=2)
        equity = pd.Series([10000, 9900], index=dates)
        m = tracker.compute_metrics(equity)
        assert abs(m.total_return - (-0.01)) < 0.001

    def test_all_wins(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=50)
        equity = pd.Series(10000 * 1.01 ** np.arange(50), index=dates)
        m = tracker.compute_metrics(equity)
        assert m.win_rate == 1.0
        assert m.profit_factor > 0

    def test_all_losses(self):
        tracker = StrategyPerformanceTracker()
        dates = pd.bdate_range(start=datetime(2024, 1, 1), periods=50)
        equity = pd.Series(10000 * 0.99 ** np.arange(50), index=dates)
        m = tracker.compute_metrics(equity)
        assert m.win_rate == 0.0
        assert m.profit_factor == 0.0
