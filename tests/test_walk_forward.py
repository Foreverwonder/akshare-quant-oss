"""
Walk-Forward 参数优化框架测试
测试覆盖率: WalkForwardOptimizer核心功能 / 过拟合检测 / 参数网格 / 回测评估
"""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from walk_forward import WalkForwardOptimizer, OptimizationResult


# ---- Test Data Helpers ----

def _make_sample_data(days=200, trend=0.0005, seed=42):
    """生成模拟股票数据"""
    np.random.seed(seed)
    dates = pd.bdate_range(end='2026-04-06', periods=days)
    returns = np.random.normal(trend, 0.015, days)
    base_price = 100.0
    price_series = base_price * np.cumprod(1 + returns)
    return pd.DataFrame({
        'date': dates, 'open': price_series * 0.998, 'high': price_series * 1.01,
        'low': price_series * 0.99, 'close': price_series, 'volume': np.random.randint(100000, 500000, days)
    })


def _simple_strategy(data, params):
    """简单均线策略 - 仅用于测试 (确定性, 不使用 np.random)"""
    short = params.get('short_period', 5)
    long_p = params.get('long_period', 20)
    stop_loss = params.get('stop_loss', 0.05)
    take_profit = params.get('take_profit', 0.10)

    if len(data) < long_p:
        return pd.Series(dtype=float)

    close = data['close']
    sma_short = close.rolling(short).mean()
    sma_long = close.rolling(long_p).mean()
    # 使用数据本身的价格变化计算收益 (确定性)
    price_returns = close.pct_change()

    signals = pd.Series(0.0, index=close.index)
    for i in range(long_p, len(close)):
        if sma_short.iloc[i] > sma_long.iloc[i] and sma_short.iloc[i - 1] <= sma_long.iloc[i - 1]:
            ret = price_returns.iloc[i] if not np.isnan(price_returns.iloc[i]) else 0.0
            ret = max(-stop_loss, min(take_profit, ret))
            signals.iloc[i] = ret
        elif sma_short.iloc[i] < sma_long.iloc[i] and sma_short.iloc[i - 1] >= sma_long.iloc[i - 1]:
            ret = -abs(price_returns.iloc[i]) if not np.isnan(price_returns.iloc[i]) else -0.001
            signals.iloc[i] = ret

    return signals.dropna()


# ---- WalkForwardOptimizer 基本功能 ----

class TestWalkForwardOptimizerInit:
    """初始化测试"""

    def test_default_parameters(self):
        opt = WalkForwardOptimizer()
        assert opt.is_window == 60
        assert opt.oos_window == 20
        assert opt.min_sharpe == 0.5
        assert opt.max_overfit_decay == 0.30

    def test_custom_parameters(self):
        opt = WalkForwardOptimizer(is_window=100, oos_window=30, min_sharpe=1.0, max_overfit_decay=0.40)
        assert opt.is_window == 100
        assert opt.oos_window == 30
        assert opt.min_sharpe == 1.0
        assert opt.max_overfit_decay == 0.40


class TestParameterGrid:
    """参数网格生成测试"""

    def test_single_parameter(self):
        opt = WalkForwardOptimizer()
        grid = opt.generate_parameter_grid({'stop_loss': [0.03, 0.05, 0.07]})
        assert len(grid) == 3
        assert all('stop_loss' in g for g in grid)

    def test_multiple_parameters(self):
        opt = WalkForwardOptimizer()
        grid = opt.generate_parameter_grid({
            'short_period': [5, 10],
            'long_period': [20, 30],
        })
        assert len(grid) == 4
        assert {'short_period': 5, 'long_period': 20} in grid
        assert {'short_period': 10, 'long_period': 30} in grid

    def test_three_dimensional_grid(self):
        opt = WalkForwardOptimizer()
        grid = opt.generate_parameter_grid({
            'a': [1], 'b': [2, 3], 'c': [4, 5, 6]
        })
        assert len(grid) == 6  # 1*2*3


class TestRunBacktest:
    """单次回测测试"""

    def test_backtest_returns_result(self):
        opt = WalkForwardOptimizer()
        data = _make_sample_data(days=80)
        result = opt.run_backtest(data, {'short_period': 5, 'long_period': 20}, _simple_strategy)
        assert isinstance(result, OptimizationResult)
        assert result.params == {'short_period': 5, 'long_period': 20}

    def test_backtest_with_empty_result(self):
        opt = WalkForwardOptimizer()
        data = _make_sample_data(days=10)
        result = opt.run_backtest(data, {'short_period': 5, 'long_period': 20}, _simple_strategy)
        assert result.sharpe_ratio == 0
        assert result.win_rate == 0.5
        assert result.profit_factor == 1.0

    def test_backtest_produces_metrics(self):
        opt = WalkForwardOptimizer()
        np.random.seed(42)
        data = _make_sample_data(days=200)
        result = opt.run_backtest(data, {'short_period': 5, 'long_period': 20, 'stop_loss': 0.05, 'take_profit': 0.10}, _simple_strategy)
        assert -10 < result.sharpe_ratio < 10
        assert 0 <= result.max_drawdown <= 1
        assert 0 <= result.win_rate <= 1
        assert result.profit_factor >= 0
        assert result.params == {'short_period': 5, 'long_period': 20, 'stop_loss': 0.05, 'take_profit': 0.10}

    def test_fitness_score(self):
        result = OptimizationResult(params={}, sharpe_ratio=1.5, max_drawdown=0.1, win_rate=0.6, profit_factor=1.5, total_return=0.2)
        score = result.fitness_score
        assert score > 0

    def test_fitness_score_penalty_for_drawdown(self):
        r1 = OptimizationResult(params={}, sharpe_ratio=1.0, max_drawdown=0.05, win_rate=0.55, profit_factor=1.2, total_return=0.1)
        r2 = OptimizationResult(params={}, sharpe_ratio=1.0, max_drawdown=0.30, win_rate=0.55, profit_factor=1.2, total_return=0.1)
        assert r1.fitness_score > r2.fitness_score


class TestOptimize:
    """参数优化测试"""

    def test_optimize_finds_best(self):
        opt = WalkForwardOptimizer()
        np.random.seed(42)
        data = _make_sample_data(days=200)
        grid = [
            {'short_period': 5, 'long_period': 20, 'stop_loss': 0.05, 'take_profit': 0.10},
            {'short_period': 10, 'long_period': 30, 'stop_loss': 0.05, 'take_profit': 0.10},
        ]
        result = opt.optimize(data, grid, _simple_strategy)
        assert result is not None
        assert isinstance(result, OptimizationResult)

    def test_optimize_returns_none_for_empty_params(self):
        opt = WalkForwardOptimizer()
        result = opt.optimize(_make_sample_data(days=80), [], _simple_strategy)
        assert result is None

    def test_optimize_selects_highest_fitness(self):
        opt = WalkForwardOptimizer()
        np.random.seed(100)
        data = _make_sample_data(days=200, trend=0.001)
        grid = [
            {'short_period': 5, 'long_period': 20, 'stop_loss': 0.05, 'take_profit': 0.10},
            {'short_period': 3, 'long_period': 15, 'stop_loss': 0.03, 'take_profit': 0.06},
            {'short_period': 8, 'long_period': 25, 'stop_loss': 0.07, 'take_profit': 0.14},
        ]
        result = opt.optimize(data, grid, _simple_strategy)
        best_score = max(opt.run_backtest(data, p, _simple_strategy).fitness_score for p in grid)
        assert abs(result.fitness_score - best_score) < 0.001


class TestWalkForward:
    """Walk-Forward 滚动窗口测试"""

    def test_walk_forward_returns_dict(self):
        opt = WalkForwardOptimizer(is_window=40, oos_window=15)
        np.random.seed(42)
        data = _make_sample_data(days=200)
        grid = [{'short_period': 5, 'long_period': 20, 'stop_loss': 0.05, 'take_profit': 0.10}]
        results = opt.walk_forward(data, grid, _simple_strategy)
        assert 'in_sample' in results
        assert 'out_of_sample' in results
        assert isinstance(results['in_sample'], list)
        assert isinstance(results['out_of_sample'], list)

    def test_walk_forward_produces_multiple_windows(self):
        opt = WalkForwardOptimizer(is_window=40, oos_window=15)
        np.random.seed(42)
        data = _make_sample_data(days=200)
        grid = [{'short_period': 5, 'long_period': 20, 'stop_loss': 0.05, 'take_profit': 0.10}]
        results = opt.walk_forward(data, grid, _simple_strategy)
        # Should have at least 3 windows: (200 - 40) / 15 ≈ 10 windows possible, at least 3
        assert len(results['in_sample']) >= 3
        assert len(results['out_of_sample']) >= 3

    def test_walk_forward_equal_length_windows(self):
        opt = WalkForwardOptimizer(is_window=40, oos_window=15)
        np.random.seed(42)
        data = _make_sample_data(days=200)
        grid = [{'short_period': 5, 'long_period': 20, 'stop_loss': 0.05, 'take_profit': 0.10}]
        results = opt.walk_forward(data, grid, _simple_strategy)
        assert len(results['in_sample']) == len(results['out_of_sample'])

    def test_walk_forward_marks_period(self):
        opt = WalkForwardOptimizer(is_window=40, oos_window=15)
        np.random.seed(42)
        data = _make_sample_data(days=200)
        grid = [{'short_period': 5, 'long_period': 20, 'stop_loss': 0.05, 'take_profit': 0.10}]
        results = opt.walk_forward(data, grid, _simple_strategy)
        for r in results['in_sample']:
            assert r.is_period == 'in-sample'
        for r in results['out_of_sample']:
            assert r.is_period == 'out-of-sample'

    def test_walk_forward_insufficient_data_returns_empty(self):
        opt = WalkForwardOptimizer(is_window=100, oos_window=50)
        data = _make_sample_data(days=50)
        grid = [{'short_period': 5, 'long_period': 20, 'stop_loss': 0.05, 'take_profit': 0.10}]
        results = opt.walk_forward(data, grid, _simple_strategy)
        assert len(results['in_sample']) == 0
        assert len(results['out_of_sample']) == 0


class TestDetectOverfitting:
    """过拟合检测测试"""

    def test_detect_overfitting_safe(self):
        opt = WalkForwardOptimizer(is_window=40, oos_window=15)
        np.random.seed(42)
        data = _make_sample_data(days=200, trend=0.001)
        grid = [{'short_period': 5, 'long_period': 20, 'stop_loss': 0.05, 'take_profit': 0.10}]
        wf_results = opt.walk_forward(data, grid, _simple_strategy)
        analysis = opt.detect_overfitting(wf_results)
        assert 'status' in analysis
        assert analysis['status'] in ('safe', 'warning', 'overfit', 'insufficient_data')

    def test_detect_overfitting_insufficient_data(self):
        opt = WalkForwardOptimizer()
        analysis = opt.detect_overfitting({'in_sample': [], 'out_of_sample': []})
        assert analysis['status'] == 'insufficient_data'

    def test_detect_overfitting_returns_metrics(self):
        opt = WalkForwardOptimizer(is_window=40, oos_window=15)
        np.random.seed(42)
        data = _make_sample_data(days=200)
        grid = [{'short_period': 5, 'long_period': 20, 'stop_loss': 0.05, 'take_profit': 0.10}]
        wf_results = opt.walk_forward(data, grid, _simple_strategy)
        analysis = opt.detect_overfitting(wf_results)
        assert 'overfit_ratio' in analysis
        assert 'is_mean_sharpe' in analysis
        assert 'oos_mean_sharpe' in analysis
        assert 'decay' in analysis


class TestOptimizationResult:
    """OptimizationResult 数据 class 测试"""

    def test_overfit_default_false(self):
        r = OptimizationResult(params={}, sharpe_ratio=1.0, max_drawdown=0.1, win_rate=0.55, profit_factor=1.2, total_return=0.1)
        assert r.is_overfit is False

    def test_period_default(self):
        r = OptimizationResult(params={}, sharpe_ratio=1.0, max_drawdown=0.1, win_rate=0.55, profit_factor=1.2, total_return=0.1)
        assert r.is_period == 'unknown'

    def test_params_are_independent(self):
        """确保 params 是独立的拷贝"""
        p = {'a': 1}
        r1 = OptimizationResult(params=p.copy(), sharpe_ratio=0, max_drawdown=0, win_rate=0.5, profit_factor=1, total_return=0)
        r2 = OptimizationResult(params=p.copy(), sharpe_ratio=0, max_drawdown=0, win_rate=0.5, profit_factor=1, total_return=0)
        p['a'] = 2
        assert r1.params['a'] == 1
        assert r2.params['a'] == 1
