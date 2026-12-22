"""
SimTradingRunner 过滤功能测试

Run with:
    python -m pytest tests/test_sim_trading_filter.py -v
"""

import sys
from pathlib import Path
# Fix: ensure project root is in path before standard library selectors is loaded
_project_root = str(Path(__file__).parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import unittest
import pandas as pd
from datetime import datetime, timedelta

from backtests.parallel_backtest_engine import (
    ParallelBacktestEngine, SingleStockResult, SingleStockMetrics
)
from sim_trading_runner import SimTradingRunner


class TestSingleStockMetrics(unittest.TestCase):
    """测试单只股票指标数据结构"""

    def test_metrics_creation(self):
        """测试指标创建"""
        metrics = SingleStockMetrics(
            code='600519',
            total_return=15.5,
            max_drawdown=8.2,
            sharpe_ratio=1.25
        )
        self.assertEqual(metrics.code, '600519')
        self.assertEqual(metrics.total_return, 15.5)
        self.assertEqual(metrics.max_drawdown, 8.2)
        self.assertEqual(metrics.sharpe_ratio, 1.25)

    def test_metrics_with_zero_values(self):
        """测试零值指标"""
        metrics = SingleStockMetrics(
            code='000001',
            total_return=0.0,
            max_drawdown=0.0,
            sharpe_ratio=0.0
        )
        self.assertEqual(metrics.total_return, 0.0)
        self.assertEqual(metrics.sharpe_ratio, 0.0)


class TestGetStockMetrics(unittest.TestCase):
    """测试单只股票指标计算"""

    def setUp(self):
        """初始化测试环境"""
        self.engine = ParallelBacktestEngine(initial_cash=100000)

    def test_metrics_from_single_result(self):
        """测试从单只股票结果计算指标"""
        # 创建一个稳步上涨的单只股票结果
        portfolio_values = [
            {'date': '2024-01-01', 'value': 100000},
            {'date': '2024-01-02', 'value': 101000},
            {'date': '2024-01-03', 'value': 102000},
            {'date': '2024-01-04', 'value': 103000},
            {'date': '2024-01-05', 'value': 105000},  # 5% total return
        ]
        result = SingleStockResult(
            code='600519',
            trades=[],
            portfolio_values=portfolio_values,
            dates=['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05'],
            final_value=105000,
            total_return=5.0,
            benchmark_start=100,
            benchmark_end=105
        )

        metrics = self.engine.get_stock_metrics([result])

        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].code, '600519')
        self.assertEqual(metrics[0].total_return, 5.0)
        self.assertGreaterEqual(metrics[0].max_drawdown, 0)

    def test_metrics_with_drawdown(self):
        """测试回撤计算"""
        # 创建一个先涨后跌的组合值序列
        portfolio_values = [
            {'date': '2024-01-01', 'value': 100000},
            {'date': '2024-01-02', 'value': 110000},  # 涨到最高
            {'date': '2024-01-03', 'value': 105000},  # 跌下来，回撤约4.5%
            {'date': '2024-01-04', 'value': 103000},
            {'date': '2024-01-05', 'value': 102000},
        ]
        result = SingleStockResult(
            code='600519',
            trades=[],
            portfolio_values=portfolio_values,
            dates=['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05'],
            final_value=102000,
            total_return=2.0,
            benchmark_start=100,
            benchmark_end=102
        )

        metrics = self.engine.get_stock_metrics([result])

        self.assertEqual(len(metrics), 1)
        self.assertGreater(metrics[0].max_drawdown, 0)
        self.assertLessEqual(metrics[0].max_drawdown, 100)

    def test_metrics_empty_portfolio(self):
        """测试空组合值"""
        result = SingleStockResult(
            code='600519',
            trades=[],
            portfolio_values=[],
            dates=[],
            final_value=100000,
            total_return=0.0,
            benchmark_start=100,
            benchmark_end=100
        )

        metrics = self.engine.get_stock_metrics([result])

        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].code, '600519')
        self.assertEqual(metrics[0].total_return, 0.0)
        self.assertEqual(metrics[0].max_drawdown, 100.0)
        self.assertEqual(metrics[0].sharpe_ratio, 0.0)

    def test_metrics_multiple_stocks(self):
        """测试多只股票指标"""
        results = [
            SingleStockResult(
                code='600519',
                trades=[],
                portfolio_values=[
                    {'date': '2024-01-01', 'value': 100000},
                    {'date': '2024-01-02', 'value': 105000},
                ],
                dates=['2024-01-01', '2024-01-02'],
                final_value=105000,
                total_return=5.0,
                benchmark_start=100,
                benchmark_end=105
            ),
            SingleStockResult(
                code='000001',
                trades=[],
                portfolio_values=[
                    {'date': '2024-01-01', 'value': 100000},
                    {'date': '2024-01-02', 'value': 98000},
                ],
                dates=['2024-01-01', '2024-01-02'],
                final_value=98000,
                total_return=-2.0,
                benchmark_start=100,
                benchmark_end=98
            ),
        ]

        metrics = self.engine.get_stock_metrics(results)

        self.assertEqual(len(metrics), 2)
        self.assertEqual(metrics[0].code, '600519')
        self.assertEqual(metrics[1].code, '000001')


class TestFilterByBacktest(unittest.TestCase):
    """测试回测过滤功能"""

    def setUp(self):
        """初始化测试环境"""
        self.runner = SimTradingRunner(initial_cash=100000)

    def test_filter_by_backtest_with_mock(self):
        """测试回测过滤（使用mock）"""
        import unittest.mock as mock

        candidates = [
            {'code': '600519', 'name': '茅台'},
            {'code': '000001', 'name': '平安'},
            {'code': '000002', 'name': '万科'},
        ]

        # Mock backtest_engine's run_backtest_with_stock_metrics
        mock_metrics = [
            SingleStockMetrics(code='600519', total_return=15.0, max_drawdown=5.0, sharpe_ratio=1.5),
            SingleStockMetrics(code='000001', total_return=-5.0, max_drawdown=10.0, sharpe_ratio=0.5),
            SingleStockMetrics(code='000002', total_return=8.0, max_drawdown=15.0, sharpe_ratio=1.0),
        ]

        with mock.patch.object(
            self.runner.backtest_engine,
            'run_backtest_with_stock_metrics',
            return_value=(mock.MagicMock(), mock_metrics)
        ):
            # Filter with thresholds: return > 0, drawdown < 20, sharpe > 0.8
            filtered = self.runner.filter_by_backtest(
                candidates,
                min_return=0,
                max_drawdown=20,
                min_sharpe=0.8
            )

            # 600519: return=15 >= 0 ✓, drawdown=5 <= 20 ✓, sharpe=1.5 >= 0.8 ✓ -> PASS
            # 000001: return=-5 < 0 -> FAIL
            # 000002: return=8 >= 0 ✓, drawdown=15 <= 20 ✓, sharpe=1.0 >= 0.8 ✓ -> PASS

            self.assertEqual(len(filtered), 2)
            codes = [c['code'] for c in filtered]
            self.assertIn('600519', codes)
            self.assertIn('000002', codes)

    def test_filter_by_backtest_all_pass(self):
        """测试所有股票都通过过滤"""
        import unittest.mock as mock

        candidates = [
            {'code': '600519', 'name': '茅台'},
            {'code': '000001', 'name': '平安'},
        ]

        mock_metrics = [
            SingleStockMetrics(code='600519', total_return=20.0, max_drawdown=5.0, sharpe_ratio=2.0),
            SingleStockMetrics(code='000001', total_return=15.0, max_drawdown=8.0, sharpe_ratio=1.5),
        ]

        with mock.patch.object(
            self.runner.backtest_engine,
            'run_backtest_with_stock_metrics',
            return_value=(mock.MagicMock(), mock_metrics)
        ):
            filtered = self.runner.filter_by_backtest(
                candidates,
                min_return=-100,  # Very lenient thresholds
                max_drawdown=100,
                min_sharpe=-10
            )

            self.assertEqual(len(filtered), 2)

    def test_filter_by_backtest_none_pass(self):
        """测试没有股票通过过滤"""
        import unittest.mock as mock

        candidates = [
            {'code': '600519', 'name': '茅台'},
            {'code': '000001', 'name': '平安'},
        ]

        mock_metrics = [
            SingleStockMetrics(code='600519', total_return=-20.0, max_drawdown=50.0, sharpe_ratio=-0.5),
            SingleStockMetrics(code='000001', total_return=-15.0, max_drawdown=40.0, sharpe_ratio=-0.3),
        ]

        with mock.patch.object(
            self.runner.backtest_engine,
            'run_backtest_with_stock_metrics',
            return_value=(mock.MagicMock(), mock_metrics)
        ):
            filtered = self.runner.filter_by_backtest(
                candidates,
                min_return=0,  # Strict thresholds
                max_drawdown=10,
                min_sharpe=1.0
            )

            self.assertEqual(len(filtered), 0)

    def test_filter_by_backtest_drawdown_threshold(self):
        """测试回撤阈值过滤"""
        import unittest.mock as mock

        candidates = [
            {'code': '600519', 'name': '茅台'},
            {'code': '000001', 'name': '平安'},
        ]

        mock_metrics = [
            SingleStockMetrics(code='600519', total_return=10.0, max_drawdown=5.0, sharpe_ratio=1.0),
            SingleStockMetrics(code='000001', total_return=10.0, max_drawdown=25.0, sharpe_ratio=1.0),  # 回撤太大
        ]

        with mock.patch.object(
            self.runner.backtest_engine,
            'run_backtest_with_stock_metrics',
            return_value=(mock.MagicMock(), mock_metrics)
        ):
            filtered = self.runner.filter_by_backtest(
                candidates,
                min_return=0,
                max_drawdown=20,  # Only allow drawdown < 20%
                min_sharpe=0
            )

            self.assertEqual(len(filtered), 1)
            self.assertEqual(filtered[0]['code'], '600519')

    def test_filter_by_backtest_sharpe_threshold(self):
        """测试夏普比率阈值过滤"""
        import unittest.mock as mock

        candidates = [
            {'code': '600519', 'name': '茅台'},
            {'code': '000001', 'name': '平安'},
        ]

        mock_metrics = [
            SingleStockMetrics(code='600519', total_return=10.0, max_drawdown=5.0, sharpe_ratio=2.0),
            SingleStockMetrics(code='000001', total_return=10.0, max_drawdown=5.0, sharpe_ratio=0.3),  # 夏普太低
        ]

        with mock.patch.object(
            self.runner.backtest_engine,
            'run_backtest_with_stock_metrics',
            return_value=(mock.MagicMock(), mock_metrics)
        ):
            filtered = self.runner.filter_by_backtest(
                candidates,
                min_return=0,
                max_drawdown=100,
                min_sharpe=1.0  # Only allow sharpe >= 1.0
            )

            self.assertEqual(len(filtered), 1)
            self.assertEqual(filtered[0]['code'], '600519')


class TestFilterIntegration(unittest.TestCase):
    """测试过滤逻辑边界情况"""

    def test_candidate_not_in_metrics(self):
        """测试候选股票不在回测结果中的情况"""
        import unittest.mock as mock

        candidates = [
            {'code': '600519', 'name': '茅台'},
            {'code': '000001', 'name': '平安'},
        ]

        # 只有一只股票在回测结果中
        mock_metrics = [
            SingleStockMetrics(code='600519', total_return=15.0, max_drawdown=5.0, sharpe_ratio=1.5),
        ]

        with mock.patch.object(
            self.runner.backtest_engine,
            'run_backtest_with_stock_metrics',
            return_value=(mock.MagicMock(), mock_metrics)
        ):
            filtered = self.runner.filter_by_backtest(
                candidates,
                min_return=0,
                max_drawdown=100,
                min_sharpe=0
            )

            # 只有600519通过，因为000001不在回测结果中会被跳过
            self.assertEqual(len(filtered), 1)
            self.assertEqual(filtered[0]['code'], '600519')

    def setUp(self):
        """初始化测试环境"""
        self.runner = SimTradingRunner(initial_cash=100000)


if __name__ == '__main__':
    unittest.main()
