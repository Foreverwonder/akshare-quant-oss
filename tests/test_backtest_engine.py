"""
Backtest Engine and Strategy Framework Tests

Run with:
    python -m pytest tests/test_backtest_engine.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from backtests.backtest_engine import BacktestEngine, OptimizedBacktestEngine, DetailedBacktestResult
from backtests.parallel_backtest_engine import ParallelBacktestEngine, SingleStockResult
from strategy_framework import (
    TrendFollowingStrategy, MultiFactorStrategy, MomentumStrategy,
    MACDStrategy, BollingerBandsStrategy, KDJStrategy,
    BacktestTrade, calculate_sortino_ratio, calculate_calmar_ratio,
    calculate_volatility, calculate_risk_metrics, calculate_monthly_returns,
    calculate_annual_returns, RiskMetrics
)


class TestBacktestEngine(unittest.TestCase):
    """测试回测引擎"""

    def setUp(self):
        """初始化测试环境"""
        self.engine = BacktestEngine(initial_cash=100000)

    def test_initial_state(self):
        """测试初始状态"""
        self.assertEqual(self.engine.initial_cash, 100000)
        self.assertEqual(self.engine.commission_rate, 0.0003)
        self.assertEqual(self.engine.stamp_tax, 0.001)

    def test_empty_result_structure(self):
        """测试空结果结构"""
        from backtests.backtest_engine import DetailedBacktestResult
        result = DetailedBacktestResult(
            strategy_name='TestStrategy',
            total_return=-99.0,
            max_drawdown=100.0,
            win_rate=0.0,
            trade_count=0,
            sharpe_ratio=0.0,
            annual_return=-99.0,
            sortino_ratio=0.0,
            calmar_ratio=0.0,
            volatility=0.0,
            trades=[],
            portfolio_values=[],
            benchmark_values=[],
            initial_cash=100000,
            final_value=0.0
        )
        self.assertEqual(result.total_return, -99.0)
        self.assertEqual(result.max_drawdown, 100.0)
        self.assertEqual(result.trade_count, 0)
        self.assertEqual(result.strategy_name, 'TestStrategy')

    def test_backtest_with_mock_data(self):
        """测试使用模拟数据的回测"""
        # 创建简单的上涨行情数据
        dates = pd.date_range('2024-01-01', periods=100)
        np.random.seed(42)
        close = 100 + np.cumsum(np.random.randn(100) * 0.5 + 0.5)  # 趋势上涨

        df = pd.DataFrame({
            'close': close,
            'open': close * 0.99,
            'high': close * 1.02,
            'low': close * 0.98,
            'volume': np.random.randint(1000000, 10000000, 100)
        }, index=dates)

        # 使用模拟数据替换实际数据获取
        import unittest.mock as mock
        with mock.patch('backtests.backtest_engine.fetch_historical_data') as mock_fetch:
            mock_fetch.return_value = df

            strategy = TrendFollowingStrategy(5, 20)
            result = self.engine.run_backtest(strategy, ['TEST'], end_date='20241231')

            # 在上涨行情中应该有一些交易
            self.assertIsNotNone(result)
            self.assertIsInstance(result, DetailedBacktestResult)


class TestParallelBacktestEngine(unittest.TestCase):
    """测试并行回测引擎"""

    def setUp(self):
        """初始化测试环境"""
        self.engine = ParallelBacktestEngine(initial_cash=100000)

    def test_initial_state(self):
        """测试初始状态"""
        self.assertEqual(self.engine.initial_cash, 100000)
        self.assertGreaterEqual(self.engine.n_workers, 1)

    def test_empty_result_structure(self):
        """测试空结果结构"""
        result = self.engine._empty_result('TestStrategy', 1.0)
        self.assertEqual(result.total_return, -99.0)
        self.assertEqual(result.execution_time, 1.0)
        self.assertEqual(result.strategy_name, 'TestStrategy')


class TestSingleStockResult(unittest.TestCase):
    """测试单只股票结果"""

    def test_result_creation(self):
        """测试结果创建"""
        result = SingleStockResult(
            code='600519',
            trades=[],
            portfolio_values=[{'date': '2024-01-01', 'value': 100000}],
            dates=['2024-01-01'],
            final_value=105000,
            total_return=5.0,
            benchmark_start=100,
            benchmark_end=105
        )

        self.assertEqual(result.code, '600519')
        self.assertEqual(result.final_value, 105000)
        self.assertEqual(result.total_return, 5.0)


class TestRiskMetrics(unittest.TestCase):
    """测试风险指标计算"""

    def test_calculate_sortino_ratio(self):
        """测试Sortino比率计算"""
        # 创建模拟收益率
        returns = pd.Series([0.01, -0.02, 0.015, -0.005, 0.02, 0.01, -0.01, 0.005])
        sortino = calculate_sortino_ratio(returns)
        self.assertIsInstance(sortino, float)

    def test_calculate_calmar_ratio(self):
        """测试Calmar比率计算"""
        calmar = calculate_calmar_ratio(0.15, 0.10)  # 15%收益，10%回撤
        self.assertAlmostEqual(calmar, 1.5, places=5)

    def test_calculate_volatility(self):
        """测试波动率计算"""
        returns = pd.Series([0.01, -0.02, 0.015, -0.005, 0.02])
        vol = calculate_volatility(returns)
        self.assertIsInstance(vol, float)
        self.assertGreaterEqual(vol, 0)

    def test_calculate_monthly_returns(self):
        """测试月度收益计算"""
        portfolio_values = []
        base_date = datetime(2024, 1, 1)
        value = 100000
        for i in range(90):
            d = base_date + timedelta(days=i)
            value = value * (1 + np.random.randn() * 0.01)
            portfolio_values.append({'date': d.strftime('%Y-%m-%d'), 'value': value})

        monthly = calculate_monthly_returns(portfolio_values)
        self.assertIsInstance(monthly, list)


class TestTrendFollowingStrategy(unittest.TestCase):
    """测试趋势跟踪策略"""

    def setUp(self):
        """初始化测试环境"""
        self.strategy = TrendFollowingStrategy(5, 20)

    def test_strategy_name(self):
        """测试策略名称"""
        self.assertIn('趋势跟踪', self.strategy.name)

    def test_generate_signals_insufficient_data(self):
        """测试数据不足时的信号"""
        # 创建短于20日的数据
        dates = pd.date_range('2024-01-01', periods=10)
        df = pd.DataFrame({
            'close': [100 + i for i in range(10)],
            'open': [100 + i for i in range(10)],
            'high': [105 + i for i in range(10)],
            'low': [95 + i for i in range(10)],
        }, index=dates)

        signals = self.strategy.generate_signals('TEST', df)
        self.assertEqual(signals, ['HOLD'])

    def test_generate_signals_with_data(self):
        """测试正常数据的信号生成"""
        # 创建足够的趋势数据
        dates = pd.date_range('2024-01-01', periods=60)
        np.random.seed(42)

        # 创建一个先上涨后下跌的行情
        close = []
        for i in range(60):
            if i < 30:
                close.append(100 + i * 0.5)  # 上涨
            else:
                close.append(115 - (i - 30) * 0.5)  # 下跌

        df = pd.DataFrame({
            'close': close,
            'open': close,
            'high': [c * 1.01 for c in close],
            'low': [c * 0.99 for c in close],
        }, index=dates)

        signals = self.strategy.generate_signals('TEST', df)
        self.assertIsInstance(signals, list)


class TestMomentumStrategy(unittest.TestCase):
    """测试动量策略"""

    def setUp(self):
        """初始化测试环境"""
        self.strategy = MomentumStrategy()

    def test_strategy_name(self):
        """测试策略名称"""
        self.assertIn('动量', self.strategy.name)

    def test_rsi_calculation(self):
        """测试RSI计算"""
        # 创建持续上涨的数据 - RSI应该>70，产生SELL信号
        dates = pd.date_range('2024-01-01', periods=30)
        close = [100 + i for i in range(30)]

        df = pd.DataFrame({
            'close': close,
            'open': close,
            'high': close,
            'low': close,
        }, index=dates)

        signals = self.strategy.generate_signals('TEST', df)
        self.assertEqual(signals, ['SELL'])  # RSI应该高于70超买，产生SELL


class TestMACDStrategy(unittest.TestCase):
    """测试MACD策略"""

    def setUp(self):
        """初始化测试环境"""
        self.strategy = MACDStrategy()

    def test_strategy_name(self):
        """测试策略名称"""
        self.assertIn('MACD', self.strategy.name)


class TestBollingerBandsStrategy(unittest.TestCase):
    """测试布林带策略"""

    def setUp(self):
        """初始化测试环境"""
        self.strategy = BollingerBandsStrategy()

    def test_strategy_name(self):
        """测试策略名称"""
        self.assertIn('布林带', self.strategy.name)


class TestKDJStrategy(unittest.TestCase):
    """测试KDJ策略"""

    def setUp(self):
        """初始化测试环境"""
        self.strategy = KDJStrategy()

    def test_strategy_name(self):
        """测试策略名称"""
        self.assertIn('KDJ', self.strategy.name)


class TestBacktestTrade(unittest.TestCase):
    """测试交易记录"""

    def test_trade_creation(self):
        """测试交易记录创建"""
        trade = BacktestTrade(
            date='2024-01-01',
            action='BUY',
            code='600519',
            price=1800.0,
            shares=100,
            pnl=0.0
        )

        self.assertEqual(trade.date, '2024-01-01')
        self.assertEqual(trade.action, 'BUY')
        self.assertEqual(trade.code, '600519')
        self.assertEqual(trade.price, 1800.0)
        self.assertEqual(trade.shares, 100)
        self.assertEqual(trade.pnl, 0.0)

    def test_trade_to_dict(self):
        """测试交易记录转字典"""
        trade = BacktestTrade(
            date='2024-01-01',
            action='BUY',
            code='600519',
            price=1800.0,
            shares=100,
            pnl=0.0
        )

        d = trade.to_dict()
        self.assertEqual(d['date'], '2024-01-01')
        self.assertEqual(d['action'], 'BUY')
        self.assertEqual(d['code'], '600519')


class TestDetailedBacktestResult(unittest.TestCase):
    """测试回测结果"""

    def test_result_to_dict(self):
        """测试结果转字典"""
        result = DetailedBacktestResult(
            strategy_name='TestStrategy',
            total_return=15.5,
            max_drawdown=8.2,
            win_rate=60.0,
            trade_count=10,
            sharpe_ratio=1.5,
            annual_return=12.0,
            sortino_ratio=2.0,
            calmar_ratio=1.5,
            volatility=15.0,
            trades=[],
            portfolio_values=[],
            benchmark_values=[],
            initial_cash=100000,
            final_value=115500
        )

        d = result.to_dict()
        self.assertEqual(d['strategy_name'], 'TestStrategy')
        self.assertEqual(d['total_return'], 15.5)
        self.assertEqual(d['trade_count'], 10)


if __name__ == '__main__':
    unittest.main()
