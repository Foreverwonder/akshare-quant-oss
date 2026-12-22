"""
Strategy Framework Split Tests
==============================
验证拆分后的模块功能不变、向后兼容
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime

# --- Imports from split modules ---
from core.strategy.base import BaseStrategy, StockData
from core.strategy.data_models import BacktestTrade, BacktestResult, RiskMetrics, MonthlyReturn
from core.strategy.metrics import (
    calculate_max_drawdown, calculate_sharpe_ratio, calculate_sortino_ratio,
    calculate_calmar_ratio, calculate_var, calculate_cvar,
    calculate_max_consecutive_losses, calculate_win_loss_ratio,
    calculate_profit_factor, calculate_monthly_returns,
)
from core.strategy.risk_management import (
    DynamicDrawdownSizer, RiskManager, AdvancedRiskManager,
    calculate_kelly_position,
)
from core.strategy.decorators import (
    cache_signals, validate_data, safe_signal, log_signal, require_indicator,
)
from core.strategy.helpers import (
    normalize_signal, signal_to_int, int_to_signal, merge_signals,
    count_signal_types, validate_market_data, validate_price_data,
    validate_strategy_params,
)

# --- Backward compatibility: root-level strategy_framework ---
from strategy_framework import (
    BaseStrategy as SFBaseStrategy,
    StockData as SFStockData,
    BacktestTrade as SFBacktestTrade,
    RiskManager as SFRiskManager,
    AdvancedRiskManager as SFAdvancedRiskManager,
    DynamicDrawdownSizer as SFDynamicDrawdownSizer,
    calculate_kelly_position as sfc_kelly,
    calculate_max_drawdown as sfc_max_dd,
    calculate_sharpe_ratio as sfc_sharpe,
    normalize_signal as sfc_normalize,
    signal_to_int as sfc_sig2int,
    cache_signals as sfc_cache,
    TrendFollowingStrategy as SFTrendFollowingStrategy,
    MomentumStrategy as SFMomentumStrategy,
    MACDStrategy as SFMACDStrategy,
    BollingerBandsStrategy as SFBollingerBandsStrategy,
    KDJStrategy as SFKDJStrategy,
)

# --- Strategy classes from core for comparison ---
from core.strategy.trend import TrendFollowingStrategy
from core.strategy.momentum import MomentumStrategy
from core.strategy.macd import MACDStrategy
from core.strategy.bollinger import BollingerBandsStrategy
from core.strategy.kdj import KDJStrategy


# ---------------------------------------------------------------------------
# Test 1: Data Models (BacktestTrade, BacktestResult, RiskMetrics, MonthlyReturn)
# ---------------------------------------------------------------------------

class TestDataModels:

    def test_backtest_trade_to_dict(self):
        trade = BacktestTrade(
            date='2024-01-15', action='BUY', code='000001',
            price=10.5, shares=100, pnl=50.0, notes='test'
        )
        d = trade.to_dict()
        assert d['date'] == '2024-01-15'
        assert d['action'] == 'BUY'
        assert d['code'] == '000001'
        assert d['price'] == 10.5
        assert d['shares'] == 100
        assert d['pnl'] == 50.0
        assert d['notes'] == 'test'

    def test_backtest_result_fields(self):
        res = BacktestResult(
            strategy_name='test', total_return=10.5, max_drawdown=5.0,
            win_rate=0.6, trade_count=20, sharpe_ratio=1.2, annual_return=15.0
        )
        assert res.strategy_name == 'test'
        assert res.total_return == 10.5
        assert res.sharpe_ratio == 1.2

    def test_risk_metrics_to_dict(self):
        rm = RiskMetrics(
            var_95=0.02, var_99=0.03, cvar_95=0.025,
            max_consecutive_loss=3, win_loss_ratio=1.5, profit_factor=1.8,
            beta=1.1, alpha=0.05, tracking_error=0.08
        )
        d = rm.to_dict()
        assert d['var_95'] == 2.0
        assert d['var_99'] == 3.0
        assert d['cvar_95'] == 2.5
        assert d['max_consecutive_loss'] == 3
        assert d['win_loss_ratio'] == 1.5
        assert d['profit_factor'] == 1.8
        assert d['beta'] == 1.1
        assert d['alpha'] == 5.0
        assert d['tracking_error'] == 8.0

    def test_monthly_return_to_dict(self):
        mr = MonthlyReturn(year=2024, month=3, start_value=100000, end_value=105000, return_pct=0.05)
        d = mr.to_dict()
        assert d['year'] == 2024
        assert d['month'] == 3
        assert d['return_pct'] == 0.05


# ---------------------------------------------------------------------------
# Test 2: Risk Management (RiskManager, DynamicDrawdownSizer, calculate_kelly_position)
# ---------------------------------------------------------------------------

class TestRiskManagement:

    def test_risk_manager_fixed_position(self):
        rm = RiskManager(position_sizing='fixed', max_position_pct=0.20)
        shares = rm.calculate_position_size(cash=100000, price=10.0)
        assert shares == 2000  # 100000 * 0.20 / 10 = 2000

    def test_risk_manager_risk_based_position(self):
        rm = RiskManager(position_sizing='risk_based', risk_per_trade_pct=0.02, stop_loss_pct=0.07)
        shares = rm.calculate_position_size(cash=100000, price=10.0)
        # risk_amount = 100000 * 0.02 = 2000, stop_distance = 10 * 0.07 = 0.7
        # shares = int(2000 / 0.7 / 100) * 100 = int(28.57) * 100 = 2800 ≈  but truncated
        expected = int(2000 / 0.7 / 100) * 100
        assert shares == expected

    def test_risk_manager_open_close_position(self):
        rm = RiskManager()
        rm.open_position('000001', entry_price=10.0, shares=100, date='2024-01-01')
        assert '000001' in rm.positions
        info = rm.get_position_info('000001')
        assert info['entry_price'] == 10.0
        closed = rm.close_position('000001')
        assert closed is not None
        assert rm.get_position_info('000001') is None

    def test_risk_manager_stop_loss_trigger(self):
        rm = RiskManager(stop_loss_pct=0.07)
        rm.open_position('000001', entry_price=10.0, shares=100)
        assert not rm.check_stop_loss('000001', 9.5)
        assert rm.check_stop_loss('000001', 9.0)   # 10 * (1 - 0.07) = 9.3

    def test_risk_manager_take_profit_trigger(self):
        rm = RiskManager(take_profit_pct=0.15)
        rm.open_position('000001', entry_price=10.0, shares=100)
        assert rm.check_take_profit('000001', 12.0)
        assert not rm.check_take_profit('000001', 11.0)

    def test_dynamic_drawdown_sizer_no_drawdown(self):
        sizer = DynamicDrawdownSizer(max_allowed_dd=0.20, power=1.5, min_position_pct=0.25)
        assert sizer.get_position_multiplier(0.0) == 1.0

    def test_dynamic_drawdown_sizer_max_drawdown(self):
        sizer = DynamicDrawdownSizer(max_allowed_dd=0.20, power=1.5, min_position_pct=0.25)
        assert sizer.get_position_multiplier(0.20) == 0.25

    def test_dynamic_drawdown_sizer_partial(self):
        sizer = DynamicDrawdownSizer(max_allowed_dd=0.20, power=1.5, min_position_pct=0.25)
        mult = sizer.get_position_multiplier(0.10)  # 50% of max
        # 1 - (0.5)^1.5 = 1 - 0.3535 ≈ 0.646
        assert 0.6 < mult < 0.7

    def test_calculate_kelly_position(self):
        kelly = calculate_kelly_position(win_rate=0.6, avg_win=150, avg_loss=100)
        # b = 1.5, k = (0.6*1.5 - 0.4) / 1.5 = (0.9-0.4)/1.5 = 0.333
        # half kelly ≈ 0.166
        assert 0.15 < kelly < 0.18

    def test_calculate_kelly_position_negative(self):
        kelly = calculate_kelly_position(win_rate=0.3, avg_win=100, avg_loss=150)
        assert kelly == 0.0

    def test_advanced_risk_manager_open_position(self):
        arm = AdvancedRiskManager()
        arm.open_position('000001', entry_price=10.0, shares=100, date='2024-01-01')
        assert '000001' in arm.positions
        assert arm.positions['000001']['entry_price'] == 10.0

    def test_advanced_risk_manager_reduce_position(self):
        arm = AdvancedRiskManager()
        arm.open_position('000001', entry_price=10.0, shares=500)
        arm.reduce_position('000001', 200)
        assert arm.positions['000001']['shares'] == 300

    def test_advanced_risk_manager_reduce_full_position(self):
        arm = AdvancedRiskManager()
        arm.open_position('000001', entry_price=10.0, shares=200)
        arm.reduce_position('000001', 200)
        assert '000001' not in arm.positions

    def test_advanced_risk_manager_check_portfolio_drawdown(self):
        arm = AdvancedRiskManager(max_drawdown_pct=0.15)
        triggered, reason = arm.check_portfolio_drawdown(85000, 100000)
        assert triggered is True
        assert '15.0%' in reason

    def test_advanced_risk_manager_check_portfolio_drawdown_ok(self):
        arm = AdvancedRiskManager(max_drawdown_pct=0.15)
        triggered, reason = arm.check_portfolio_drawdown(95000, 100000)
        assert triggered is False


# ---------------------------------------------------------------------------
# Test 3: Decorators
# ---------------------------------------------------------------------------

class TestDecorators:

    def test_safe_signal_normal(self):
        @safe_signal(fallback_signal=['HOLD'])
        def good_func(self, code, df):
            return ['BUY']
        assert good_func(None, '000001', pd.DataFrame()) == ['BUY']

    def test_safe_signal_handles_exception(self):
        @safe_signal(fallback_signal=['HOLD'])
        def bad_func(self, code, df):
            raise Exception("test")
        result = bad_func(None, '000001', pd.DataFrame())
        assert result == ['HOLD']

    def test_cache_signals_returns_same_result(self):
        call_count = [0]

        class DemoStrategy:
            name = "Demo"

            @cache_signals()
            def generate_signals(self, code, df):
                call_count[0] += 1
                return ['BUY']

        strat = DemoStrategy()
        df = pd.DataFrame({'close': [10.0, 11.0, 12.0], 'open': [9.0, 10.0, 11.0],
                           'high': [11.0, 12.0, 13.0], 'low': [9.0, 10.0, 11.0]})

        r1 = strat.generate_signals('000001', df)
        r2 = strat.generate_signals('000001', df)
        assert r1 == r2
        assert call_count[0] == 1

    def test_validate_data_with_empty_df(self):
        @validate_data(min_rows=5)
        def gen_sig(self, code, df):
            return ['BUY']
        df = pd.DataFrame({'close': [1, 2], 'open': [1, 2], 'high': [2, 3], 'low': [1, 2]})
        assert gen_sig(None, '000001', df) == ['HOLD']

    def test_log_signal_records_call(self):
        class TestStrat:
            name = "Test"
            _signal_log = []

            @log_signal
            def generate_signals(self, code, df):
                return ['BUY']

        strat = TestStrat()
        df = pd.DataFrame({'close': [10.0]})
        strat.generate_signals('000001', df)
        assert len(strat._signal_log) == 1
        assert strat._signal_log[0]['code'] == '000001'
        assert strat._signal_log[0]['result'] == ['BUY']


# ---------------------------------------------------------------------------
# Test 4: Helpers
# ---------------------------------------------------------------------------

class TestHelpers:

    @pytest.mark.parametrize("signals,expected", [
        (['BUY'], 'BUY'),
        (['sell'], 'SELL'),
        (['Hold'], 'HOLD'),
        ([], 'HOLD'),
        ({'action': 'BUY'}, 'BUY'),
        ('sell', 'SELL'),
    ])
    def test_normalize_signal(self, signals, expected):
        assert normalize_signal(signals) == expected

    @pytest.mark.parametrize("signal,expected", [
        ('BUY', 1), ('SELL', -1), ('HOLD', 0), ('buy', 1),
    ])
    def test_signal_to_int(self, signal, expected):
        assert signal_to_int(signal) == expected

    @pytest.mark.parametrize("value,expected", [
        (1, 'BUY'), (-1, 'SELL'), (0, 'HOLD'), (99, 'HOLD'),
    ])
    def test_int_to_signal(self, value, expected):
        assert int_to_signal(value) == expected

    def test_merge_signals_buy_majority(self):
        signals = [['BUY'], ['BUY'], ['SELL']]
        assert merge_signals(signals) == 'BUY'

    def test_merge_signals_sell_majority(self):
        signals = [['BUY'], ['SELL'], ['SELL']]
        assert merge_signals(signals) == 'SELL'

    def test_count_signal_types(self):
        signals = [['BUY'], ['SELL'], ['HOLD'], ['BUY']]
        counts = count_signal_types(signals)
        assert counts['BUY'] == 2
        assert counts['SELL'] == 1
        assert counts['HOLD'] == 1

    def test_validate_market_data(self):
        assert validate_market_data({'000001': StockData('000001', 'test', pd.DataFrame(), [])}) is True
        assert validate_market_data({}) is False
        assert validate_market_data(None) is False
        assert validate_market_data("not a dict") is False

    def test_validate_price_data(self):
        df = pd.DataFrame({
            'open': [1, 2, 3, 4, 5, 6], 'high': [2, 3, 4, 5, 6, 7],
            'low': [1, 2, 3, 4, 5, 6], 'close': [2, 3, 4, 5, 6, 7],
            'volume': [100, 200, 300, 400, 500, 600]
        })
        assert validate_price_data(df) is True
        assert validate_price_data(None) is False
        assert validate_price_data(pd.DataFrame()) is False
        # min_rows test
        small_df = pd.DataFrame({
            'open': [1, 2], 'high': [2, 3], 'low': [1, 2], 'close': [2, 3]
        })
        assert validate_price_data(small_df, min_rows=1) is True
        assert validate_price_data(small_df, min_rows=5) is False

    def test_validate_strategy_params_valid(self):
        valid, errors = validate_strategy_params({'short_ma': 5, 'long_ma': 20})
        assert valid is True
        assert len(errors) == 0

    def test_validate_strategy_params_negative(self):
        valid, errors = validate_strategy_params({'short_ma': -5})
        assert valid is False
        assert len(errors) > 0


# ---------------------------------------------------------------------------
# Test 5: Backward Compatibility (root strategy_framework → core.strategy)
# ---------------------------------------------------------------------------

class TestBackwardCompatibility:

    def test_base_strategy_same(self):
        assert SFBaseStrategy is BaseStrategy

    def test_stock_data_same(self):
        assert SFStockData is StockData

    def test_backtest_trade_same(self):
        assert SFBacktestTrade is BacktestTrade

    def test_risk_manager_same(self):
        assert SFRiskManager is RiskManager

    def test_advanced_risk_manager_same(self):
        assert SFAdvancedRiskManager is AdvancedRiskManager

    def test_dynamic_drawdown_sizer_same(self):
        assert SFDynamicDrawdownSizer is DynamicDrawdownSizer

    def test_kelly_same(self):
        assert calculate_kelly_position(0.6, 150, 100) == sfc_kelly(0.6, 150, 100)

    def test_max_drawdown_same(self):
        prices = pd.Series([100, 105, 95, 110, 90])
        assert calculate_max_drawdown(prices) == sfc_max_dd(prices)

    def test_sharpe_same(self):
        returns = pd.Series([0.01, -0.005, 0.02, -0.01, 0.015])
        assert abs(calculate_sharpe_ratio(returns) - sfc_sharpe(returns)) < 1e-10

    def test_normalize_signal_same(self):
        assert normalize_signal(['BUY']) == sfc_normalize(['BUY'])

    def test_signal_to_int_same(self):
        assert signal_to_int('SELL') == sfc_sig2int('SELL')

    def test_cache_signals_importable(self):
        assert sfc_cache is cache_signals

    def test_strategy_classes_same(self):
        assert SFTrendFollowingStrategy is TrendFollowingStrategy
        assert SFMomentumStrategy is MomentumStrategy
        assert SFMACDStrategy is MACDStrategy
        assert SFBollingerBandsStrategy is BollingerBandsStrategy
        assert SFKDJStrategy is KDJStrategy


# ---------------------------------------------------------------------------
# Test 6: Metrics functions
# ---------------------------------------------------------------------------

class TestMetricsFunctions:

    def test_max_drawdown_simple(self):
        prices = pd.Series([100, 110, 90, 95, 80])
        dd = calculate_max_drawdown(prices)
        assert abs(dd - 0.2727) < 0.01  # (80-110)/110 ≈ -0.2727

    def test_max_drawdown_no_drawdown(self):
        prices = pd.Series([100, 110, 120, 130])
        dd = calculate_max_drawdown(prices)
        assert dd == 0.0

    def test_sharpe_zero_vol(self):
        returns = pd.Series([0.01, 0.01, 0.01])
        assert calculate_sharpe_ratio(returns) == 0.0

    def test_sharpe_short_series(self):
        returns = pd.Series([0.01])
        assert calculate_sharpe_ratio(returns) == 0.0

    def test_max_consecutive_losses(self):
        returns = pd.Series([0.01, -0.02, -0.01, 0.03, -0.01, -0.02, -0.03, 0.01])
        assert calculate_max_consecutive_losses(returns) == 3

    def test_win_loss_ratio(self):
        trades = [
            BacktestTrade('2024-01-01', 'BUY', '001', 10, 100, 50),
            BacktestTrade('2024-01-02', 'BUY', '002', 10, 100, -30),
            BacktestTrade('2024-01-03', 'BUY', '003', 10, 100, 60),
            BacktestTrade('2024-01-04', 'BUY', '004', 10, 100, -20),
        ]
        ratio = calculate_win_loss_ratio(trades)
        # avg_win = (50+60)/2 = 55, avg_loss = (30+20)/2 = 25, ratio = 55/25 = 2.2
        assert abs(ratio - 2.2) < 0.01

    def test_profit_factor(self):
        trades = [
            BacktestTrade('2024-01-01', 'BUY', '001', 10, 100, 100),
            BacktestTrade('2024-01-02', 'BUY', '002', 10, 100, -50),
        ]
        pf = calculate_profit_factor(trades)
        assert pf == 2.0  # 100/50

    def test_calmar_ratio(self):
        from core.strategy.metrics import calculate_calmar_ratio
        assert abs(calculate_calmar_ratio(0.15, 0.10) - 1.5) < 1e-9

    def test_calmar_ratio_zero_dd(self):
        from core.strategy.metrics import calculate_calmar_ratio
        assert calculate_calmar_ratio(0.15, 0.0) == 0.0

    def test_monthly_returns(self):
        portfolio = [
            {'date': '2024-01-01', 'value': 100000},
            {'date': '2024-01-15', 'value': 102000},
            {'date': '2024-01-31', 'value': 105000},
            {'date': '2024-02-01', 'value': 105000},
            {'date': '2024-02-15', 'value': 103000},
        ]
        monthly = calculate_monthly_returns(portfolio)
        assert len(monthly) == 2
        assert monthly[0].year == 2024
        assert monthly[0].month == 1
        assert abs(monthly[0].return_pct - 0.05) < 0.001
        assert abs(monthly[1].return_pct - (-0.019)) < 0.001

    def test_var_calculation(self):
        from core.strategy.metrics import calculate_var
        np.random.seed(42)
        returns = pd.Series(np.random.randn(100) * 0.02)
        var_95 = calculate_var(returns, 0.95)
        assert var_95 > 0
        assert var_95 < 0.1

    def test_cvar_larger_than_var(self):
        from core.strategy.metrics import calculate_var, calculate_cvar
        np.random.seed(42)
        returns = pd.Series(np.random.randn(100) * 0.02)
        var = calculate_var(returns, 0.95)
        cvar = calculate_cvar(returns, 0.95)
        assert cvar >= var
