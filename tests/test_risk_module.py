"""
Tests for Core Risk Module

测试风控模块的导入和基本功能
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest


class TestRiskModuleImports:
    """测试风控模块导入"""

    def test_import_metrics(self):
        """测试metrics模块导入"""
        from core.risk.metrics import (
            LogLevel,
            RiskEventType,
            RiskMetrics,
            calculate_var,
            calculate_cvar,
            calculate_sharpe_ratio,
            calculate_sortino_ratio,
            calculate_max_drawdown,
            calculate_win_loss_ratio,
            calculate_profit_factor,
            calculate_calmar_ratio,
        )
        assert LogLevel is not None
        assert RiskEventType is not None
        assert RiskMetrics is not None

    def test_import_manager(self):
        """测试manager模块导入"""
        from core.risk.manager import RiskManager, EnhancedRiskControlLogger, RealTimeRiskMonitor
        assert RiskManager is not None
        assert EnhancedRiskControlLogger is not None
        assert RealTimeRiskMonitor is not None

    def test_import_from_package(self):
        """测试从包级别导入"""
        from core.risk import (
            RiskManager,
            RiskMetrics,
            LogLevel,
            RiskEventType,
            calculate_var,
            calculate_sharpe_ratio,
        )
        assert RiskManager is not None
        assert RiskMetrics is not None
        assert LogLevel is not None


class TestRiskMetricsCalculations:
    """测试风险指标计算"""

    def test_calculate_var(self):
        """测试VaR计算"""
        from core.risk.metrics import calculate_var

        returns = [-0.05, -0.02, 0.01, 0.03, -0.01, 0.02, -0.03, 0.01]
        var_95 = calculate_var(returns, 0.95)
        assert var_95 >= 0
        assert var_95 <= max(abs(r) for r in returns)

    def test_calculate_cvar(self):
        """测试CVaR计算"""
        from core.risk.metrics import calculate_cvar

        returns = [-0.05, -0.02, 0.01, 0.03, -0.01, 0.02, -0.03, 0.01]
        cvar_95 = calculate_cvar(returns, 0.95)
        assert cvar_95 >= 0

    def test_calculate_sharpe_ratio(self):
        """测试夏普比率计算"""
        from core.risk.metrics import calculate_sharpe_ratio

        returns = [0.01, 0.02, -0.01, 0.03, 0.01, 0.02, -0.02, 0.01]
        sharpe = calculate_sharpe_ratio(returns)
        assert isinstance(sharpe, float)

    def test_calculate_sortino_ratio(self):
        """测试索提诺比率计算"""
        from core.risk.metrics import calculate_sortino_ratio

        returns = [0.01, 0.02, -0.01, 0.03, 0.01, 0.02, -0.02, 0.01]
        sortino = calculate_sortino_ratio(returns)
        assert isinstance(sortino, float)

    def test_calculate_max_drawdown(self):
        """测试最大回撤计算"""
        from core.risk.metrics import calculate_max_drawdown

        assets = [100000, 105000, 102000, 98000, 103000, 108000]
        max_dd = calculate_max_drawdown(assets)
        assert max_dd >= 0
        assert max_dd <= 0.1  # 大约 6.7%

    def test_calculate_win_loss_ratio(self):
        """测试胜负比计算"""
        from core.risk.metrics import calculate_win_loss_ratio

        trades = [
            {'pnl': 1000},
            {'pnl': -500},
            {'pnl': 2000},
            {'pnl': -300},
            {'pnl': 1500},
        ]
        wl_ratio = calculate_win_loss_ratio(trades)
        assert wl_ratio > 0

    def test_calculate_profit_factor(self):
        """测试盈利因子计算"""
        from core.risk.metrics import calculate_profit_factor

        trades = [
            {'pnl': 1000},
            {'pnl': -500},
            {'pnl': 2000},
            {'pnl': -300},
        ]
        pf = calculate_profit_factor(trades)
        assert pf > 0

    def test_calculate_calmar_ratio(self):
        """测试卡尔玛比率计算"""
        from core.risk.metrics import calculate_calmar_ratio

        returns = [0.01, 0.02, -0.01, 0.03, 0.01, 0.02]
        max_dd = 0.05
        calmar = calculate_calmar_ratio(returns, max_dd)
        assert isinstance(calmar, float)


class TestRiskMetricsDataclass:
    """测试RiskMetrics数据类"""

    def test_risk_metrics_creation(self):
        """测试RiskMetrics创建"""
        from core.risk.metrics import RiskMetrics

        metrics = RiskMetrics(
            var_95=0.03,
            var_99=0.05,
            cvar_95=0.04,
            sharpe_ratio=1.5,
            sortino_ratio=2.0,
            volatility=0.15,
        )
        assert metrics.var_95 == 0.03
        assert metrics.sharpe_ratio == 1.5
        assert metrics.volatility == 0.15

    def test_risk_metrics_defaults(self):
        """测试RiskMetrics默认值"""
        from core.risk.metrics import RiskMetrics

        metrics = RiskMetrics()
        assert metrics.var_95 == 0.0
        assert metrics.sharpe_ratio == 0.0


class TestEnhancedRiskControlLogger:
    """测试增强版风控日志记录器"""

    def test_logger_initialization(self):
        """测试日志记录器初始化"""
        from core.risk import EnhancedRiskControlLogger

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, 'test_risk.db')
            logger = EnhancedRiskControlLogger(db_path)
            assert logger is not None
            assert os.path.exists(db_path)

    def test_log_risk_event(self):
        """测试记录风险事件"""
        from core.risk import EnhancedRiskControlLogger, RiskEventType, LogLevel

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, 'test_risk.db')
            logger = EnhancedRiskControlLogger(db_path)

            event_id = logger.log_risk_event(
                event_type=RiskEventType.DRAWDOWN_LIMIT.value,
                level=LogLevel.WARNING.value,
                message="Test drawdown event",
                details={'drawdown': 0.12, 'threshold': 0.15}
            )
            assert event_id is not None
            assert event_id.startswith('EVT')

    def test_log_trade(self):
        """测试记录交易"""
        from core.risk import EnhancedRiskControlLogger

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, 'test_risk.db')
            logger = EnhancedRiskControlLogger(db_path)

            log_id = logger.log_trade(
                action='BUY',
                code='600519',
                name='贵州茅台',
                price=1800.0,
                shares=100,
                amount=180000.0,
                commission=54.3,
                balance_before=200000.0,
                balance_after=199945.7,
                strategy='MACD',
                order_id='ORD001'
            )
            assert log_id is not None
            assert log_id.startswith('TRD')

    def test_get_risk_summary(self):
        """测试获取风险汇总"""
        from core.risk import EnhancedRiskControlLogger

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, 'test_risk.db')
            logger = EnhancedRiskControlLogger(db_path)

            summary = logger.get_risk_summary()
            assert 'risk_score' in summary
            assert 'risk_level' in summary


class TestRiskManager:
    """测试风控管理器"""

    def test_risk_manager_initialization(self):
        """测试RiskManager初始化"""
        from core.risk import RiskManager

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, 'test_risk.db')
            manager = RiskManager(
                db_path=db_path,
                max_drawdown=0.20,
                max_position=0.80,
            )
            assert manager is not None
            assert manager.alert_thresholds['max_drawdown'] == 0.20
            assert manager.alert_thresholds['max_position'] == 0.80

    def test_risk_manager_invalid_parameters(self):
        """测试RiskManager参数验证"""
        from core.risk import RiskManager

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, 'test_risk.db')
            # 测试超出范围的参数
            with pytest.raises(ValueError):
                RiskManager(db_path=db_path, max_drawdown=1.5)
            with pytest.raises(ValueError):
                RiskManager(db_path=db_path, max_position=-0.1)
            with pytest.raises(ValueError):
                RiskManager(db_path=db_path, max_single_position=2.0)
            with pytest.raises(ValueError):
                RiskManager(db_path=db_path, min_cash_ratio=-0.05)


class TestRiskEventTypes:
    """测试风险事件类型"""

    def test_log_levels(self):
        """测试日志级别"""
        from core.risk import LogLevel

        assert LogLevel.DEBUG.value == "DEBUG"
        assert LogLevel.INFO.value == "INFO"
        assert LogLevel.WARNING.value == "WARNING"
        assert LogLevel.ERROR.value == "ERROR"
        assert LogLevel.CRITICAL.value == "CRITICAL"

    def test_risk_event_types(self):
        """测试风险事件类型"""
        from core.risk import RiskEventType

        assert RiskEventType.POSITION_LIMIT.value == "position_limit"
        assert RiskEventType.DRAWDOWN_LIMIT.value == "drawdown_limit"
        assert RiskEventType.SINGLE_POSITION_LIMIT.value == "single_position"
        assert RiskEventType.CASH_SHORTAGE.value == "cash_shortage"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
