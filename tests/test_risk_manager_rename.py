"""
测试 RiskManager 命名冲突解决 (P9-25)

验证:
1. TradingRiskManager 和 StrategyRiskManager 是两个不同的类
2. 两个类职责分离清晰
3. 向后兼容别名 RiskManager 正常工作
4. 所有导入路径都能工作
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest


# ============================================================
# 1. 命名冲突解决 - 两个独立的类
# ============================================================

class TestRiskManagerNaming:
    """测试两个 RiskManager 类的命名和区分"""

    def test_trading_risk_manager_exists(self):
        """TradingRiskManager 应可从 core.strategy.risk_manager 导入"""
        from core.strategy.risk_manager import TradingRiskManager
        mgr = TradingRiskManager(stop_loss_pct=0.08)
        assert mgr.stop_loss_pct == 0.08
        assert hasattr(mgr, 'positions')

    def test_strategy_risk_manager_exists(self):
        """StrategyRiskManager 应可从 core.risk.manager 导入"""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test.db")
            from core.risk.manager import StrategyRiskManager
            mgr = StrategyRiskManager(db_path=db_path, max_drawdown=0.2)
            assert hasattr(mgr, 'logger')
            assert hasattr(mgr, 'monitor')

    def test_two_classes_are_different(self):
        """TradingRiskManager 和 StrategyRiskManager 必须是不同的类"""
        from core.strategy.risk_manager import TradingRiskManager
        from core.risk.manager import StrategyRiskManager
        assert TradingRiskManager is not StrategyRiskManager
        assert TradingRiskManager.__name__ == 'TradingRiskManager'
        assert StrategyRiskManager.__name__ == 'StrategyRiskManager'

    def test_trading_risk_manager_has_trade_level_features(self):
        """TradingRiskManager 应具备交易级特征: 止损/止盈/移动止损/冻结"""
        from core.strategy.risk_manager import TradingRiskManager
        mgr = TradingRiskManager()
        # 交易级特征
        assert hasattr(mgr, 'stop_loss_pct')
        assert hasattr(mgr, 'take_profit_pct')
        assert hasattr(mgr, 'trailing_stop_pct')
        assert hasattr(mgr, 'is_frozen')
        assert hasattr(mgr, 'record_stop_loss')
        assert hasattr(mgr, 'can_open_position')
        assert hasattr(mgr, 'open_position')
        assert hasattr(mgr, 'close_position')

    def test_strategy_risk_manager_has_strategy_level_features(self):
        """StrategyRiskManager 应具备策略级特征: 监控/日志/VaR/CVaR"""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test.db")
            from core.risk.manager import StrategyRiskManager
            mgr = StrategyRiskManager(db_path=db_path)
            # 策略级特征
            assert hasattr(mgr, 'logger')
            assert hasattr(mgr, 'monitor')
            assert hasattr(mgr, 'check_risks')
            assert hasattr(mgr, 'log_trade')
            assert hasattr(mgr, 'calculate_portfolio_metrics')
            assert hasattr(mgr, 'check_signal_confidence')


# ============================================================
# 2. 向后兼容别名
# ============================================================

class TestBackwardCompatibility:
    """测试向后兼容别名 RiskManager 是否指向正确的类"""

    def test_strategy_risk_manager_compat_alias(self):
        """core.risk.manager.RiskManager 应指向 StrategyRiskManager"""
        from core.risk.manager import RiskManager, StrategyRiskManager
        assert RiskManager is StrategyRiskManager

    def test_strategy_risk_manager_compat_init(self):
        """core.risk 的 RiskManager 应可通过 db_path/max_drawdown 初始化"""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test.db")
            from core.risk.manager import RiskManager
            mgr = RiskManager(db_path=db_path, max_drawdown=0.15)
            assert hasattr(mgr, 'logger')
            assert hasattr(mgr, 'monitor')

    def test_trading_risk_manager_compat_alias(self):
        """core.strategy.risk_manager.RiskManager 应指向 TradingRiskManager"""
        from core.strategy.risk_manager import RiskManager, TradingRiskManager
        assert RiskManager is TradingRiskManager

    def test_trading_risk_manager_compat_init(self):
        """core.strategy 的 RiskManager 应可通过 stop_loss_pct 初始化"""
        from core.strategy.risk_manager import RiskManager
        mgr = RiskManager(stop_loss_pct=0.06, take_profit_pct=0.12)
        assert mgr.stop_loss_pct == 0.06
        assert mgr.take_profit_pct == 0.12


# ============================================================
# 3. 模块级导入 (__init__.py)
# ============================================================

class TestModuleLevelImports:
    """测试包级导入是否正确"""

    def test_core_risk_exports_strategy_risk_manager(self):
        """core.risk 应导出 StrategyRiskManager 和兼容别名"""
        from core.risk import StrategyRiskManager, RiskManager
        assert StrategyRiskManager.__name__ == 'StrategyRiskManager'
        assert RiskManager is StrategyRiskManager

    def test_core_strategy_exports_trading_risk_manager(self):
        """core.strategy 应导出 TradingRiskManager 和兼容别名"""
        from core.strategy import TradingRiskManager, RiskManager
        assert TradingRiskManager.__name__ == 'TradingRiskManager'
        assert RiskManager is TradingRiskManager

    def test_risk_management_compat_layer(self):
        """core.strategy.risk_management 兼容层应可用"""
        from core.strategy.risk_management import TradingRiskManager, RiskManager
        assert RiskManager is TradingRiskManager

    def test_strategy_framework_exports_both(self):
        """strategy_framework 应导出两个 Manager"""
        from strategy_framework import TradingRiskManager, RiskManager
        assert TradingRiskManager.__name__ == 'TradingRiskManager'
        assert RiskManager is TradingRiskManager


# ============================================================
# 4. 功能完整性
# ============================================================

class TestFunctionalIntegrity:
    """测试重命名后各功能仍然正常工作"""

    def test_trading_risk_manager_stop_loss(self):
        """TradingRiskManager 的止损功能应正常"""
        from core.strategy.risk_manager import TradingRiskManager
        mgr = TradingRiskManager(stop_loss_pct=0.05)
        mgr.open_position('600519', entry_price=100.0, shares=100)
        # stop_price = 100 * (1 - 0.05) = 95.0
        assert mgr.check_stop_loss('600519', current_price=94.0) is True  # 94 < 95, 止损
        assert mgr.check_stop_loss('600519', current_price=95.0) is True  # 95 <= 95, 止损
        assert mgr.check_stop_loss('600519', current_price=96.0) is False  # 96 > 95, 不止损
        assert mgr.check_stop_loss('600519', current_price=110.0) is False  # 盈利

    def test_trading_risk_manager_take_profit(self):
        """TradingRiskManager 的止盈功能应正常"""
        from core.strategy.risk_manager import TradingRiskManager
        mgr = TradingRiskManager(take_profit_pct=0.10)
        mgr.open_position('000001', entry_price=50.0, shares=200)
        assert mgr.check_take_profit('000001', current_price=54.0) is False
        assert mgr.check_take_profit('000001', current_price=56.0) is True

    def test_trading_risk_manager_consecutive_freeze(self):
        """TradingRiskManager 的连续止损冻结应正常"""
        from core.strategy.risk_manager import TradingRiskManager
        mgr = TradingRiskManager(freeze_after_consecutive=3,
                                  freeze_duration_minutes=30,
                                  enable_consecutive_freeze=True)
        assert mgr.is_frozen() is False
        mgr.record_stop_loss('600519')
        mgr.record_stop_loss('000001')
        assert mgr.is_frozen() is False
        mgr.record_stop_loss('300750')  # 第三次，触发冻结
        assert mgr.is_frozen() is True
        mgr.unfreeze()
        assert mgr.is_frozen() is False

    def test_trading_risk_manager_position_sizing(self):
        """TradingRiskManager 的仓位计算应正常"""
        from core.strategy.risk_manager import TradingRiskManager
        mgr = TradingRiskManager(position_sizing='fixed',
                                  max_position_pct=0.20)
        shares = mgr.calculate_position_size(cash=100000, price=50.0)
        assert shares > 0
        assert shares % 100 == 0

    def test_strategy_risk_manager_check_signal_confidence(self):
        """StrategyRiskManager 的置信度检查应正常"""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test.db")
            from core.risk.manager import StrategyRiskManager
            mgr = StrategyRiskManager(db_path=db_path)
            signals = [
                {'code': '600519', 'signal_type': 'BUY', 'confidence': 0.40},
                {'code': '000001', 'signal_type': 'BUY', 'confidence': 0.80},
            ]
            events = mgr.check_signal_confidence(signals, min_confidence=0.60)
            assert len(events) == 1  # 只有低置信度信号触发事件

    def test_strategy_risk_manager_log_and_query_trade(self):
        """StrategyRiskManager 的交易日志和查询应正常"""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test.db")
            from core.risk.manager import StrategyRiskManager
            mgr = StrategyRiskManager(db_path=db_path)
            log_id = mgr.log_trade(
                action='BUY', code='600519', name='贵州茅台',
                price=1800.0, shares=100, amount=180000.0,
                commission=36.0, balance_before=500000.0,
                balance_after=320000.0, strategy='trend',
            )
            assert log_id.startswith('TRD')
            stats = mgr.logger.get_trade_statistics()
            assert stats['total_trades'] == 1
            assert stats['buy_trades'] == 1


# ============================================================
# 5. 现有用户代码路径验证
# ============================================================

class TestExistingUserPaths:
    """验证现有代码的导入路径仍然可用"""

    def test_paper_trading_import_path(self):
        """paper_trading.py 使用的 from strategy_framework import RiskManager 应可用"""
        from strategy_framework import RiskManager
        mgr = RiskManager()
        assert hasattr(mgr, 'stop_loss_pct')  # 应该是 TradingRiskManager

    def test_health_check_import_path(self):
        """health_check.py 使用的 from core.risk import RiskManager 应可用"""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test.db")
            from core.risk import RiskManager
            mgr = RiskManager(db_path=db_path)
            assert hasattr(mgr, 'logger')  # 应该是 StrategyRiskManager

    def test_drawdown_test_import_path(self):
        """drawdown tests 使用的 from strategy_framework import RiskManager 应可用"""
        from strategy_framework import RiskManager
        mgr = RiskManager(stop_loss_pct=0.05, take_profit_pct=0.10)
        assert mgr.stop_loss_pct == 0.05

    def test_confidence_test_import_path(self):
        """test_confidence 使用的 from core.risk.manager import RiskManager 应可用"""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test.db")
            from core.risk.manager import RiskManager
            mgr = RiskManager(db_path=db_path)
            signals = [
                {'code': '600519', 'signal_type': 'BUY', 'confidence': 0.30},
            ]
            events = mgr.check_signal_confidence(signals)
            assert len(events) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
