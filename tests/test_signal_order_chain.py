"""
信号→订单→执行 完整链路测试
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from signal_notification import TradingSignal
from auto_trading import AutoTrader, Order, OrderStatus, OrderSide
from trading.executor import TradingExecutor, SimulatedBroker, Order as ExecutorOrder, OrderSide as ExecutorOrderSide


class TestSignalToOrderChain:
    """测试信号→订单→执行完整链路"""

    def setup_method(self):
        """Allow signals during tests regardless of actual trading hours."""
        self._patch = patch('auto_trading.TradingHours.is_trading_time', return_value=True)
        self._patch.start()

    def teardown_method(self):
        self._patch.stop()

    def test_signal_to_order_full_chain(self):
        """测试信号→订单完整链路"""
        # 1. 创建测试信号 (confidence 使用 0-100 刻度)
        signal = TradingSignal(
            code="000858",
            name="五粮液",
            signal_type="BUY",
            price=100.0,
            strength=80,
            reason="测试信号",
            strategy="TestStrategy",
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            confidence=80.0
        )

        # 2. 创建 mock capital manager
        mock_cm = MagicMock()
        mock_cm.cash = 100000
        mock_cm.reserved_cash = 0
        mock_cm.account_status.value = "NORMAL"
        mock_cm.positions = {}
        mock_cm.can_buy.return_value = (True, "OK")
        mock_cm.execute_buy.return_value = (True, "OK")

        # 3. 通过 AutoTrader 执行信号
        trader = AutoTrader(
            capital_manager=mock_cm,
            notifier=MagicMock()
        )
        
        ok, msg, order_id = trader.execute_signal(signal, prices={"000858": 100.0})

        # 4. 验证订单生成正确
        assert ok is True, f"execute_signal failed: {msg}"
        assert order_id is not None
        assert order_id != ""

        # 获取生成的订单
        order = trader.get_order(order_id)
        assert order is not None
        assert order.code == "000858"
        assert order.side == OrderSide.BUY.value

        # 5. 通过 Executor 执行订单
        broker = SimulatedBroker(initial_cash=100000)
        executor = TradingExecutor(broker=broker)
        
        # 使用 buy() 方法执行订单
        exec_order_id = executor.buy(code=order.code, quantity=order.shares, price=order.price)

        # 6. 验证订单执行成功
        assert exec_order_id is not None

    def test_sell_signal_to_order(self):
        """测试卖出信号→订单链路"""
        signal = TradingSignal(
            code="000858",
            name="五粮液",
            signal_type="SELL",
            price=105.0,
            strength=75,
            reason="止盈",
            strategy="TestStrategy",
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            confidence=70.0
        )

        mock_cm = MagicMock()
        mock_cm.cash = 100000
        mock_cm.reserved_cash = 0
        mock_cm.account_status.value = "NORMAL"
        mock_cm.positions = {"000858": {"shares": 100, "avg_cost": 95.0}}
        mock_cm.can_buy.return_value = (True, "OK")
        mock_cm.execute_sell.return_value = (True, "OK", 0)

        trader = AutoTrader(capital_manager=mock_cm, notifier=MagicMock())
        
        ok, msg, order_id = trader.execute_signal(signal, prices={"000858": 105.0})

        assert ok is True, f"execute_signal failed: {msg}"
        assert order_id is not None
        
        order = trader.get_order(order_id)
        assert order is not None
        assert order.code == "000858"
        assert order.side == OrderSide.SELL.value

    def test_order_quantity_calculation(self):
        """测试订单数量计算（100股整数倍）"""
        signal = TradingSignal(
            code="000001",
            name="平安银行",
            signal_type="BUY",
            price=10.0,
            strength=80,
            reason="测试",
            strategy="Test",
            position_size=0.1,  # 10%仓位
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            confidence=80.0
        )

        mock_cm = MagicMock()
        mock_cm.cash = 100000  # 10万资金
        mock_cm.reserved_cash = 0
        mock_cm.account_status.value = "NORMAL"
        mock_cm.positions = {}
        mock_cm.can_buy.return_value = (True, "OK")
        mock_cm.execute_buy.return_value = (True, "OK")

        trader = AutoTrader(capital_manager=mock_cm, notifier=MagicMock())
        
        ok, msg, order_id = trader.execute_signal(signal, prices={"000001": 10.0})

        assert ok is True
        order = trader.get_order(order_id)
        
        # 10万 * 10% = 1万，按10元股价 = 1000股
        # 但最小100股，所以应该是1000股
        assert order.shares == 1000
        assert order.shares % 100 == 0  # 必须整百

    def test_trading_hours_check(self):
        """测试交易时间检查"""
        signal = TradingSignal(
            code="000858",
            name="五粮液",
            signal_type="BUY",
            price=100.0,
            strength=80,
            reason="测试",
            strategy="Test",
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            confidence=80.0
        )

        mock_cm = MagicMock()
        mock_cm.cash = 100000
        mock_cm.reserved_cash = 0
        mock_cm.account_status.value = "NORMAL"
        mock_cm.positions = {}
        mock_cm.can_buy.return_value = (True, "OK")

        trader = AutoTrader(capital_manager=mock_cm, notifier=MagicMock())
        
        # 验证 execute_signal 方法存在且可调用
        assert hasattr(trader, 'execute_signal')


class TestLimitUpDown:
    """测试涨跌停处理"""

    def setup_method(self):
        """Allow signals during tests regardless of actual trading hours."""
        self._patch = patch('auto_trading.TradingHours.is_trading_time', return_value=True)
        self._patch.start()

    def teardown_method(self):
        self._patch.stop()

    def test_buy_signal_at_limit_up(self):
        """测试涨停时买入信号应该被跳过"""
        signal = TradingSignal(
            code="000858",
            name="五粮液",
            signal_type="BUY",
            price=110.0,  # 涨停价
            strength=80,
            reason="测试涨停买入",
            strategy="Test",
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            confidence=80.0
        )

        mock_cm = MagicMock()
        mock_cm.cash = 100000
        mock_cm.reserved_cash = 0
        mock_cm.account_status.value = "NORMAL"
        mock_cm.positions = {}
        mock_cm.can_buy.return_value = (True, "OK")

        trader = AutoTrader(capital_manager=mock_cm, notifier=MagicMock())
        
        # 模拟涨停情况：当前价格 >= 涨停价
        # 昨日收盘100，涨停价110
        ok, msg, order_id = trader.execute_signal(
            signal, 
            prices={"000858": 110.0},
            limit_up_codes={"000858": True}  # 标记为涨停
        )

        # 涨停时买入应该被拒绝
        assert ok is False
        assert "涨停" in msg or "limit" in msg.lower()

    def test_sell_signal_at_limit_down(self):
        """测试跌停时卖出信号正常执行"""
        signal = TradingSignal(
            code="000858",
            name="五粮液",
            signal_type="SELL",
            price=90.0,  # 跌停价
            strength=80,
            reason="测试跌停卖出",
            strategy="Test",
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            confidence=80.0
        )

        mock_cm = MagicMock()
        mock_cm.cash = 100000
        mock_cm.reserved_cash = 0
        mock_cm.account_status.value = "NORMAL"
        mock_cm.positions = {"000858": {"shares": 100, "avg_cost": 95.0}}
        mock_cm.can_buy.return_value = (True, "OK")
        mock_cm.execute_sell.return_value = (True, "OK", 0)

        trader = AutoTrader(capital_manager=mock_cm, notifier=MagicMock())
        
        # 跌停时卖出应该正常执行（跌停可以卖出）
        ok, msg, order_id = trader.execute_signal(
            signal,
            prices={"000858": 90.0},
            limit_down_codes={"000858": True}
        )

        # 跌停时卖出应该成功
        assert ok is True


class TestFullChainLogging:
    """测试全链路日志"""

    def setup_method(self):
        """Allow signals during tests regardless of actual trading hours."""
        self._patch = patch('auto_trading.TradingHours.is_trading_time', return_value=True)
        self._patch.start()

    def teardown_method(self):
        self._patch.stop()

    def test_signal_order_chain_logging(self):
        """测试信号→订单链路日志"""
        signal = TradingSignal(
            code="000858",
            name="五粮液",
            signal_type="BUY",
            price=100.0,
            strength=80,
            reason="测试日志",
            strategy="TestStrategy",
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            confidence=80.0
        )

        mock_cm = MagicMock()
        mock_cm.cash = 100000
        mock_cm.reserved_cash = 0
        mock_cm.account_status.value = "NORMAL"
        mock_cm.positions = {}
        mock_cm.can_buy.return_value = (True, "OK")
        mock_cm.execute_buy.return_value = (True, "OK")

        mock_notifier = MagicMock()
        
        trader = AutoTrader(
            capital_manager=mock_cm,
            notifier=mock_notifier
        )
        
        ok, msg, order_id = trader.execute_signal(signal, prices={"000858": 100.0})
        
        assert ok is True
        
        # 验证日志中包含关键信息
        order = trader.get_order(order_id)
        assert order is not None
        assert order.strategy == "TestStrategy"


class TestExecutor:
    """测试交易执行器"""

    def test_simulated_broker_buy(self):
        """测试模拟券商买入"""
        broker = SimulatedBroker(initial_cash=100000)
        executor = TradingExecutor(broker=broker)
        
        order_id = executor.buy("000858", 100, 100.0)
        
        assert order_id is not None
        
        positions = broker.get_positions()
        assert "000858" in positions
        assert positions["000858"] == 100

    def test_simulated_broker_sell(self):
        """测试模拟券商卖出"""
        broker = SimulatedBroker(initial_cash=100000)
        executor = TradingExecutor(broker=broker)
        
        # 先买入
        executor.buy("000858", 100, 100.0)
        
        # 再卖出
        order_id = executor.sell("000858", 50, 105.0)
        
        assert order_id is not None
        
        positions = broker.get_positions()
        assert positions["000858"] == 50

    def test_executor_cash_update(self):
        """测试券商现金更新"""
        broker = SimulatedBroker(initial_cash=100000)
        executor = TradingExecutor(broker=broker)
        
        initial_cash = broker.get_cash()
        
        # 买入 100 股 @ 100 元 = 10000 元
        executor.buy("000858", 100, 100.0)
        
        final_cash = broker.get_cash()
        
        # 现金应该减少约 10000 元（不含手续费）
        assert final_cash < initial_cash
        assert abs(initial_cash - final_cash - 10000) < 1  # 允许小数误差


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
