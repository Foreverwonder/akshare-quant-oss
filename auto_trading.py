"""
自动交易脚本 (Auto Trading Engine)
支持：
1. 策略信号自动执行
2. 订单管理（下单/撤单/改单）
3. 交易日志记录
4. 交易时间段控制
5. 交易信号过滤
6. 异常处理与恢复
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time
from enum import Enum
import json
import os
import threading
import time
import schedule
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

from signal_notification import SignalNotifier, TradingSignal, NotificationConfig, NotificationLevel


class OrderStatus(Enum):
    """订单状态"""
    PENDING = "pending"       # 待成交
    PARTIAL = "partial"      # 部分成交
    FILLED = "filled"        # 全部成交
    CANCELLED = "cancelled"  # 已撤销
    REJECTED = "rejected"    # 已拒绝
    ERROR = "error"          # 错误


class OrderSide(Enum):
    """订单方向"""
    BUY = "buy"
    SELL = "sell"


@dataclass
class Order:
    """订单"""
    order_id: str
    code: str
    name: str
    side: str
    price: float
    shares: int
    filled_shares: int = 0
    avg_fill_price: float = 0.0
    status: str = OrderStatus.PENDING.value
    create_time: str = None
    update_time: str = None
    cancel_time: str = None
    reject_reason: str = ""
    strategy: str = ""
    signal_id: str = ""

    def __post_init__(self):
        if self.create_time is None:
            self.create_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.update_time = self.create_time

    def to_dict(self) -> Dict:
        return {
            'order_id': self.order_id,
            'code': self.code,
            'name': self.name,
            'side': self.side,
            'price': self.price,
            'shares': self.shares,
            'filled_shares': self.filled_shares,
            'avg_fill_price': self.avg_fill_price,
            'status': self.status,
            'create_time': self.create_time,
            'update_time': self.update_time,
            'cancel_time': self.cancel_time,
            'reject_reason': self.reject_reason,
            'strategy': self.strategy,
            'signal_id': self.signal_id
        }


@dataclass
class Trade:
    """成交记录"""
    trade_id: str
    order_id: str
    code: str
    name: str
    side: str
    price: float
    shares: int
    amount: float
    commission: float
    timestamp: str

    def to_dict(self) -> Dict:
        return {
            'trade_id': self.trade_id,
            'order_id': self.order_id,
            'code': self.code,
            'name': self.name,
            'side': self.side,
            'price': self.price,
            'shares': self.shares,
            'amount': round(self.amount, 2),
            'commission': round(self.commission, 2),
            'timestamp': self.timestamp
        }


class TradingHours:
    """交易时间段"""

    def __init__(
        self,
        morning_start: str = "09:30",
        morning_end: str = "11:30",
        afternoon_start: str = "13:00",
        afternoon_end: str = "15:00"
    ):
        self.morning_start = dt_time.fromisoformat(morning_start)
        self.morning_end = dt_time.fromisoformat(morning_end)
        self.afternoon_start = dt_time.fromisoformat(afternoon_start)
        self.afternoon_end = dt_time.fromisoformat(afternoon_end)

    def is_trading_time(self, now: datetime = None) -> bool:
        """检查是否在交易时间内"""
        if now is None:
            now = datetime.now()

        current_time = now.time()

        morning = self.morning_start <= current_time <= self.morning_end
        afternoon = self.afternoon_start <= current_time <= self.afternoon_end

        return morning or afternoon

    def get_next_trading_time(self, now: datetime = None) -> datetime:
        """获取下一个交易时间"""
        if now is None:
            now = datetime.now()

        current_time = now.time()

        if current_time < self.morning_start:
            return now.replace(
                hour=self.morning_start.hour,
                minute=self.morning_start.minute,
                second=0
            )
        elif current_time < self.afternoon_start:
            return now.replace(
                hour=self.afternoon_start.hour,
                minute=self.afternoon_start.minute,
                second=0
            )
        else:
            # 明天早上
            from datetime import timedelta
            tomorrow = now + timedelta(days=1)
            return tomorrow.replace(
                hour=self.morning_start.hour,
                minute=self.morning_start.minute,
                second=0
            )


class AutoTrader:
    """
    自动交易引擎

    功能:
    - 自动执行策略信号
    - 订单管理
    - 交易时间控制
    - 持仓同步
    - 交易日志
    """

    def __init__(
        self,
        capital_manager,
        broker_interface=None,
        notifier: SignalNotifier = None,
        trading_hours: TradingHours = None,
        min_confidence_threshold: float = 0.5,
    ):
        self.capital_manager = capital_manager
        self.broker = broker_interface  # 券商接口（可选）
        self.notifier = notifier or SignalNotifier()
        self.trading_hours = trading_hours or TradingHours()
        self.min_confidence_threshold = min_confidence_threshold  # 信号最低置信度阈值 (0.0-1.0)

        # 订单和成交记录
        self.pending_orders: Dict[str, Order] = {}
        self.filled_orders: Dict[str, Order] = {}
        self.trades: List[Trade] = []
        self.order_counter = 0

        # 信号处理
        self.signal_queue: List[TradingSignal] = []
        self.processed_signals: set = set()  # 已处理的信号ID

        # 配置
        self.config = {
            'max_orders_per_day': 50,      # 每日最大下单数
            'max_order_value': 100000,     # 单笔最大下单金额
            'min_order_value': 1000,       # 单笔最小下单金额
            'cancel_on_close': True,       # 收盘前撤销未成交订单
            'cancel_minutes_before_close': 5,  # 收盘前几分钟撤销
            'retry_on_reject': True,      # 拒单后重试
            'max_retry': 3,               # 最大重试次数
            'price_deviation_limit': 0.02,  # 价格偏差限制 2%
            'enable_trading': False        # 是否启用实盘交易
        }

        # 状态
        self.running = False
        self.trading_date = datetime.now().strftime('%Y-%m-%d')
        self.orders_today = 0

        # 锁
        self._lock = threading.Lock()

        # 回调函数
        self.on_order_update: Callable = None
        self.on_trade: Callable = None

    def update_config(self, config: Dict):
        """更新配置"""
        self.config.update(config)

    def generate_order_id(self) -> str:
        """生成订单号"""
        self.order_counter += 1
        return f"A{self.trading_date.replace('-', '')}{self.order_counter:04d}"

    def check_order_rules(
        self,
        signal: TradingSignal,
        price: float,
        shares: int
    ) -> Tuple[bool, str]:
        """检查下单规则"""
        # 价格偏差检查
        if abs(price - signal.price) / signal.price > self.config['price_deviation_limit']:
            return False, f"价格偏差过大: 期望{signal.price}, 实际{price}"

        # 金额检查
        order_value = price * shares
        if order_value > self.config['max_order_value']:
            return False, f"订单金额超限: ¥{order_value:.2f} > ¥{self.config['max_order_value']:.2f}"

        if order_value < self.config['min_order_value']:
            return False, f"订单金额不足: ¥{order_value:.2f} < ¥{self.config['min_order_value']:.2f}"

        # 每日订单数检查
        if self.orders_today >= self.config['max_orders_per_day']:
            return False, f"今日下单数已达上限: {self.orders_today}"

        return True, "OK"

    def is_limit_up(self, code: str, current_price: float, limit_up_codes: Dict[str, bool] = None) -> bool:
        """检查股票是否涨停
        
        Args:
            code: 股票代码
            current_price: 当前价格
            limit_up_codes: 涨停股票字典 {code: True}
        
        Returns:
            bool: 是否涨停
        """
        if limit_up_codes and limit_up_codes.get(code):
            return True
        
        # 通过价格计算：如果价格涨幅接近10%，认为是涨停
        # 需要昨日收盘价，这里简化处理
        return False
    
    def is_limit_down(self, code: str, current_price: float, limit_down_codes: Dict[str, bool] = None) -> bool:
        """检查股票是否跌停
        
        Args:
            code: 股票代码
            current_price: 当前价格
            limit_down_codes: 跌停股票字典 {code: True}
        
        Returns:
            bool: 是否跌停
        """
        if limit_down_codes and limit_down_codes.get(code):
            return True
        return False

    def execute_signal(
        self,
        signal: TradingSignal,
        prices: Dict[str, float],
        position_prices: Dict[str, float] = None,
        limit_up_codes: Dict[str, bool] = None,
        limit_down_codes: Dict[str, bool] = None
    ) -> Tuple[bool, str, str]:
        """
        执行交易信号

        Args:
            signal: 交易信号
            prices: 当前价格字典 {code: price}
            position_prices: 持仓价格字典
            limit_up_codes: 涨停股票字典 {code: True}
            limit_down_codes: 跌停股票字典 {code: True}

        Returns:
            (成功标志, 消息, order_id)
        """
        logger.info(f"[SIGNAL→ORDER] signal={signal.code} {signal.signal_type} "
                    f"price={signal.price} confidence={signal.confidence} "
                    f"strategy={signal.strategy}")
        
        with self._lock:
            # 检查是否已处理
            signal_key = f"{signal.code}_{signal.signal_type}_{signal.timestamp}"
            if signal_key in self.processed_signals:
                logger.warning(f"[SIGNAL→ORDER] Signal already processed: {signal_key}")
                return False, "信号已处理", ""

            # 检查交易时间
            if not self.trading_hours.is_trading_time():
                logger.warning(f"[SIGNAL→ORDER] Non-trading hours, rejecting signal")
                return False, "非交易时间", ""

            # 检查账户状态
            if self.capital_manager.account_status.value == "LOCKED":
                logger.warning(f"[SIGNAL→ORDER] Account locked, rejecting signal")
                return False, "账户已锁定", ""

            # 获取当前价格
            current_price = prices.get(signal.code, signal.price)
            
            # 涨跌停检查
            if signal.signal_type == "BUY":
                if self.is_limit_up(signal.code, current_price, limit_up_codes):
                    logger.warning(f"[SIGNAL→ORDER] Stock {signal.code} limit up, skipping BUY")
                    return False, f"股票{signal.code}已涨停，买入跳过", ""
            
            if signal.signal_type == "SELL":
                if self.is_limit_down(signal.code, current_price, limit_down_codes):
                    logger.info(f"[SIGNAL→ORDER] Stock {signal.code} limit down, SELL allowed")

            # 信号置信度检查
            if signal.confidence is not None and signal.confidence < self.min_confidence_threshold:
                logger.warning(f"[SIGNAL→ORDER] Low confidence {signal.confidence} < {self.min_confidence_threshold}")
                return False, '信号置信度不足', ''

            # 计算股数（100股整数倍）
            available_cash = self.capital_manager.cash - self.capital_manager.reserved_cash

            if signal.signal_type == "BUY":
                # 买入
                if available_cash <= 0:
                    return False, "可用资金不足", ""

                # 按信号仓位计算
                target_value = available_cash * (signal.position_size or 0.1)
                shares = int(target_value / current_price / 100) * 100
                shares = max(100, shares)

                # 检查规则
                ok, msg = self.check_order_rules(signal, current_price, shares)
                if not ok:
                    return False, msg, ""

                # 检查资金
                ok, msg = self.capital_manager.can_buy(
                    signal.code, current_price, shares, prices
                )
                if not ok:
                    return False, msg, ""

                # 创建订单
                order = Order(
                    order_id=self.generate_order_id(),
                    code=signal.code,
                    name=signal.name,
                    side=OrderSide.BUY.value,
                    price=current_price,
                    shares=shares,
                    strategy=signal.strategy,
                    signal_id=signal_key
                )

            elif signal.signal_type == "SELL":
                # 卖出
                if signal.code not in self.capital_manager.positions:
                    return False, "无持仓", ""

                pos = self.capital_manager.positions[signal.code]
                shares = pos['shares']

                # 检查规则
                ok, msg = self.check_order_rules(signal, current_price, shares)
                if not ok:
                    return False, msg, ""

                # 创建订单
                order = Order(
                    order_id=self.generate_order_id(),
                    code=signal.code,
                    name=signal.name,
                    side=OrderSide.SELL.value,
                    price=current_price,
                    shares=shares,
                    strategy=signal.strategy,
                    signal_id=signal_key
                )
            else:
                return False, f"未知信号类型: {signal.signal_type}", ""

            # 添加到待处理订单
            self.pending_orders[order.order_id] = order
            self.orders_today += 1
            self.processed_signals.add(signal_key)

            # 模拟成交（实盘模式下由broker处理）
            if not self.config['enable_trading'] or self.broker is None:
                self._simulate_fill(order)

            return True, f"订单已创建: {order.order_id}", order.order_id

    def _simulate_fill(self, order: Order):
        """模拟成交（回测模式）"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        order.status = OrderStatus.FILLED.value
        order.filled_shares = order.shares
        order.avg_fill_price = order.price
        order.update_time = timestamp

        # 执行交易
        if order.side == OrderSide.BUY.value:
            ok, msg = self.capital_manager.execute_buy(
                order.code, order.name, order.price, order.shares, timestamp
            )
        else:
            ok, msg, pnl = self.capital_manager.execute_sell(
                order.code, order.price, order.shares, timestamp
            )

        # 记录成交
        trade = Trade(
            trade_id=f"T{order.order_id}",
            order_id=order.order_id,
            code=order.code,
            name=order.name,
            side=order.side,
            price=order.price,
            shares=order.shares,
            amount=order.price * order.shares,
            commission=order.price * order.shares * 0.0003,
            timestamp=timestamp
        )
        self.trades.append(trade)

        # 移动到已成交
        self.filled_orders[order.order_id] = order
        del self.pending_orders[order.order_id]

        # 回调
        if self.on_trade:
            self.on_trade(trade)

    def cancel_order(self, order_id: str) -> Tuple[bool, str]:
        """撤销订单"""
        with self._lock:
            if order_id not in self.pending_orders:
                return False, "订单不存在或已成交"

            order = self.pending_orders[order_id]
            order.status = OrderStatus.CANCELLED.value
            order.cancel_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            order.update_time = order.cancel_time

            # 移动到已成交（保留记录）
            self.filled_orders[order_id] = order
            del self.pending_orders[order_id]

            # 回调
            if self.on_order_update:
                self.on_order_update(order)

            return True, f"订单已撤销: {order_id}"

    def cancel_all_pending(self) -> int:
        """撤销所有待成交订单"""
        count = len(self.pending_orders)
        for order_id in list(self.pending_orders.keys()):
            self.cancel_order(order_id)
        return count

    def get_order(self, order_id: str) -> Optional[Order]:
        """获取订单"""
        if order_id in self.pending_orders:
            return self.pending_orders[order_id]
        if order_id in self.filled_orders:
            return self.filled_orders[order_id]
        return None

    def get_orders_today(self, status: str = None) -> List[Order]:
        """获取今日订单"""
        today = datetime.now().strftime('%Y-%m-%d')

        all_orders = list(self.pending_orders.values()) + list(self.filled_orders.values())
        orders = [o for o in all_orders if o.create_time.startswith(today)]

        if status:
            orders = [o for o in orders if o.status == status]

        return orders

    def get_trades_today(self) -> List[Trade]:
        """获取今日成交"""
        today = datetime.now().strftime('%Y-%m-%d')
        return [t for t in self.trades if t.timestamp.startswith(today)]

    def process_signals(
        self,
        signals: List[TradingSignal],
        prices: Dict[str, float]
    ) -> Dict[str, str]:
        """
        批量处理信号

        Returns:
            {signal_key: result_message}
        """
        results = {}

        for signal in signals:
            ok, msg, order_id = self.execute_signal(signal, prices)
            results[f"{signal.code}_{signal.signal_type}"] = msg

            # 发送通知
            if ok:
                level = NotificationLevel.INFO
            elif "已处理" in msg or "已存在" in msg:
                level = NotificationLevel.WARNING
            else:
                level = NotificationLevel.ERROR

            signal_for_notify = TradingSignal(
                code=signal.code,
                name=signal.name,
                signal_type=signal.signal_type,
                price=signal.price,
                strength=signal.strength,
                reason=msg,
                strategy=signal.strategy
            )
            self.notifier.notify(signal_for_notify, level)

        return results

    def run_once(self, signals: List[TradingSignal], prices: Dict[str, float]):
        """执行一次交易循环"""
        # 检查是否在交易时间
        if not self.trading_hours.is_trading_time():
            return

        # 处理信号
        self.process_signals(signals, prices)

        # 更新订单状态（实盘模式）
        if self.broker and self.config['enable_trading']:
            self._update_order_status()

    def _update_order_status(self):
        """更新订单状态（实盘模式）"""
        for order_id in list(self.pending_orders.keys()):
            # 调用broker接口查询订单状态
            # broker.get_order_status(order_id)
            pass

    def start_auto_trading(
        self,
        signal_provider: Callable,
        interval: int = 60
    ):
        """
        启动自动交易

        Args:
            signal_provider: 信号提供者函数，返回 (signals, prices)
            interval: 检查间隔（秒）
        """
        self.running = True

        def trading_loop():
            while self.running:
                try:
                    # 获取信号和价格
                    signals, prices = signal_provider()

                    # 处理
                    self.run_once(signals, prices)

                except Exception as e:
                    print(f"[ERROR] Trading loop error: {e}")

                time.sleep(interval)

        thread = threading.Thread(target=trading_loop, daemon=True)
        thread.start()

    def stop_auto_trading(self):
        """停止自动交易"""
        self.running = False
        # 撤销所有待成交订单
        self.cancel_all_pending()

    def get_daily_report(self) -> Dict:
        """获取日报"""
        today_trades = self.get_trades_today()
        today_orders = self.get_orders_today()

        buy_value = sum(t.amount for t in today_trades if t.side == OrderSide.BUY.value)
        sell_value = sum(t.amount for t in today_trades if t.side == OrderSide.SELL.value)
        commission = sum(t.commission for t in today_trades)

        return {
            'date': datetime.now().strftime('%Y-%m-%d'),
            'orders_total': len(today_orders),
            'orders_pending': len([o for o in today_orders if o.status == OrderStatus.PENDING.value]),
            'orders_filled': len([o for o in today_orders if o.status == OrderStatus.FILLED.value]),
            'orders_cancelled': len([o for o in today_orders if o.status == OrderStatus.CANCELLED.value]),
            'trades_count': len(today_trades),
            'buy_value': round(buy_value, 2),
            'sell_value': round(sell_value, 2),
            'net_value': round(sell_value - buy_value, 2),
            'commission': round(commission, 2),
            'positions': len(self.capital_manager.positions)
        }

    def save_log(self, path: str):
        """保存交易日志"""
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)

            data = {
                'timestamp': datetime.now().isoformat(),
                'daily_report': self.get_daily_report(),
                'orders': [o.to_dict() for o in self.filled_orders.values()],
                'trades': [t.to_dict() for t in self.trades]
            }

            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[ERROR] Failed to save log: {e}")

    def new_day_reset(self):
        """新交易日重置"""
        self.trading_date = datetime.now().strftime('%Y-%m-%d')
        self.orders_today = 0
        self.pending_orders.clear()
        self.processed_signals.clear()
        self.capital_manager.end_of_day_reset()


class TradingScheduler:
    """
    交易调度器

    定时执行任务：
    - 开盘前准备
    - 盘中监控
    - 收盘后处理
    """

    def __init__(self, auto_trader: AutoTrader = None):
        self.auto_trader = auto_trader
        self.tasks: Dict[str, Callable] = {}

    def schedule_morning_check(self, func: Callable, time_str: str = "09:15"):
        """安排开盘前检查"""
        self.tasks[f"morning_{time_str}"] = (func, time_str)

    def schedule_closing_check(self, func: Callable, time_str: str = "14:55"):
        """安排收盘前检查"""
        self.tasks[f"closing_{time_str}"] = (func, time_str)

    def schedule_end_of_day(self, func: Callable, time_str: str = "15:10"):
        """安排日终处理"""
        self.tasks[f"eod_{time_str}"] = (func, time_str)

    def run_scheduled_tasks(self):
        """运行定时任务"""
        now = datetime.now()
        current_time = now.strftime('%H:%M')

        for task_name, (func, time_str) in self.tasks.items():
            if current_time == time_str:
                try:
                    func(self.auto_trader)
                    print(f"[SCHEDULER] Executed: {task_name}")
                except Exception as e:
                    print(f"[ERROR] Task {task_name} failed: {e}")


def demo():
    """演示函数"""
    print("=" * 60)
    print("Auto Trading Demo")
    print("=" * 60)

    # 导入资金管理
    from live_trading import LiveCapitalManager

    # 创建资金管理器
    cm = LiveCapitalManager(initial_cash=100000)

    # 买入一些持仓
    cm.execute_buy('600519', '贵州茅台', 1800, 100)

    # 创建自动交易器
    trader = AutoTrader(
        capital_manager=cm,
        notifier=SignalNotifier(NotificationConfig(enable_desktop=False))
    )

    print(f"\n[Capital] Initial: ¥{cm.initial_cash:,.2f}")
    print(f"[Capital] Current: ¥{cm.cash:,.2f}")
    print(f"[Positions] {list(cm.positions.keys())}")

    # 创建测试信号
    signal = TradingSignal(
        code='600036',
        name='招商银行',
        signal_type='BUY',
        price=35.0,
        strength=80,
        reason='技术指标金叉',
        strategy='MA_Cross',
        position_size=0.2
    )

    # 执行信号
    print(f"\n[Execute Signal]")
    ok, msg, order_id = trader.execute_signal(signal, {'600036': 35.0})
    print(f"  Result: {ok}, {msg}, Order: {order_id}")

    # 卖出信号
    sell_signal = TradingSignal(
        code='600519',
        name='贵州茅台',
        signal_type='SELL',
        price=1850.0,
        strength=75,
        reason='止盈信号',
        strategy='TakeProfit'
    )

    print(f"\n[Execute Sell Signal]")
    ok, msg, order_id = trader.execute_signal(sell_signal, {'600519': 1850.0})
    print(f"  Result: {ok}, {msg}, Order: {order_id}")

    # 交易时间检查
    print(f"\n[Trading Hours]")
    hours = TradingHours()
    print(f"  Is trading time: {hours.is_trading_time()}")

    # 日报
    print(f"\n[Daily Report]")
    report = trader.get_daily_report()
    for k, v in report.items():
        print(f"  {k}: {v}")


if __name__ == '__main__':
    demo()