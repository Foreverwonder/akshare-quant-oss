"""
Phase 6 增强模块 - 实时交易与自动化
功能：
1. 实时数据订阅与行情监控
2. 自动化交易执行引擎
3. Phase 5 风控实时集成
4. 交易日志与绩效追踪
5. 通知系统集成
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, time
from enum import Enum
import json
import threading
import time as time_module
import pandas as pd
import numpy as np

# 尝试导入可选依赖
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


# ============================================================
# 第一部分：交易时段与市场状态
# ============================================================

class MarketStatus(Enum):
    """市场状态"""
    CLOSED = "closed"
    PRE_OPEN = "pre_open"      # 盘前
    OPEN = "open"              # 交易中
    LUNCH = "lunch"            # 午间休市
    POST_CLOSE = "post_close"  # 盘后
    REST = "rest"              # 非交易日


@dataclass
class TradingPeriod:
    """交易时段"""
    name: str
    start_time: time
    end_time: time
    allow_trading: bool = True


class MarketSession:
    """
    A股交易时段管理
    """
    # A股交易时间
    PERIODS = [
        TradingPeriod("盘前集合竞价", time(9, 15), time(9, 25), True),
        TradingPeriod("早盘交易", time(9, 30), time(11, 30), True),
        TradingPeriod("午间休市", time(11, 30), time(13, 0), False),
        TradingPeriod("下午交易", time(13, 0), time(15, 0), True),
        TradingPeriod("盘后定价", time(15, 0), time(15, 5), False),
    ]

    # 指数计算时间
    INDEX_CALC_TIME = time(15, 0)

    @classmethod
    def get_market_status(cls, dt: datetime = None) -> MarketStatus:
        """获取当前市场状态"""
        if dt is None:
            dt = datetime.now()

        # 检查是否交易日 (简单检查：工作日)
        if dt.weekday() >= 5:  # 周六周日
            return MarketStatus.REST

        current_time = dt.time()

        # 盘前 (9:15-9:25)
        if time(9, 15) <= current_time < time(9, 25):
            return MarketStatus.PRE_OPEN

        # 早盘 (9:30-11:30)
        if time(9, 30) <= current_time < time(11, 30):
            return MarketStatus.OPEN

        # 午间 (11:30-13:00)
        if time(11, 30) <= current_time < time(13, 0):
            return MarketStatus.LUNCH

        # 下午 (13:00-15:00)
        if time(13, 0) <= current_time < time(15, 0):
            return MarketStatus.OPEN

        # 盘后 (15:00后)
        if current_time >= time(15, 0):
            return MarketStatus.POST_CLOSE

        return MarketStatus.CLOSED

    @classmethod
    def is_trading_time(cls, dt: datetime = None) -> bool:
        """检查是否在交易时间内"""
        status = cls.get_market_status(dt)
        return status == MarketStatus.OPEN

    @classmethod
    def get_time_to_next_session(cls, dt: datetime = None) -> Tuple[str, int]:
        """获取距离下一交易时段的距离"""
        if dt is None:
            dt = datetime.now()

        current_time = dt.time()

        if cls.is_trading_time(dt):
            return ("交易中", 0)

        # 检查各时段
        for period in cls.PERIODS:
            if current_time < period.start_time:
                next_start = datetime.combine(dt.date(), period.start_time)
                seconds = int((next_start - dt).total_seconds())
                if seconds > 0:
                    return (period.name, seconds)

        # 下一个交易日
        return ("下一交易日", 0)


# ============================================================
# 第二部分：实时行情监控
# ============================================================

@dataclass
class Quote:
    """实时行情"""
    code: str
    name: str
    current: float
    open: float
    high: float
    low: float
    volume: float
    amount: float
    timestamp: str
    change_pct: float = 0.0
    bid1: float = 0.0
    ask1: float = 0.0


class RealTimeQuoteMonitor:
    """
    实时行情监控

    支持:
    - 多票实时行情
    - 涨跌幅监控
    - 成交量异常监控
    - 价格异动监控
    """

    def __init__(self, update_interval: float = 3.0):
        self.update_interval = update_interval
        self._quotes: Dict[str, Quote] = {}
        self._price_history: Dict[str, List[float]] = {}
        self._callbacks: List[Callable] = []
        self._running = False
        self._lock = threading.Lock()

    def add_callback(self, callback: Callable[[str, Quote], None]):
        """添加行情回调"""
        self._callbacks.append(callback)

    def update_quote(self, code: str, quote_data: Dict):
        """更新行情"""
        quote = Quote(
            code=code,
            name=quote_data.get('name', code),
            current=float(quote_data.get('current', 0)),
            open=float(quote_data.get('open', 0)),
            high=float(quote_data.get('high', 0)),
            low=float(quote_data.get('low', 0)),
            volume=float(quote_data.get('volume', 0)),
            amount=float(quote_data.get('amount', 0)),
            timestamp=quote_data.get('timestamp', datetime.now().strftime('%H:%M:%S')),
            change_pct=float(quote_data.get('change_pct', 0)),
            bid1=float(quote_data.get('bid1', 0)),
            ask1=float(quote_data.get('ask1', 0))
        )

        with self._lock:
            self._quotes[code] = quote

            # 更新历史
            if code not in self._price_history:
                self._price_history[code] = []
            self._price_history[code].append(quote.current)

            # 保持100个历史价格
            if len(self._price_history[code]) > 100:
                self._price_history[code] = self._price_history[code][-100:]

        # 触发回调
        for callback in self._callbacks:
            try:
                callback(code, quote)
            except Exception:
                pass

    def get_quote(self, code: str) -> Optional[Quote]:
        """获取行情"""
        with self._lock:
            return self._quotes.get(code)

    def get_price_history(self, code: str) -> List[float]:
        """获取价格历史"""
        with self._lock:
            return self._price_history.get(code, []).copy()

    def get_all_quotes(self) -> Dict[str, Quote]:
        """获取所有行情"""
        with self._lock:
            return self._quotes.copy()

    def calculate_volatility(self, code: str, window: int = 20) -> float:
        """计算历史波动率"""
        with self._lock:
            history = self._price_history.get(code, [])

        if len(history) < window:
            return 0.0

        prices = history[-window:]
        if len(prices) < 2:
            return 0.0

        returns = np.diff(prices) / np.array(prices[:-1])
        if len(returns) == 0:
            return 0.0
        return float(np.std(returns))

    def calculate_atr(self, code: str, period: int = 14) -> float:
        """计算ATR (简化版)"""
        quote = self.get_quote(code)
        if not quote or quote.high == 0 or quote.low == 0:
            return 0.0

        # 简化ATR: (High - Low) / Current * 100
        atr = (quote.high - quote.low) / quote.current * 100
        return atr


# ============================================================
# 第三部分：自动化交易执行引擎
# ============================================================

@dataclass
class Order:
    """订单"""
    order_id: str
    code: str
    name: str
    action: str  # BUY / SELL
    price: float
    shares: int
    status: str  # pending / submitted / filled / cancelled / rejected
    submitted_time: str = ""
    filled_time: str = ""
    filled_price: float = 0.0
    commission: float = 0.0


@dataclass
class TradeSignal:
    """交易信号"""
    code: str
    name: str
    action: str  # BUY / SELL
    reason: str
    price: float
    shares: int
    urgency: str  # LOW / NORMAL / HIGH
    stop_loss: float = 0.0
    take_profit: float = 0.0
    timestamp: str = ""


class AutomatedTradingEngine:
    """
    自动化交易执行引擎

    功能:
    - 信号接收与验证
    - 订单执行管理
    - Phase 5 风控集成
    - 成交回报处理
    - 交易记录
    """

    def __init__(
        self,
        phase5_manager=None,
        initial_cash: float = 100000,
        max_positions: int = 10,
        bypass_time_check: bool = False  # 跳过时间检查用于测试
    ):
        self.phase5 = phase5_manager
        self.initial_cash = initial_cash
        self.max_positions = max_positions
        self.bypass_time_check = bypass_time_check

        # 持仓
        self.positions: Dict[str, Dict] = {}

        # 现金
        self.cash = initial_cash

        # 订单记录
        self.orders: List[Order] = []
        self._order_counter = 0

        # 信号处理
        self.pending_signals: List[TradeSignal] = []
        self.executed_signals: List[TradeSignal] = []

        # 回调
        self._trade_callbacks: List[Callable] = []

        # 锁
        self._lock = threading.Lock()

        # 手续费率
        self.commission_rate = 0.0003
        self.stamp_tax = 0.001

    def add_trade_callback(self, callback: Callable[[Order], None]):
        """添加交易回调"""
        self._trade_callbacks.append(callback)

    def receive_signal(self, signal: TradeSignal) -> Tuple[bool, str]:
        """
        接收交易信号

        Returns: (accepted, reason)
        """
        if not self.bypass_time_check and not MarketSession.is_trading_time():
            return False, "不在交易时间内"

        # 风控检查
        if self.phase5:
            # 检查动态止损
            if signal.action == "SELL":
                entry = self.positions.get(signal.code, {}).get('entry_price', 0)
                if entry > 0:
                    should_stop, reason, _ = self.phase5.check_dynamic_stop_loss(
                        signal.code, entry, signal.price
                    )
                    if should_stop:
                        return False, f"风控否决: {reason}"

            # 检查杠杆
            if signal.action == "BUY":
                vol = self.phase5.stop_loss._volatility_cache.get(signal.code, 0.02)
                leverage_info = self.phase5.get_leverage_recommendation(
                    vol, self._get_total_assets(), signal.price
                )
                if leverage_info['recommended_shares'] == 0:
                    return False, "杠杆建议0仓位"

        # 检查持仓限制
        if signal.action == "BUY":
            if len(self.positions) >= self.max_positions:
                return False, f"已达最大持仓数({self.max_positions})"

        # 检查现金
        if signal.action == "BUY":
            cost = signal.shares * signal.price * (1 + self.commission_rate + self.stamp_tax)
            if cost > self.cash:
                return False, f"现金不足: 需要{cost:,.0f}, 可用{self.cash:,.0f}"

        # 接受信号
        with self._lock:
            signal.timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            self.pending_signals.append(signal)

        return True, "信号已接收"

    def execute_pending_signals(self) -> List[Order]:
        """执行待处理信号"""
        executed = []

        with self._lock:
            signals = self.pending_signals.copy()
            self.pending_signals.clear()

        for signal in signals:
            order = self._execute_signal(signal)
            if order:
                executed.append(order)
                self.executed_signals.append(signal)

        return executed

    def _execute_signal(self, signal: TradeSignal) -> Optional[Order]:
        """执行单个信号"""
        self._order_counter += 1
        order_id = f"ORD{datetime.now().strftime('%Y%m%d%H%M%S')}{self._order_counter:03d}"

        order = Order(
            order_id=order_id,
            code=signal.code,
            name=signal.name,
            action=signal.action,
            price=signal.price,
            shares=signal.shares,
            status="submitted",
            submitted_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )

        # 模拟成交 (实际对接券商API)
        success = self._simulate_fill(order)

        if success:
            self.orders.append(order)
            self._update_positions(order)
            self._update_cash(order)

            # 触发回调
            for callback in self._trade_callbacks:
                try:
                    callback(order)
                except Exception:
                    pass

        return order if success else None

    def _simulate_fill(self, order: Order) -> bool:
        """模拟成交 (实际应调用券商API)"""
        # 简化模拟：95%概率成交
        import random
        if random.random() < 0.95:
            order.status = "filled"
            order.filled_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            order.filled_price = order.price
            order.commission = order.price * order.shares * self.commission_rate
            return True
        else:
            order.status = "rejected"
            return False

    def _update_positions(self, order: Order):
        """更新持仓"""
        if order.action == "BUY":
            if order.code in self.positions:
                pos = self.positions[order.code]
                total_shares = pos['shares'] + order.shares
                total_cost = pos['shares'] * pos['entry_price'] + order.shares * order.filled_price
                pos['shares'] = total_shares
                pos['entry_price'] = total_cost / total_shares
            else:
                self.positions[order.code] = {
                    'shares': order.shares,
                    'entry_price': order.filled_price,
                    'name': order.name
                }
        elif order.action == "SELL":
            if order.code in self.positions:
                pos = self.positions[order.code]
                pos['shares'] -= order.shares
                if pos['shares'] <= 0:
                    del self.positions[order.code]

    def _update_cash(self, order: Order):
        """更新现金"""
        if order.action == "BUY":
            cost = order.shares * order.filled_price
            cost += order.commission
            cost += order.shares * order.filled_price * self.stamp_tax
            self.cash -= cost
        elif order.action == "SELL":
            revenue = order.shares * order.filled_price
            revenue -= order.commission
            revenue -= order.shares * order.filled_price * self.stamp_tax
            self.cash += revenue

    def _get_total_assets(self) -> float:
        """计算总资产"""
        return self.cash + sum(
            pos['shares'] * pos['entry_price']
            for pos in self.positions.values()
        )

    def get_order_history(
        self,
        code: str = None,
        status: str = None,
        limit: int = 100
    ) -> List[Dict]:
        """获取订单历史"""
        orders = self.orders

        if code:
            orders = [o for o in orders if o.code == code]
        if status:
            orders = [o for o in orders if o.status == status]

        return [
            {
                'order_id': o.order_id,
                'code': o.code,
                'name': o.name,
                'action': o.action,
                'price': o.price,
                'shares': o.shares,
                'status': o.status,
                'filled_price': o.filled_price,
                'submitted_time': o.submitted_time,
                'filled_time': o.filled_time
            }
            for o in orders[-limit:]
        ]

    def get_positions(self) -> Dict[str, Dict]:
        """获取当前持仓"""
        return self.positions.copy()

    def get_account_summary(self) -> Dict:
        """获取账户摘要"""
        total_assets = self._get_total_assets()

        return {
            'cash': round(self.cash, 2),
            'position_value': round(total_assets - self.cash, 2),
            'total_assets': round(total_assets, 2),
            'position_count': len(self.positions),
            'order_count': len(self.orders),
            'signal_count': len(self.executed_signals)
        }


# ============================================================
# 第四部分：交易日志与绩效追踪
# ============================================================

class TradingJournal:
    """
    交易日志与绩效追踪

    功能:
    - 交易记录详细存储
    - 持仓成本跟踪
    - 盈亏分析
    - 胜率统计
    - 交易模式识别
    """

    def __init__(self, db_path: str = None):
        self.db_path = db_path or "trading_journal.json"
        self._trades: List[Dict] = []
        self._positions_snapshot: List[Dict] = []

        # 加载历史
        self._load()

    def _load(self):
        """加载历史数据"""
        if Path(self.db_path).exists():
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self._trades = data.get('trades', [])
                    self._positions_snapshot = data.get('snapshots', [])
            except Exception:
                pass

    def _save(self):
        """保存数据"""
        try:
            with open(self.db_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'trades': self._trades,
                    'snapshots': self._positions_snapshot
                }, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def log_trade(
        self,
        order: Order,
        strategy: str = "",
        signal_reason: str = ""
    ):
        """记录交易"""
        trade = {
            'trade_id': f"T{len(self._trades) + 1:06d}",
            'order_id': order.order_id,
            'timestamp': order.filled_time or datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'code': order.code,
            'name': order.name,
            'action': order.action,
            'price': order.filled_price,
            'shares': order.shares,
            'amount': order.filled_price * order.shares,
            'commission': order.commission,
            'strategy': strategy,
            'signal_reason': signal_reason
        }

        self._trades.append(trade)
        self._save()

    def snapshot_positions(self, positions: Dict[str, Dict], prices: Dict[str, float]):
        """快照当前持仓"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        snapshot = {
            'timestamp': timestamp,
            'positions': []
        }

        for code, pos in positions.items():
            current_price = prices.get(code, pos['entry_price'])
            pnl = (current_price - pos['entry_price']) * pos['shares']
            pnl_pct = (current_price / pos['entry_price'] - 1) * 100 if pos['entry_price'] > 0 else 0

            snapshot['positions'].append({
                'code': code,
                'name': pos['name'],
                'shares': pos['shares'],
                'entry_price': pos['entry_price'],
                'current_price': current_price,
                'market_value': current_price * pos['shares'],
                'pnl': pnl,
                'pnl_pct': pnl_pct
            })

        self._positions_snapshot.append(snapshot)
        self._save()

    def get_trade_statistics(
        self,
        start_date: str = None,
        end_date: str = None,
        code: str = None
    ) -> Dict:
        """获取交易统计"""
        trades = self._trades

        if start_date:
            trades = [t for t in trades if t['timestamp'] >= start_date]
        if end_date:
            trades = [t for t in trades if t['timestamp'] <= end_date]
        if code:
            trades = [t for t in trades if t['code'] == code]

        if not trades:
            return {}

        # 计算统计
        buy_trades = [t for t in trades if t['action'] == 'BUY']
        sell_trades = [t for t in trades if t['action'] == 'SELL']

        total_buy_amount = sum(t['amount'] for t in buy_trades)
        total_sell_amount = sum(t['amount'] for t in sell_trades)
        total_commission = sum(t['commission'] for t in trades)

        # 胜率计算 (盈利交易数 / 总交易数)
        # 需要关联买卖
        winning_trades = 0
        losing_trades = 0

        return {
            'total_trades': len(trades),
            'buy_trades': len(buy_trades),
            'sell_trades': len(sell_trades),
            'total_buy_amount': round(total_buy_amount, 2),
            'total_sell_amount': round(total_sell_amount, 2),
            'total_commission': round(total_commission, 2),
            'net_flow': round(total_sell_amount - total_buy_amount, 2)
        }

    def get_position_summary(self) -> Dict:
        """获取持仓汇总"""
        if not self._positions_snapshot:
            return {}

        latest = self._positions_snapshot[-1]
        total_value = sum(p['market_value'] for p in latest['positions'])
        total_pnl = sum(p['pnl'] for p in latest['positions'])

        winning = len([p for p in latest['positions'] if p['pnl'] > 0])
        losing = len([p for p in latest['positions'] if p['pnl'] < 0])

        return {
            'timestamp': latest['timestamp'],
            'position_count': len(latest['positions']),
            'total_market_value': round(total_value, 2),
            'total_pnl': round(total_pnl, 2),
            'winning_positions': winning,
            'losing_positions': losing,
            'win_rate': round(winning / (winning + losing) * 100, 1) if (winning + losing) > 0 else 0
        }

    def get_recent_trades(self, limit: int = 20) -> List[Dict]:
        """获取最近交易"""
        return self._trades[-limit:]


# ============================================================
# 第五部分：通知系统
# ============================================================

class NotificationManager:
    """
    通知管理器

    支持:
    - 交易执行通知
    - 风控预警通知
    - 绩效报告通知
    - 自定义通知
    """

    def __init__(self, feishu_webhook: str = None):
        self.feishu_webhook = feishu_webhook

    def send_trade_notification(self, order: Order):
        """发送交易通知"""
        action_zh = "BUY" if order.action == "BUY" else "SELL"
        msg = f"[TRADE] {action_zh}: {order.name}({order.code})\nPrice: {order.filled_price:.2f}\nShares: {order.shares}\nAmount: {order.filled_price * order.shares:,.2f}\nStatus: {order.status}"

        self._send(msg)

    def send_risk_alert(
        self,
        alert_type: str,
        message: str,
        details: Dict = None
    ):
        """发送风控预警"""
        emoji_map = {
            'drawdown': '[RED ALERT]',
            'leverage': '[ORANGE ALERT]',
            'position': '[YELLOW ALERT]',
            'stop_loss': '[STOP LOSS]'
        }

        emoji = emoji_map.get(alert_type, '[WARNING]')
        msg = f"{emoji} Risk Alert [{alert_type.upper()}]\n\n{message}"

        if details:
            msg += "\n\nDetails:\n"
            for k, v in details.items():
                msg += f"- {k}: {v}\n"

        self._send(msg)

    def send_performance_report(self, summary: Dict):
        """发送绩效报告"""
        msg = "[PERFORMANCE] Daily Report\n\n"
        msg += f"Total Assets: {summary.get('total_assets', 0):,.2f}\n"
        msg += f"Position Value: {summary.get('position_value', 0):,.2f}\n"
        msg += f"Positions: {summary.get('position_count', 0)}\n"
        msg += f"Today's Trades: {summary.get('today_trades', 0)}\n"

        self._send(msg)

    def send_custom(self, message: str):
        """发送自定义消息"""
        self._send(message)

    def _send(self, message: str):
        """发送消息 (飞书)"""
        if not self.feishu_webhook:
            print(f"[NOTICE] {message}")
            return

        if not HAS_REQUESTS:
            print(f"[通知] {message}")
            return

        try:
            payload = {
                "msg_type": "text",
                "content": {"text": message}
            }
            requests.post(
                self.feishu_webhook,
                json=payload,
                timeout=5
            )
        except Exception as e:
            print(f"[通知发送失败] {e}")


# ============================================================
# 第六部分：交易策略执行器
# ============================================================

class StrategyExecutor:
    """
    策略执行器

    整合所有组件:
    - 实时行情监控
    - 信号生成与执行
    - 风控检查
    - 通知推送
    - 日志记录
    """

    def __init__(
        self,
        phase5_manager=None,
        initial_cash: float = 100000,
        feishu_webhook: str = None
    ):
        self.phase5 = phase5_manager
        self.engine = AutomatedTradingEngine(
            phase5_manager, initial_cash, bypass_time_check=True
        )
        self.journal = TradingJournal()
        self.notifier = NotificationManager(feishu_webhook)
        self.quote_monitor = RealTimeQuoteMonitor()

        # 策略信号回调
        self._signal_generators: List[Callable] = []

        # 运行状态
        self._running = False
        self._thread = None

    def add_signal_generator(self, generator: Callable[[Dict], List[TradeSignal]]):
        """添加信号生成器"""
        self._signal_generators.append(generator)

    def start(self):
        """启动执行器"""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """停止执行器"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    def _run_loop(self):
        """主循环"""
        while self._running:
            try:
                # 1. 处理信号生成器
                for generator in self._signal_generators:
                    try:
                        signals = generator(self.quote_monitor.get_all_quotes())
                        for signal in signals:
                            self._process_signal(signal)
                    except Exception:
                        pass

                # 2. 执行待处理信号
                orders = self.engine.execute_pending_signals()

                # 3. 记录交易
                for order in orders:
                    self.journal.log_trade(order)
                    self.notifier.send_trade_notification(order)

                # 4. 快照持仓
                if len(self.journal._positions_snapshot) == 0 or \
                   datetime.now().hour == 15 and datetime.now().minute == 0:
                    prices = {code: q.current for code, q in self.quote_monitor.get_all_quotes().items()}
                    self.journal.snapshot_positions(
                        self.engine.get_positions(),
                        prices
                    )

                # 5. 风控检查
                if self.phase5:
                    warning = self.phase5.get_drawdown_warning()
                    if warning.warning_level in ['ORANGE', 'RED']:
                        self.notifier.send_risk_alert(
                            'drawdown',
                            warning.message,
                            {'drawdown_pct': f"{warning.drawdown_pct:.2%}"}
                        )

            except Exception as e:
                print(f"[执行器错误] {e}")

            time_module.sleep(1)  # 1秒循环

    def _process_signal(self, signal: TradeSignal):
        """处理信号"""
        accepted, reason = self.engine.receive_signal(signal)

        if not accepted:
            print(f"[信号拒绝] {signal.code} {signal.action}: {reason}")

    def submit_order(
        self,
        code: str,
        name: str,
        action: str,
        price: float,
        shares: int,
        reason: str = ""
    ) -> Tuple[bool, str]:
        """手动提交订单"""
        signal = TradeSignal(
            code=code,
            name=name,
            action=action,
            price=price,
            shares=shares,
            reason=reason,
            urgency="NORMAL"
        )

        accepted, reason = self.engine.receive_signal(signal)
        return accepted, reason

    def get_status(self) -> Dict:
        """获取状态"""
        return {
            'running': self._running,
            'account': self.engine.get_account_summary(),
            'positions': self.engine.get_positions(),
            'journal': self.journal.get_position_summary()
        }


# ============================================================
# 整合接口：Phase6Manager
# ============================================================

class Phase6Manager:
    """
    Phase 6 增强模块整合管理器
    """

    def __init__(
        self,
        phase5_manager=None,
        initial_cash: float = 100000,
        feishu_webhook: str = None
    ):
        self.executor = StrategyExecutor(
            phase5_manager,
            initial_cash,
            feishu_webhook
        )

    def start(self):
        """启动自动交易"""
        self.executor.start()

    def stop(self):
        """停止自动交易"""
        self.executor.stop()

    def submit_order(
        self,
        code: str,
        name: str,
        action: str,
        price: float,
        shares: int
    ) -> Tuple[bool, str]:
        """提交订单"""
        return self.executor.submit_order(code, name, action, price, shares)

    def get_status(self) -> Dict:
        """获取状态"""
        return self.executor.get_status()

    def get_market_status(self) -> Tuple[str, bool]:
        """获取市场状态"""
        status = MarketSession.get_market_status()
        is_trading = MarketSession.is_trading_time()
        return status.value, is_trading


# ============================================================
# Demo
# ============================================================

def demo():
    """Demo Phase 6 Enhanced Features"""
    print("=" * 70)
    print("Phase 6 Enhancement Demo - Real-time Trading & Automation")
    print("=" * 70)

    # 初始化
    manager = Phase6Manager(initial_cash=1000000)

    # ========== 1. Market Status Demo ==========
    print("\n[1] Market Status Demo")
    print("-" * 50)

    status, is_trading = manager.get_market_status()
    next_session, seconds = MarketSession.get_time_to_next_session()

    print(f"  Current Status: {status}")
    print(f"  Is Trading: {'Yes' if is_trading else 'No'}")
    print(f"  Next Session: {next_session} ({seconds}s)")

    # ========== 2. Automated Trading Engine Demo ==========
    print("\n[2] Automated Trading Engine Demo")
    print("-" * 50)

    engine = manager.executor.engine

    # 模拟下单
    accepted, reason = engine.receive_signal(TradeSignal(
        code='600519',
        name='Kweichow Moutai',
        action='BUY',
        price=1800.0,
        shares=100,
        reason='MACD Golden Cross',
        urgency='NORMAL'
    ))

    print(f"  Signal Accepted: {'Yes' if accepted else 'No'}")
    if not accepted:
        print(f"  Reason: {reason}")

    # 执行订单
    orders = engine.execute_pending_signals()
    print(f"  Orders Executed: {len(orders)}")

    for order in orders:
        print(f"    {order.order_id}: {order.action} {order.name} "
              f"{order.shares}@{order.filled_price} "
              f"[{order.status}]")

    # 账户摘要
    summary = engine.get_account_summary()
    print(f"\n  Account Summary:")
    print(f"    Cash: {summary['cash']:,.2f}")
    print(f"    Position Value: {summary['position_value']:,.2f}")
    print(f"    Total Assets: {summary['total_assets']:,.2f}")
    print(f"    Positions: {summary['position_count']}")

    # ========== 3. Trading Journal Demo ==========
    print("\n[3] Trading Journal Demo")
    print("-" * 50)

    journal = manager.executor.journal

    # 记录交易
    if orders:
        journal.log_trade(orders[0], strategy="MACD", signal_reason="Golden Cross Buy")

    # 快照持仓
    journal.snapshot_positions(
        engine.get_positions(),
        {'600519': 1820.0}
    )

    stats = journal.get_trade_statistics()
    print(f"  Trade Statistics:")
    print(f"    Total Trades: {stats.get('total_trades', 0)}")
    print(f"    Buy Trades: {stats.get('buy_trades', 0)}")
    print(f"    Sell Trades: {stats.get('sell_trades', 0)}")

    pos_summary = journal.get_position_summary()
    print(f"\n  Position Summary:")
    print(f"    Positions: {pos_summary.get('position_count', 0)}")
    print(f"    Market Value: {pos_summary.get('total_market_value', 0):,.2f}")
    print(f"    Total PnL: {pos_summary.get('total_pnl', 0):,.2f}")

    # ========== 4. Notification System Demo ==========
    print("\n[4] Notification System Demo")
    print("-" * 50)

    notifier = manager.executor.notifier
    notifier.send_custom("Phase 6 Trading System Startup Test")

    # 模拟风控预警
    notifier.send_risk_alert(
        'drawdown',
        'Drawdown reached 12%',
        {'drawdown': '12.3%', 'threshold': '15%'}
    )

    print("  Notifications sent (check console output)")

    # ========== 5. Real-time Quote Monitor Demo ==========
    print("\n[5] Real-time Quote Monitor Demo")
    print("-" * 50)

    monitor = manager.executor.quote_monitor

    # 模拟行情更新
    monitor.update_quote('600519', {
        'name': 'Kweichow Moutai',
        'current': 1820.0,
        'open': 1800.0,
        'high': 1830.0,
        'low': 1795.0,
        'volume': 1500000,
        'amount': 2700000000,
        'change_pct': 1.11
    })

    quote = monitor.get_quote('600519')
    if quote:
        print(f"  {quote.name}({quote.code})")
        print(f"    Current: {quote.current:.2f}")
        print(f"    Change: {quote.change_pct:+.2f}%")
        print(f"    Volume: {quote.volume:,.0f}")

    # 计算波动率
    for i in range(10):
        monitor.update_quote('600519', {
            'name': 'Kweichow Moutai',
            'current': 1820.0 + np.random.randn() * 10,
            'open': 1800.0,
            'high': 1830.0,
            'low': 1795.0,
            'volume': 1500000,
            'amount': 2700000000
        })

    vol = monitor.calculate_volatility('600519', window=10)
    print(f"    Volatility(10-period): {vol:.4f}")

    print("\n" + "=" * 70)
    print("Phase 6 Demo Complete")
    print("=" * 70)


if __name__ == '__main__':
    demo()