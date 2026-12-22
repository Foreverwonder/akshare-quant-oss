# 量化交易系统 API 文档

> Comprehensive API Reference for Quantitative Trading System

**版本**: 2.0
**更新日期**: 2026-03-25

---

## 1. 核心模块概览

| 模块 | 文件 | 说明 |
|------|------|------|
| 实时交易 | `live_trading.py` | 资金管理、持仓管理、风险控制 |
| 券商接口 | `broker_implementations.py` | 多券商适配器实现 |
| 风控日志 | `risk_control_logger.py` | SQLite日志、风险事件 |
| 错误处理 | `enhanced_error_handler.py` | 重试、熔断、结构化日志 |
| 性能监控 | `performance_monitor.py` | 延迟追踪、吞吐量、系统指标 |
| 交易执行 | `trading_executor.py` | 信号执行、调度器 |
| 信号通知 | `signal_notification.py` | 交易信号推送 |
| 资金管理 | `money_management.py` | 资金分配、风险限制 |
| 持仓分析 | `position_analysis.py` | 持仓分析、归因 |

---

## 2. live_trading.py

### 2.1 LiveCapitalManager

实盘资金管理器。

```python
from live_trading import LiveCapitalManager

manager = LiveCapitalManager(
    initial_cash=100000.0,      # 初始资金
    reserved_cash=5000.0,       # 预留资金
    max_position_pct=0.80,       # 最大仓位80%
    max_single_position_pct=0.20, # 单只最大仓位20%
    max_drawdown_pct=0.15,       # 最大回撤15%
    max_leverage=1.0             # 最大杠杆
)
```

#### 方法

##### get_account_balance(prices: Dict[str, float]) -> AccountBalance

获取账户资金状况。

```python
balance = manager.get_account_balance({'600519': 1800})
# AccountBalance(cash=80000, frozen_cash=0, market_value=180000, ...)
```

##### get_positions(prices: Dict[str, float]) -> List[Position]

获取持仓列表。

```python
positions = manager.get_positions({'600519': 1820, '000858': 155})
for p in positions:
    print(f"{p.code} {p.name}: {p.shares}股, 盈亏¥{p.unrealized_pnl}")
```

##### execute_buy(code: str, name: str, price: float, shares: int) -> Tuple[bool, str]

执行买入。

```python
success, message = manager.execute_buy('600519', '贵州茅台', 1800, 100)
```

##### execute_sell(code: str, price: float, shares: int) -> Tuple[bool, str, float]

执行卖出。

```python
success, message, pnl = manager.execute_sell('600519', 1850, 50)
```

##### check_risk(prices: Dict[str, float]) -> List[RiskAlert]

检查风险状态。

```python
alerts = manager.check_risk({'600519': 1700})
for a in alerts:
    print(f"[{a.level}] {a.message}")
```

##### get_summary(prices: Dict[str, float]) -> Dict

获取账户摘要。

```python
summary = manager.get_summary({'600519': 1780})
```

### 2.2 数据类

#### Position

```python
@dataclass
class Position:
    code: str               # 证券代码
    name: str               # 证券名称
    shares: int             # 持仓数量
    avg_cost: float         # 成本价
    current_price: float    # 当前价
    market_value: float     # 市值
    unrealized_pnl: float   # 浮动盈亏
    unrealized_pnl_pct: float # 盈亏比例
    today_volume: int       # 今日成交量
    today_pnl: float        # 今日盈亏
    position_pct: float     # 仓位占比
```

#### AccountBalance

```python
@dataclass
class AccountBalance:
    cash: float             # 可用资金
    frozen_cash: float      # 冻结资金
    market_value: float     # 持仓市值
    total_assets: float     # 总资产
    initial_cash: float     # 初始资金
    total_pnl: float        # 总盈亏
    total_pnl_pct: float   # 总盈亏比例
    today_pnl: float        # 今日盈亏
    available_cash: float   # 可用资金（含预留）
    commission_today: float # 今日手续费
```

#### RiskAlert

```python
@dataclass
class RiskAlert:
    level: str              # WARNING / DANGER
    alert_type: str         # position/drawdown/leverage/cash
    message: str            # 告警消息
    timestamp: str           # 告警时间
    action_required: bool   # 是否需要行动
```

### 2.3 BrokerInterface

券商接口基类。

```python
class BrokerInterface:
    def __init__(self, broker_id: str, account: str, password: str):
        self.broker_id = broker_id
        self.account = account
        self.password = password
        self.connected = False

    def connect(self) -> bool:
        """连接券商"""

    def disconnect(self):
        """断开连接"""

    def get_account_info(self) -> BrokerAccount:
        """获取账户信息"""

    def get_positions(self) -> List[BrokerPosition]:
        """获取持仓"""

    def place_order(
        self,
        code: str,
        side: str,
        price: float,
        shares: int,
        order_type: str = "limit",
        stop_price: float = 0.0,
        client_order_id: str = ""
    ) -> Dict:
        """下单"""

    def cancel_order(self, order_id: str) -> Tuple[bool, str]:
        """撤单"""

    def get_orders(self, status: str = None) -> List[BrokerOrder]:
        """获取订单"""
```

---

## 3. broker_implementations.py

### 3.1 SimulatedBroker

模拟券商实现。

```python
from broker_implementations import SimulatedBroker

broker = SimulatedBroker(
    broker_id="SIMULATED",
    account="DEMO",
    password="demo"
)
broker.set_cash(100000)
broker.connect()
```

#### 方法

##### connect() -> bool

连接券商。

##### disconnect()

断开连接。

##### get_account_info() -> BrokerAccount

获取账户信息。

##### get_positions() -> List[BrokerPosition]

获取持仓。

##### place_order(...) -> Dict

下单。

```python
result = broker.place_order(
    code='600519',
    side='buy',
    price=1800.0,
    shares=100,
    order_type='limit'  # limit/market/stop/stop_limit
)
```

##### cancel_order(order_id: str) -> Tuple[bool, str]

撤单。

##### get_orders(status: str = None) -> List[BrokerOrder]

获取订单列表。

##### get_order(order_id: str) -> Optional[BrokerOrder]

获取单个订单。

##### update_position_price(code: str, price: float)

更新持仓价格。

### 3.2 BrokerAdapter

券商适配器，将不同券商接口统一。

```python
from broker_implementations import BrokerAdapter

adapter = BrokerAdapter(broker)

# 下限价单
success, message, order_id = adapter.place_limit_order(
    code='600519',
    side='buy',
    price=1800.0,
    shares=100
)

# 下市价单
success, message, order_id = adapter.place_market_order(
    code='600519',
    side='buy',
    shares=100
)

# 安全撤单
success, message = adapter.cancel_order_safe(order_id)
```

### 3.3 create_broker()

工厂函数创建券商实例。

```python
from broker_implementations import create_broker

# 模拟券商
broker = create_broker("simulated", broker_id="SIM", account="DEMO")
```

### 3.4 数据类

#### BrokerOrder

```python
@dataclass
class BrokerOrder:
    order_id: str           # 券商订单号
    client_order_id: str    # 客户端订单号
    code: str               # 证券代码
    name: str               # 证券名称
    side: str               # buy/sell
    order_type: str         # 订单类型
    price: float            # 委托价格
    stop_price: float       # 止损价格
    shares: int             # 委托数量
    filled_shares: int      # 成交数量
    avg_fill_price: float   # 成交均价
    status: str             # 订单状态
    submit_time: str        # 提交时间
    update_time: str        # 更新时间
    cancel_time: str        # 撤销时间
    reject_reason: str       # 拒绝原因
```

#### BrokerPosition

```python
@dataclass
class BrokerPosition:
    code: str
    name: str
    shares: int
    available_shares: int
    avg_cost: float
    last_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
```

#### BrokerAccount

```python
@dataclass
class BrokerAccount:
    account_id: str
    account_name: str
    cash: float
    frozen_cash: float
    market_value: float
    total_assets: float
    total_pnl: float
    total_pnl_pct: float
    status: str
```

### 3.5 枚举

#### OrderType

```python
class OrderType(Enum):
    LIMIT = "limit"           # 限价单
    MARKET = "market"         # 市价单
    STOP = "stop"             # 止损单
    STOP_LIMIT = "stop_limit" # 止损限价单
```

#### OrderStatus

```python
class OrderStatus(Enum):
    SUBMITTING = "submitting"       # 提交中
    SUBMITTED = "submitted"         # 已提交
    PARTIAL_FILLED = "partial_filled" # 部分成交
    FILLED = "filled"              # 全部成交
    CANCELLED = "cancelled"        # 已撤销
    REJECTED = "rejected"          # 已拒绝
    EXPIRED = "expired"            # 已过期
```

---

## 4. risk_control_logger.py

### 4.1 RiskControlLogger

风控日志记录器。

```python
from risk_control_logger import RiskControlLogger

logger = RiskControlLogger(db_path='logs/risk_control.db')
```

#### 方法

##### log_trade(...) -> str

记录交易。

```python
log_id = logger.log_trade(
    action='BUY',
    code='600519',
    name='贵州茅台',
    price=1800,
    shares=100,
    amount=180000,
    commission=54.3,
    balance_before=100000,
    balance_after=99946,
    strategy='MACD',
    order_id='ORD001'
)
```

##### snapshot_position(...) -> str

记录持仓快照。

##### snapshot_capital(capital_manager, prices) -> str

记录资金快照。

##### log_risk_event(...) -> str

记录风险事件。

```python
from risk_control_logger import RiskEventType, LogLevel

event_id = logger.log_risk_event(
    event_type=RiskEventType.DRAWOWN_LIMIT.value,
    level=LogLevel.WARNING.value,
    message="回撤达到12%",
    details={'drawdown': 0.12}
)
```

##### get_trade_logs(...) -> List[Dict]

获取交易日志。

##### get_risk_events(...) -> List[Dict]

获取风险事件。

##### get_trade_statistics(...) -> Dict

获取交易统计。

##### get_capital_analysis(days: int = 30) -> Dict

获取资金分析。

##### get_position_analysis(code: str, days: int = 30) -> Dict

获取持仓分析。

##### export_logs(export_path: str, format: str = 'json')

导出日志。

### 4.2 RiskAlertEngine

风险预警引擎。

```python
from risk_control_logger import RiskAlertEngine

alert_engine = RiskAlertEngine(logger)
alert_engine.alert_thresholds = {
    'max_drawdown': 0.15,
    'max_position': 0.85,
    'max_single_position': 0.25,
    'max_daily_loss': 0.05,
    'min_cash_ratio': 0.05
}

events = alert_engine.check_and_alert(capital_manager, {'600519': 1700})
```

### 4.3 枚举

#### LogLevel

```python
class LogLevel(Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"
```

#### RiskEventType

```python
class RiskEventType(Enum):
    POSITION_LIMIT = "position_limit"        # 仓位超限
    DRAWOWN_LIMIT = "drawdown_limit"        # 回撤超限
    SINGLE_POSITION_LIMIT = "single_position" # 单只仓位超限
    CASH_SHORTAGE = "cash_shortage"          # 资金不足
    LEVERAGE_LIMIT = "leverage_limit"        # 杠杆超限
    STOP_LOSS = "stop_loss"                 # 止损触发
    TAKE_PROFIT = "take_profit"             # 止盈触发
    ACCOUNT_LOCKED = "account_locked"       # 账户锁定
    TRADING_BAN = "trading_ban"             # 交易禁止
```

---

## 5. enhanced_error_handler.py

### 5.1 ErrorHandler

统一错误处理器。

```python
from enhanced_error_handler import ErrorHandler

error_handler = ErrorHandler(
    max_retries=3,
    base_delay=1.0,
    max_delay=60.0,
    exponential_base=2.0
)
```

#### 方法

##### retry_on_exception()

重试装饰器。

```python
@error_handler.retry_on_exception(max_retries=3, exceptions=(ConnectionError,))
def unreliable_function():
    pass
```

##### add_circuit_breaker()

添加熔断器。

```python
error_handler.add_circuit_breaker(
    name='broker_api',
    failure_threshold=5,
    recovery_timeout=60
)
```

##### call_with_circuit_breaker() -> Any

使用熔断器调用。

```python
result = error_handler.call_with_circuit_breaker(
    'broker_api',
    broker.get_account_info
)
```

##### get_error_stats() -> Dict

获取错误统计。

### 5.2 CircuitBreaker

熔断器实现。

```python
from enhanced_error_handler import CircuitBreaker, CircuitBreakerOpen

breaker = CircuitBreaker(
    name='test',
    failure_threshold=5,
    recovery_timeout=60,
    half_open_max_calls=3
)

try:
    result = breaker.call(func, *args, **kwargs)
except CircuitBreakerOpen:
    print("Circuit breaker is open!")
```

### 5.3 StructuredLogger

结构化日志记录器。

```python
from enhanced_error_handler import StructuredLogger

logger = StructuredLogger('trading')

logger.info("Order placed", order_id="12345", code="600519")
logger.error("Order failed", error=e, code="600519")
```

#### 方法

##### set_context()

设置日志上下文。

##### clear_context()

清除上下文。

##### debug/info/warning/error/critical()

记录各级别日志。

### 5.4 TradeLogger

交易专用日志。

```python
from enhanced_error_handler import TradeLogger

trade_logger = TradeLogger()
trade_logger.set_trade_context(account_id="ACC001", strategy="MACD")

trade_logger.log_order_submit("ORD001", "600519", "buy", 1800, 100)
trade_logger.log_order_fill("ORD001", "600519", "buy", 1800, 100, 5.4)
trade_logger.log_risk_alert("drawdown", "WARNING", "Drawdown exceeded 10%")
```

### 5.5 ErrorCategory

```python
class ErrorCategory(Enum):
    NETWORK = "network"         # 网络错误
    AUTHENTICATION = "auth"     # 认证错误
    VALIDATION = "validation"    # 验证错误
    RATE_LIMIT = "rate_limit"   # 频率限制
    BROKER = "broker"           # 券商错误
    SYSTEM = "system"           # 系统错误
    UNKNOWN = "unknown"         # 未知错误
```

---

## 6. performance_monitor.py

### 6.1 PerformanceMonitor

性能监控器。

```python
from performance_monitor import PerformanceMonitor

monitor = PerformanceMonitor()
monitor.start(interval_seconds=5)  # 启动监控
```

#### 方法

##### start(interval_seconds: int = 5)

启动监控。

##### stop()

停止监控。

##### record_trade_latency(order_id: str, latency_ms: float, success: bool = True)

记录交易延迟。

```python
monitor.record_trade_latency("ORD001", 45.2, True)
```

##### record_operation(operation: str, latency_ms: float, success: bool = True)

记录操作延迟。

##### get_performance_report() -> PerformanceReport

获取性能报告。

```python
report = monitor.get_performance_report()
print(f"Avg latency: {report.avg_latency_ms}ms")
print(f"P95 latency: {report.p95_latency_ms}ms")
print(f"Throughput: {report.ops_per_second} ops/s")
```

##### get_latency_by_operation() -> Dict[str, Dict]

按操作类型获取延迟统计。

##### export_metrics(export_path: str = None) -> str

导出指标。

##### on_alert(callback: callable)

注册告警回调。

### 6.2 SystemMonitor

系统资源监控。

```python
from performance_monitor import SystemMonitor

sys_monitor = SystemMonitor()
metrics = sys_monitor.get_metrics()
print(f"CPU: {metrics.cpu_percent}%")
print(f"Memory: {metrics.memory_percent}%")
```

### 6.3 MetricsCollector

指标收集器。

```python
from performance_monitor import MetricsCollector

collector = MetricsCollector(monitor)

# 使用上下文管理器
with collector.context("place_order") as ctx:
    # 执行操作
    ctx.success = True
```

### 6.4 PerformanceReport

```python
@dataclass
class PerformanceReport:
    period: str
    start_time: str
    end_time: str
    total_operations: int
    success_rate: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    max_latency_ms: float
    min_latency_ms: float
    ops_per_second: float
    system_metrics: Dict
```

---

## 7. trading_executor.py

### 7.1 TradingExecutor

交易执行器。

```python
from trading_executor import TradingExecutor, TradingMode

executor = TradingExecutor(
    initial_cash=100000,
    mode=TradingMode.PAPER  # PAPER / LIVE
)
```

#### 方法

##### scan_opportunities(codes, strategies, min_confidence) -> List[TradingSignal]

扫描交易机会。

##### execute_signals(signals, dry_run) -> List[TradeExecution]

执行交易信号。

##### run_trading_cycle(codes, strategies, dry_run) -> Dict

运行完整交易周期。

### 7.2 TradingMode

```python
class TradingMode(Enum):
    PAPER = "paper"  # 模拟交易
    LIVE = "live"    # 实盘交易
```

---

## 8. money_management.py

### 8.1 MoneyManager

资金管理器。

```python
from money_management import MoneyManager, RiskLimit

money_manager = MoneyManager(
    initial_cash=100000,
    risk_limit=RiskLimit(
        max_single_position=0.20,
        max_total_position=0.85,
        max_drawdown_stop=0.15,
        correlation_threshold=0.7
    )
)
```

#### 方法

##### can_open_position(code, price, shares, current_prices) -> Tuple[bool, str]

检查是否可以开仓。

##### calculate_position_size(code, price, strategy) -> int

计算持仓数量。

### 8.2 TrailingStopManager

移动止损管理器。

```python
from money_management import TrailingStopManager

trailing_mgr = TrailingStopManager()

trailing_mgr.track_position(
    code='600519',
    entry_price=1700,
    current_price=1800,
    trailing_pct=5
)

if trailing_mgr.should_stop('600519', current_price=1710):
    print("应触发止损!")
```

---

## 9. 使用示例

### 9.1 完整实盘交易流程

```python
from live_trading import LiveCapitalManager
from broker_implementations import create_broker
from risk_control_logger import RiskControlLogger, RiskAlertEngine
from enhanced_error_handler import ErrorHandler, TradeLogger
from performance_monitor import PerformanceMonitor
from money_management import MoneyManager, RiskLimit

# 1. 初始化组件
broker = create_broker("simulated")
broker.set_cash(100000)

logger = RiskControlLogger()
alert_engine = RiskAlertEngine(logger)
error_handler = ErrorHandler()
trade_logger = TradeLogger()
performance_monitor = PerformanceMonitor()
money_manager = MoneyManager(
    initial_cash=100000,
    risk_limit=RiskLimit(max_drawdown_stop=0.15)
)

# 2. 设置交易上下文
trade_logger.set_trade_context(
    account_id="ACC001",
    broker_id="SIM",
    strategy="MACD",
    mode="live"
)

# 3. 连接券商
broker.connect()

# 4. 创建资金管理器
manager = LiveCapitalManager(initial_cash=100000)

# 5. 执行交易（带性能追踪）
with performance_monitor.latency_tracker.record_context("place_order"):
    success, message = manager.execute_buy('600519', '贵州茅台', 1800, 100)

    if success:
        trade_logger.log_order_submit("ORD001", "600519", "buy", 1800, 100)
        trade_logger.log_order_fill("ORD001", "600519", "buy", 1800, 100, 5.4)
    else:
        trade_logger.log_order_reject("ORD001", "600519", message)

# 6. 风险检查
alerts = manager.check_risk({'600519': 1750})
for alert in alerts:
    trade_logger.log_risk_alert(alert.alert_type, alert.level, alert.message)

# 7. 获取性能报告
report = performance_monitor.get_performance_report()
print(f"Avg latency: {report.avg_latency_ms}ms")
```

---

## 10. 错误码参考

| 错误码 | 说明 | 处理建议 |
|--------|------|----------|
| E001 | 连接失败 | 检查网络，尝试重连 |
| E002 | 认证失败 | 检查账户密码 |
| E003 | 资金不足 | 充值或减少下单量 |
| E004 | 仓位超限 | 调整风控参数 |
| E005 | 订单拒绝 | 检查订单合法性 |
| E006 | 频率超限 | 降低请求频率 |
| E007 | 熔断触发 | 等待后重试 |
| E008 | 系统错误 | 联系技术支持 |