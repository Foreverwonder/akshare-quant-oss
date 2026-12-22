# 实盘对接文档 (Live Trading Integration Guide)

> 本文档说明如何将量化交易系统对接真实券商进行实盘交易

**版本**: 3.0
**更新日期**: 2026-03-25

---

## 1. 系统架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                         量化交易系统                                  │
├─────────────────────────────────────────────────────────────────────┤
│  信号生成层                                                          │
│  ├── Strategy Framework (策略引擎)                                  │
│  ├── Factor Mining (因子挖掘)                                      │
│  └── Signal Enhancer (信号增强)                                     │
├─────────────────────────────────────────────────────────────────────┤
│  交易执行层                                                          │
│  ├── TradingExecutor (交易执行器) ✅                               │
│  ├── TradingGateway (统一网关) ✅ NEW                             │
│  ├── SignalPortfolioIntegrator (信号组合集成器) ✅ NEW            │
│  └── Phase6RealtimeTrader (实时交易) ✅                           │
├─────────────────────────────────────────────────────────────────────┤
│  持仓监控层                                                          │
│  ├── PositionMonitor (持仓监控) ✅ NEW                             │
│  ├── RealTimeQuoteMonitor (行情监控) ✅                            │
│  └── TradingJournal (交易日志) ✅                                  │
├─────────────────────────────────────────────────────────────────────┤
│  通知告警层                                                          │
│  ├── SignalNotifier (信号通知) ✅                                 │
│  ├── AlertManager (告警管理) ✅                                   │
│  └── NotificationManager (通知管理) ✅                             │
├─────────────────────────────────────────────────────────────────────┤
│  券商适配层                                                          │
│  ├── BrokerAdapter (券商适配器) ✅                                │
│  ├── SimulatedBroker (模拟券商) ✅                                │
│  ├── CTPBroker (CTP接口) 🔜 待实现                               │
│  ├── XTPBroker (XTP接口) 🔜 待实现                               │
│  └── CustomBrokerAdapter (自定义适配器) ✅                        │
├─────────────────────────────────────────────────────────────────────┤
│  风控层                                                              │
│  ├── RiskControlLogger (风控日志) ✅                              │
│  ├── RiskAlertEngine (风险预警) ✅                                │
│  ├── PerformanceMonitor (性能监控) ✅                             │
│  └── EnhancedErrorHandler (错误处理) ✅                           │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2. 快速开始

### 2.1 使用TradingGateway（推荐）

`TradingGateway`是统一的交易网关，整合所有组件：

```python
from signal_portfolio_integrator import TradingGateway, TradingMode

# 创建网关（模拟模式）
gateway = TradingGateway(
    initial_cash=100000,
    mode=TradingMode.PAPER
)

# 运行完整交易周期
result = gateway.scan_and_execute(
    codes=['600519', '000858', '601318'],
    min_confidence=50.0
)

# 查看状态
status = gateway.get_status()
print(f"总资产: {status['account']['total_assets']}")
```

### 2.2 使用TradingExecutor（核心执行器）

```python
from trading_executor import TradingExecutor, TradingMode
from broker_implementations import create_broker

# 模拟交易
executor = TradingExecutor(
    initial_cash=100000,
    mode=TradingMode.PAPER
)

# 实盘交易（需要真实broker）
broker = create_broker("simulated")  # 或 'ctp', 'xtp'
executor = TradingExecutor(
    initial_cash=100000,
    mode=TradingMode.LIVE,
    broker=broker
)

# 扫描交易机会
signals = executor.scan_opportunities(
    codes=['600519', '000858', '601318'],
    min_confidence=50.0
)

# 执行信号
results = executor.execute_signals(signals, dry_run=False)
```

### 2.3 信号通知配置

```python
from signal_notification import SignalNotifier, NotificationConfig

# 创建通知配置
config = NotificationConfig(
    enable_desktop=True,
    enable_sound=True,
    enable_dingtalk=True,
    dingtalk_webhook="https://oapi.dingtalk.com/robot/send?access_token=xxx",
    dingtalk_secret="SEC...",  # 钉钉加签密钥
    min_strength=50.0
)

# 保存配置
config.to_file('notification_config.json')

# 创建通知器
notifier = SignalNotifier(config)

# 发送信号通知
signal = TradingSignal(
    code='600519',
    name='贵州茅台',
    signal_type='BUY',
    price=1850.0,
    strength=85.0,
    reason='MACD金叉',
    strategy='TrendFollowing'
)
notifier.notify(signal, NotificationLevel.INFO)
```

---

## 3. 持仓实时监控

### 3.1 PositionMonitor

```python
from signal_portfolio_integrator import PositionMonitor

# 创建监控器
monitor = PositionMonitor(
    stop_loss_pct=0.07,   # 7%止损
    take_profit_pct=0.15  # 15%止盈
)

# 添加告警回调
def on_alert(alert):
    print(f"[{alert.severity}] {alert.message}")

monitor.add_alert_callback(on_alert)

# 更新持仓
monitor.update_position(
    code='600519',
    name='贵州茅台',
    shares=100,
    avg_cost=1800.0,
    current_price=1850.0
)

# 检查止损/止盈
alerts = monitor.check_stops(total_assets=200000)

# 获取快照
snapshots = monitor.get_snapshots(total_assets=200000)
```

### 3.2 自动监控循环

```python
import threading
import time

def start_monitoring(gateway, interval=5.0):
    """启动持仓监控线程"""
    def monitor_loop():
        while gateway._running:
            try:
                # 获取实时价格
                codes = list(gateway.position_monitor.positions.keys())
                prices = fetch_realtime_quotes(codes)

                # 更新价格并检查告警
                gateway.update_prices(prices)
            except Exception as e:
                print(f"监控错误: {e}")

            time.sleep(interval)

    thread = threading.Thread(target=monitor_loop, daemon=True)
    thread.start()
    return thread
```

---

## 4. 券商接口

### 4.1 支持的券商

| 券商 | 类型 | 状态 | 说明 |
|------|------|------|------|
| SimulatedBroker | 模拟 | ✅ 已实现 | 模拟券商，用于回测和模拟交易 |
| CTPBroker | 期货 | 🔜 待实现 | CTP期货接口 |
| XTPBroker | 股票 | 🔜 待实现 | XTP股票接口 |
| CustomBrokerAdapter | 自定义 | ✅ 已实现 | 自定义券商适配器模板 |

### 4.2 SimulatedBroker (已实现)

```python
from broker_implementations import SimulatedBroker, BrokerAdapter

# 创建模拟券商
broker = SimulatedBroker(
    broker_id="SIMULATED",
    account="DEMO",
    password="demo"
)

# 设置初始资金
broker.set_cash(100000)

# 连接券商
broker.connect()

# 获取账户信息
account = broker.get_account_info()
print(f"账户: {account.account_name}")
print(f"现金: ¥{account.cash:,.2f}")
print(f"总资产: ¥{account.total_assets:,.2f}")

# 下单
result = broker.place_order(
    code='600519',
    side='buy',
    price=1800.0,
    shares=100
)
print(f"订单结果: {result}")

# 取消订单
success, message = broker.cancel_order(result['order_id'])
print(f"撤单结果: {success}, {message}")

# 断开连接
broker.disconnect()
```

### 3.3 CTP期货接口 (模板)

CTP (Comprehensive Transaction Platform) 是国内期货市场主流接口。

```python
from broker_implementations import BrokerInterface
from dataclasses import dataclass
from typing import Dict, List, Optional

class CTPBroker(BrokerInterface):
    """
    CTP期货接口

    需要安装: pyctp 或 easyctp
    pip install pyctp
    """

    def __init__(
        self,
        broker_id: str,
        account: str,
        password: str,
        front_trade: str = "",  # 交易前置地址
        front_quote: str = ""   # 行情前置地址
    ):
        super().__init__(broker_id, account, password)
        self.front_trade = front_trade
        self.front_quote = front_quote
        self.trade_api = None
        self.quote_api = None

    def connect(self) -> bool:
        """连接CTP服务器"""
        try:
            # 初始化交易API
            # self.trade_api = CThostFtdcTraderApi.CreateFtdcTraderApi()
            # self.trade_api.RegisterSpi(self)
            # self.trade_api.RegisterFront(self.front_trade)
            # self.trade_api.Init()
            return True
        except Exception as e:
            print(f"CTP连接失败: {e}")
            return False

    def get_account_info(self) -> BrokerAccount:
        """获取账户信息"""
        # 实现CTP账户查询
        pass

    def get_positions(self) -> List[BrokerPosition]:
        """获取持仓"""
        # 实现CTP持仓查询
        pass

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
        # 实现CTP下单
        pass

    def cancel_order(self, order_id: str):
        """撤单"""
        # 实现CTP撤单
        pass

    def get_orders(self, status: str = None) -> List[BrokerOrder]:
        """获取订单列表"""
        pass
```

### 3.4 XTP股票接口 (模板)

XTP (X Trading Platform) 是国内股票交易主流接口。

```python
from broker_implementations import BrokerInterface

class XTPBroker(BrokerInterface):
    """
    XTP股票接口

    需要安装: xtp
    pip install xtp
    """

    def __init__(
        self,
        broker_id: str,
        account: str,
        password: str,
        software_key: str = "",
        ip: str = "",
        port: int = 0
    ):
        super().__init__(broker_id, account, password)
        self.software_key = software_key
        self.ip = ip
        self.port = port
        self.session_id = 0

    def connect(self) -> bool:
        """连接XTP服务器"""
        try:
            # 初始化XTP
            # from xtp import XTPQuoteAPI, XTPTradeAPI
            # self.trade_api = XTPTradeAPI.CreateXTPTradeAPI()
            # self.session_id = self.trade_api.Login(
            #     self.ip, self.port, self.account, self.password, self.software_key
            # )
            return self.session_id > 0
        except Exception as e:
            print(f"XTP连接失败: {e}")
            return False

    def get_account_info(self) -> BrokerAccount:
        """获取账户信息"""
        # 实现XTP账户查询
        pass

    def get_positions(self) -> List[BrokerPosition]:
        """获取持仓"""
        # 实现XTP持仓查询
        pass

    def place_order(
        self,
        code: str,
        side: str,
        price: float,
        shares: int,
        order_type: str = "limit"
    ) -> Dict:
        """下单"""
        # 实现XTP下单
        pass

    def cancel_order(self, order_id: str):
        """撤单"""
        # 实现XTP撤单
        pass
```

### 3.5 自定义券商适配器

```python
from broker_implementations import BrokerAdapter, BrokerInterface
from typing import Dict, List

class MyBrokerAdapter(BrokerInterface):
    """
    自定义券商适配器

    继承 BrokerInterface 并实现以下方法：
    - connect()
    - disconnect()
    - get_account_info()
    - get_positions()
    - place_order()
    - cancel_order()
    - get_orders()
    """

    def __init__(self, api_key: str, api_secret: str):
        super().__init__(
            broker_id="CUSTOM",
            account=api_key,
            password=api_secret
        )
        self.api_key = api_key
        self.api_secret = api_secret
        self.api_base_url = "https://api.yourbroker.com"

    def connect(self) -> bool:
        """连接券商API"""
        try:
            response = self._call_api(
                '/auth/login',
                method='POST',
                data={'api_key': self.api_key, 'api_secret': self.api_secret}
            )
            self.token = response.get('token')
            return self.token is not None
        except Exception as e:
            print(f"连接失败: {e}")
            return False

    def get_account_info(self) -> BrokerAccount:
        """获取账户信息"""
        response = self._call_api('/account/info')
        return BrokerAccount(
            account_id=self.account,
            account_name=response.get('name', 'Custom Account'),
            cash=response.get('cash', 0),
            frozen_cash=response.get('frozen_cash', 0),
            market_value=response.get('market_value', 0),
            total_assets=response.get('total_assets', 0),
            total_pnl=response.get('total_pnl', 0),
            total_pnl_pct=response.get('total_pnl_pct', 0),
            status=response.get('status', 'normal')
        )

    def get_positions(self) -> List[BrokerPosition]:
        """获取持仓"""
        response = self._call_api('/positions')
        positions = []
        for item in response.get('positions', []):
            positions.append(BrokerPosition(
                code=item['code'],
                name=item['name'],
                shares=item['shares'],
                available_shares=item['available_shares'],
                avg_cost=item['avg_cost'],
                last_price=item['last_price'],
                market_value=item['market_value'],
                unrealized_pnl=item['unrealized_pnl'],
                unrealized_pnl_pct=item['unrealized_pnl_pct']
            ))
        return positions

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
        response = self._call_api(
            '/orders',
            method='POST',
            data={
                'code': code,
                'side': side,
                'price': price,
                'shares': shares,
                'order_type': order_type
            }
        )
        return {
            'success': response.get('order_id') is not None,
            'order_id': response.get('order_id'),
            'message': response.get('message', '')
        }

    def cancel_order(self, order_id: str) -> tuple:
        """撤单"""
        response = self._call_api(f'/orders/{order_id}', method='DELETE')
        return response.get('success', False), response.get('message', '')

    def get_orders(self, status: str = None) -> List[BrokerOrder]:
        """获取订单列表"""
        response = self._call_api('/orders')
        orders = []
        for item in response.get('orders', []):
            if status and item['status'] != status:
                continue
            orders.append(BrokerOrder(
                order_id=item['order_id'],
                client_order_id=item.get('client_order_id', ''),
                code=item['code'],
                name=item['name'],
                side=item['side'],
                order_type=item['order_type'],
                price=item['price'],
                stop_price=item.get('stop_price', 0),
                shares=item['shares'],
                filled_shares=item['filled_shares'],
                avg_fill_price=item['avg_fill_price'],
                status=item['status'],
                submit_time=item['submit_time'],
                update_time=item['update_time'],
                cancel_time=item.get('cancel_time', ''),
                reject_reason=item.get('reject_reason', '')
            ))
        return orders

    def _call_api(self, endpoint: str, method: str = 'GET', data: Dict = None) -> Dict:
        """调用券商API"""
        import requests
        headers = {'Authorization': f'Bearer {self.token}'} if hasattr(self, 'token') else {}
        url = f"{self.api_base_url}{endpoint}"

        if method == 'GET':
            return requests.get(url, headers=headers).json()
        elif method == 'POST':
            return requests.post(url, json=data, headers=headers).json()
        elif method == 'DELETE':
            return requests.delete(url, headers=headers).json()

        return {}
```

---

## 4. 交易执行流程

### 4.1 完整交易周期

```python
from trading_executor import TradingExecutor
from broker_implementations import SimulatedBroker
from risk_control_logger import RiskControlLogger
from performance_monitor import PerformanceMonitor
from enhanced_error_handler import ErrorHandler

# 1. 创建组件
broker = SimulatedBroker()
broker.set_cash(100000)

logger = RiskControlLogger()
performance = PerformanceMonitor()
error_handler = ErrorHandler(max_retries=3)

# 2. 创建执行器
executor = TradingExecutor(
    initial_cash=100000,
    mode=TradingMode.LIVE,
    broker=broker
)

# 3. 配置调度器
executor.scheduler.add_task(
    task_id='daily_scan',
    task_type='both',
    schedule='daily',
    hour=9,
    codes=['600519', '000858', '601318']
)

# 4. 启动调度器
executor.scheduler.start(interval_seconds=300)

# 5. 运行完整交易周期
result = executor.run_trading_cycle(
    codes=['600519', '000858', '601318'],
    strategies=[TrendFollowingStrategy(5, 20)],
    dry_run=False
)

print(f"扫描信号: {len(result['signals'])}")
print(f"执行交易: {len(result['executions'])}")
```

### 4.2 信号聚合与过滤

```python
from trading_executor import SignalAggregator
from signal_notification import TradingSignal

aggregator = SignalAggregator()

signals = [
    TradingSignal('600519', '贵州茅台', 'BUY', 1800, 80, 'MACD金叉', 'MACD'),
    TradingSignal('600519', '贵州茅台', 'BUY', 1800, 75, '均线多头', 'MA'),
    TradingSignal('600519', '贵州茅台', 'SELL', 1800, 60, 'RSI超买', 'RSI'),
]

aggregated = aggregator.aggregate_signals(signals)
active = aggregator.get_active_signals()
```

---

## 5. 风控配置

### 5.1 风控规则

```python
from risk_control_logger import RiskControlLogger, RiskAlertEngine, LogLevel, RiskEventType
from money_management import MoneyManager, RiskLimit

logger = RiskControlLogger()
alert_engine = RiskAlertEngine(logger)

# 配置预警阈值
alert_engine.alert_thresholds = {
    'max_drawdown': 0.15,        # 最大回撤15%
    'max_position': 0.85,         # 最大仓位85%
    'max_single_position': 0.25,  # 单只仓位25%
    'max_daily_loss': 0.05,       # 单日最大亏损5%
    'min_cash_ratio': 0.05       # 最小现金比例5%
}

# 创建资金管理器
money_manager = MoneyManager(
    initial_cash=100000,
    risk_limit=RiskLimit(
        max_single_position=0.20,
        max_total_position=0.85,
        max_drawdown_stop=0.15,
        correlation_threshold=0.7
    )
)

# 检查是否可以开仓
can_open, msg = money_manager.can_open_position(
    code='600519',
    price=1800,
    shares=100,
    current_prices={'600519': 1800}
)

print(f"可以开仓: {can_open}, 原因: {msg}")
```

### 5.2 移动止损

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
    print("触发移动止损，应卖出!")
```

---

## 6. 增强错误处理

### 6.1 错误处理器

```python
from enhanced_error_handler import ErrorHandler, RetryConfig, CircuitBreaker

# 创建错误处理器
error_handler = ErrorHandler(
    max_retries=3,
    base_delay=1.0,
    max_delay=60.0,
    exponential_base=2
)

# 添加 Circuit Breaker
error_handler.add_circuit_breaker(
    name='broker_api',
    failure_threshold=5,
    recovery_timeout=60
)

# 使用装饰器自动重试
@error_handler.retry_on_exception(max_retries=3, exceptions=[ConnectionError, TimeoutError])
def place_order_with_retry(broker, code, side, price, shares):
    return broker.place_order(code, side, price, shares)

# 调用
result = place_order_with_retry(broker, '600519', 'buy', 1800, 100)
```

### 6.2 日志记录最佳实践

```python
from enhanced_error_handler import StructuredLogger

logger = StructuredLogger('trading')

# 结构化日志
logger.info("订单执行", order_id="12345", code="600519", side="buy", price=1800)

# 带上下文的错误日志
logger.error("下单失败",
    error= str(e),
    code="600519",
    side="buy",
    price=1800,
    context={"user": "trader1", "mode": "live"}
)
```

---

## 7. 性能监控

### 7.1 性能监控配置

```python
from performance_monitor import PerformanceMonitor, MetricsCollector

monitor = PerformanceMonitor()
collector = MetricsCollector()

# 记录交易延迟
monitor.record_trade_latency(order_id="12345", latency_ms=45.2)

# 记录系统指标
monitor.record_system_metrics(
    cpu_percent=45.5,
    memory_percent=62.3,
    disk_percent=45.0
)

# 获取性能报告
report = monitor.get_performance_report()
print(f"平均延迟: {report['avg_latency_ms']}ms")
print(f>P95延迟: {report['p95_latency_ms']}ms")
```

---

## 8. 实盘对接检查清单

### 8.1 开发阶段 (系统功能)
- [x] 模拟交易验证策略正确性 (TradingExecutor + PAPER模式)
- [x] 回测验证策略盈利能力 (ParallelBacktestEngine)
- [x] 风控规则测试 (PositionMonitor + AlertManager)
- [x] 信号延迟测试 (SignalAggregator)
- [x] 邮件/钉钉/飞书通知 (SignalNotifier + AlertManager)
- [x] 持仓实时监控 (PositionMonitor)
- [x] 错误处理和重试 (EnhancedErrorHandler)

### 8.2 准备阶段 (需账号/权限)
- [ ] 券商账户开通
- [ ] API权限申请（XTP/CTP）
- [ ] 密钥配置
- [ ] 交易时间段验证
- [ ] 资金账户绑定
- [ ] 真实行情数据权限

### 8.3 启动阶段
- [ ] 模拟交易运行1周
- [ ] 小资金实盘测试
- [ ] 全量风控验证
- [ ] 监控告警配置（钉钉webhook）
- [ ] 通知通道测试

### 8.4 运维阶段
- [ ] 每日交易日志检查 (TradingJournal)
- [ ] 资金曲线监控
- [ ] 异常情况告警
- [ ] 定期策略评估
- [ ] 性能监控验证 (PerformanceMonitor)

---

## 9. 新增组件详解

### 9.1 TradingGateway (统一网关)

`TradingGateway`是推荐使用的统一入口，整合了所有组件：

```python
from signal_portfolio_integrator import TradingGateway, TradingMode

# 创建网关
gateway = TradingGateway(
    initial_cash=100000,
    mode=TradingMode.PAPER  # 或 TradingMode.LIVE
)

# 运行完整交易周期
result = gateway.scan_and_execute(
    codes=['600519', '000858'],
    min_confidence=50.0
)

# 获取状态
status = gateway.get_status()
```

### 9.2 PositionMonitor (持仓监控)

自动检测止损/止盈/移动止损：

```python
from signal_portfolio_integrator import PositionMonitor

monitor = PositionMonitor(
    stop_loss_pct=0.07,   # 7%止损
    take_profit_pct=0.15  # 15%止盈
)

# 更新持仓数据
monitor.update_position('600519', '贵州茅台', 100, 1800.0, 1850.0)

# 检查是否触发
alerts = monitor.check_stops(total_assets=200000)
```

### 9.3 SignalPortfolioIntegrator

整合信号推送和投资组合管理：

```python
from signal_portfolio_integrator import (
    TradingGateway,
    PositionMonitor,
    SignalNotifier
)

# 创建并配置
gateway = TradingGateway(initial_cash=100000)
gateway.position_monitor.set_notifier(notifier)
gateway.position_monitor.add_alert_callback(lambda a: print(f"告警: {a.message}"))
```

---

## 10. API参考

### 9.1 BrokerInterface

```python
class BrokerInterface:
    """券商接口基类"""

    def __init__(self, broker_id: str, account: str, password: str):
        self.broker_id = broker_id
        self.account = account
        self.password = password
        self.connected = False

    def connect(self) -> bool:
        """连接券商"""
        raise NotImplementedError

    def disconnect(self):
        """断开连接"""
        raise NotImplementedError

    def get_account_info(self) -> BrokerAccount:
        """获取账户信息"""
        raise NotImplementedError

    def get_positions(self) -> List[BrokerPosition]:
        """获取持仓"""
        raise NotImplementedError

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
        raise NotImplementedError

    def cancel_order(self, order_id: str) -> Tuple[bool, str]:
        """撤单"""
        raise NotImplementedError

    def get_orders(self, status: str = None) -> List[BrokerOrder]:
        """获取订单"""
        raise NotImplementedError
```

### 9.2 BrokerAdapter

```python
class BrokerAdapter:
    """券商适配器"""

    def __init__(self, broker: BrokerInterface):
        self.broker = broker

    def get_standard_account(self) -> Dict:
        """获取标准账户信息"""

    def get_standard_positions(self) -> List[Dict]:
        """获取标准持仓"""

    def place_limit_order(
        self,
        code: str,
        side: str,
        price: float,
        shares: int
    ) -> Tuple[bool, str, str]:
        """下限价单"""

    def place_market_order(
        self,
        code: str,
        side: str,
        shares: int
    ) -> Tuple[bool, str, str]:
        """下市价单"""

    def cancel_order_safe(self, order_id: str) -> Tuple[bool, str]:
        """安全撤单"""
```

---

## 10. 常见问题

### Q1: 如何切换模拟/实盘模式？
```python
# 模拟交易
executor = TradingExecutor(mode=TradingMode.PAPER)

# 实盘交易
executor = TradingExecutor(mode=TradingMode.LIVE)
```

### Q2: 如何添加新的券商？
```python
from broker_implementations import create_broker

# 使用工厂函数
broker = create_broker("simulated")

# 或直接实例化
from broker_implementations import CTPBroker, XTPBroker
broker = CTPBroker(broker_id="1234", account="YOUR_ACCOUNT", password="YOUR_PASS")
```

### Q3: 订单失败如何处理？
```python
from enhanced_error_handler import ErrorHandler

error_handler = ErrorHandler()

@error_handler.retry_on_exception(max_retries=3)
def safe_place_order(broker, code, side, price, shares):
    return broker.place_order(code, side, price, shares)

result = safe_place_order(broker, '600519', 'buy', 1800, 100)
if not result['success']:
    logger.log_risk_event(
        event_type=RiskEventType.ORDER_REJECTED.value,
        level=LogLevel.ERROR.value,
        message=result.get('message', 'Order failed')
    )
```

### Q4: 如何配置性能告警？
```python
from performance_monitor import PerformanceMonitor

monitor = PerformanceMonitor()
monitor.alert_thresholds = {
    'max_latency_ms': 1000,      # 最大延迟1秒
    'max_error_rate': 0.05,      # 最大错误率5%
    'min_throughput': 10         # 最小吞吐量10笔/秒
}
```

---

## 11. 联系方式

如有问题，请联系系统维护者或提交Issue。