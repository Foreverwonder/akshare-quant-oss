"""
信号推送与投资组合集成模块 (Signal Portfolio Integrator)
整合信号通知、持仓监控、错误处理到统一交易系统

功能:
1. 信号推送集成（邮件/钉钉/飞书）
2. 持仓实时监控与告警
3. 投资组合状态管理
4. 交易执行与通知联动
5. 实盘/模拟模式统一接口
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import json
import os
import threading
import time
import traceback

# 导入现有模块
from signal_notification import (
    SignalNotifier, TradingSignal as NTSignal, NotificationConfig,
    NotificationLevel, AlertManager, DingTalkSigner
)
from trading_executor import (
    TradingExecutor, TradingMode, TradingSignal, TradeExecution,
    SignalAggregator
)
from broker_implementations import SimulatedBroker, BrokerAdapter, create_broker
from phase6_realtime_trading import (
    RealTimeQuoteMonitor, MarketSession, MarketStatus,
    AutomatedTradingEngine, TradingJournal, NotificationManager
)
from enhanced_error_handler import ErrorHandler, RetryConfig, CircuitBreaker
from live_trading import LiveCapitalManager


# ============================================================
# 第一部分：投资组合持仓监控
# ============================================================

@dataclass
class PositionSnapshot:
    """持仓快照"""
    code: str
    name: str
    shares: int
    avg_cost: float
    current_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    weight: float  # 占总资产比例
    timestamp: str


@dataclass
class PortfolioAlert:
    """组合告警"""
    alert_type: str           # 'stop_loss' / 'take_profit' / 'risk' / 'price'
    code: str
    message: str
    severity: str              # 'INFO' / 'WARNING' / 'CRITICAL'
    action_required: bool
    timestamp: str


class PositionMonitor:
    """
    持仓实时监控器

    功能:
    - 持仓实时价格追踪
    - 止损/止盈自动检测
    - 风险指标实时计算
    - 告警自动触发
    """

    def __init__(
        self,
        update_interval: float = 5.0,
        stop_loss_pct: float = 0.07,
        take_profit_pct: float = 0.15
    ):
        self.update_interval = update_interval
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct

        # 持仓数据
        self.positions: Dict[str, Dict] = {}  # code -> {name, shares, avg_cost, ...}
        self.price_history: Dict[str, List[float]] = {}

        # 监控状态
        self._high_prices: Dict[str, float] = {}  # 追踪最高价（移动止损用）
        self._running = False
        self._lock = threading.Lock()

        # 回调函数
        self._alert_callbacks: List[Callable] = []
        self._snapshot_callbacks: List[Callable] = []

        # 通知器
        self.notifier: Optional[SignalNotifier] = None
        self.alert_manager: Optional[AlertManager] = None

    def set_notifier(self, notifier: SignalNotifier):
        """设置通知器"""
        self.notifier = notifier

    def set_alert_manager(self, alert_manager: AlertManager):
        """设置告警管理器"""
        self.alert_manager = alert_manager

    def add_alert_callback(self, callback: Callable[[PortfolioAlert], None]):
        """添加告警回调"""
        self._alert_callbacks.append(callback)

    def add_snapshot_callback(self, callback: Callable[[List[PositionSnapshot]], None]):
        """添加快照回调"""
        self._snapshot_callbacks.append(callback)

    def update_position(
        self,
        code: str,
        name: str,
        shares: int,
        avg_cost: float,
        current_price: float
    ):
        """更新持仓数据"""
        with self._lock:
            self.positions[code] = {
                'name': name,
                'shares': shares,
                'avg_cost': avg_cost,
                'current_price': current_price
            }

            # 更新价格历史
            if code not in self.price_history:
                self.price_history[code] = []
            self.price_history[code].append(current_price)
            if len(self.price_history[code]) > 100:
                self.price_history[code] = self.price_history[code][-100:]

            # 更新最高价（移动止损追踪）
            high = self._high_prices.get(code, current_price)
            if current_price > high:
                self._high_prices[code] = current_price

    def remove_position(self, code: str):
        """移除持仓"""
        with self._lock:
            if code in self.positions:
                del self.positions[code]
            if code in self._high_prices:
                del self._high_prices[code]

    def get_positions(self) -> Dict[str, Dict]:
        """获取所有持仓"""
        with self._lock:
            return self.positions.copy()

    def check_stops(self, total_assets: float) -> List[PortfolioAlert]:
        """检查止损/止盈"""
        alerts = []

        with self._lock:
            for code, pos in self.positions.items():
                current = pos['current_price']
                entry = pos['avg_cost']
                shares = pos['shares']

                if entry <= 0 or current <= 0:
                    continue

                pnl_pct = (current - entry) / entry
                pnl = (current - entry) * shares
                mv = current * shares
                weight = mv / total_assets if total_assets > 0 else 0

                # 止损检查
                if pnl_pct <= -self.stop_loss_pct:
                    alert = PortfolioAlert(
                        alert_type='stop_loss',
                        code=code,
                        message=f"{pos['name']}({code}) 触发止损: 现价¥{current:.2f} vs 成本¥{entry:.2f} ({pnl_pct:.1%}, ¥{pnl:.0f})",
                        severity='CRITICAL',
                        action_required=True,
                        timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    )
                    alerts.append(alert)

                # 止盈检查
                elif pnl_pct >= self.take_profit_pct:
                    alert = PortfolioAlert(
                        alert_type='take_profit',
                        code=code,
                        message=f"{pos['name']}({code}) 触发止盈: 现价¥{current:.2f} vs 成本¥{entry:.2f} ({pnl_pct:.1%}, ¥{pnl:.0f})",
                        severity='WARNING',
                        action_required=True,
                        timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    )
                    alerts.append(alert)

                # 移动止损检查（从高点回落5%）
                high = self._high_prices.get(code, current)
                if high > current:
                    trailing_pct = (high - current) / high
                    if trailing_pct >= 0.05:
                        alert = PortfolioAlert(
                            alert_type='trailing_stop',
                            code=code,
                            message=f"{pos['name']}({code}) 移动止损预警: 从高点¥{high:.2f}回落{trailing_pct:.1%}",
                            severity='WARNING',
                            action_required=False,
                            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        )
                        alerts.append(alert)

                # 仓位超限告警
                if weight > 0.30:
                    alert = PortfolioAlert(
                        alert_type='risk',
                        code=code,
                        message=f"{pos['name']}({code}) 仓位过重: {weight:.1%} (建议<30%)",
                        severity='WARNING',
                        action_required=False,
                        timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    )
                    alerts.append(alert)

        return alerts

    def get_snapshots(self, total_assets: float) -> List[PositionSnapshot]:
        """获取持仓快照"""
        snapshots = []

        with self._lock:
            for code, pos in self.positions.items():
                current = pos['current_price']
                entry = pos['avg_cost']
                shares = pos['shares']

                mv = current * shares
                pnl = (current - entry) * shares
                pnl_pct = (current - entry) / entry if entry > 0 else 0
                weight = mv / total_assets if total_assets > 0 else 0

                snapshots.append(PositionSnapshot(
                    code=code,
                    name=pos['name'],
                    shares=shares,
                    avg_cost=entry,
                    current_price=current,
                    market_value=mv,
                    unrealized_pnl=pnl,
                    unrealized_pnl_pct=pnl_pct,
                    weight=weight,
                    timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                ))

        # 按市值降序排列
        snapshots.sort(key=lambda x: x.market_value, reverse=True)
        return snapshots

    def process_alerts(self, alerts: List[PortfolioAlert]):
        """处理告警列表"""
        for alert in alerts:
            # 触发回调
            for callback in self._alert_callbacks:
                try:
                    callback(alert)
                except Exception:
                    pass

            # 发送通知
            if self.notifier:
                signal = NTSignal(
                    code=alert.code,
                    name=self.positions.get(alert.code, {}).get('name', alert.code),
                    signal_type='SELL' if alert.action_required else 'WARNING',
                    price=self.positions.get(alert.code, {}).get('current_price', 0),
                    strength=95 if alert.severity == 'CRITICAL' else 70,
                    reason=alert.message,
                    strategy='PositionMonitor'
                )
                level = NotificationLevel.CRITICAL if alert.severity == 'CRITICAL' else NotificationLevel.WARNING
                self.notifier.notify(signal, level)


# ============================================================
# 第二部分：统一交易网关 (Trading Gateway)
# ============================================================

class TradingGateway:
    """
    统一交易网关

    整合所有组件:
    - TradingExecutor (信号生成/聚合)
    - PositionMonitor (持仓监控)
    - SignalNotifier (信号推送)
    - AlertManager (告警管理)
    - ErrorHandler (错误处理)
    - BrokerAdapter (券商适配)

    支持模式:
    - PAPER: 模拟交易，所有操作记录但不真实成交
    - LIVE: 实盘交易，通过券商接口真实下单
    """

    def __init__(
        self,
        initial_cash: float = 100000.0,
        mode: TradingMode = TradingMode.PAPER,
        broker_type: str = "simulated",
        broker_config: Dict = None,
        config_path: str = None,
        min_confidence_threshold: float = 0.30
    ):
        self.initial_cash = initial_cash
        self.mode = mode
        self.broker_type = broker_type
        self.broker_config = broker_config or {}
        self.min_confidence_threshold = min_confidence_threshold

        # 组件初始化
        self._init_components()

        # 配置路径
        self.config_path = config_path or os.path.join(
            os.path.dirname(__file__),
            'gateway_config.json'
        )

        # 回调函数
        self._trade_callbacks: List[Callable] = []
        self._signal_callbacks: List[Callable] = []

        # 运行状态
        self._running = False
        self._monitor_thread: threading.Thread = None

        # 错误处理器
        self.error_handler = ErrorHandler(max_retries=3)

    def _init_components(self):
        """初始化所有组件"""

        # 券商适配器
        if self.mode == TradingMode.LIVE:
            self.broker = create_broker(self.broker_type, **self.broker_config)
            self.broker_adapter = BrokerAdapter(self.broker)
        else:
            self.broker = SimulatedBroker()
            self.broker.set_cash(self.initial_cash)
            self.broker_adapter = BrokerAdapter(self.broker)

        # 交易执行器
        self.executor = TradingExecutor(
            initial_cash=self.initial_cash,
            mode=self.mode,
            min_confidence_threshold=self.min_confidence_threshold
        )

        # 信号通知器
        self.notification_config = NotificationConfig.from_file(
            os.path.join(os.path.dirname(__file__), 'notification_config.json')
        )
        self.notifier = SignalNotifier(self.notification_config)

        # 告警管理器
        self.alert_manager = AlertManager(self.notifier)

        # 持仓监控器
        self.position_monitor = PositionMonitor(
            stop_loss_pct=0.07,
            take_profit_pct=0.15
        )
        self.position_monitor.set_notifier(self.notifier)
        self.position_monitor.set_alert_manager(self.alert_manager)

        # 交易日志
        self.journal = TradingJournal()

        # 行情监控器
        self.quote_monitor = RealTimeQuoteMonitor(update_interval=3.0)

        # 持仓同步锁
        self._positions_synced = False

    # ========== 持仓同步 ==========

    def sync_positions(self, prices: Dict[str, float]):
        """同步持仓到监控器"""
        positions = self.broker.get_positions() if self.mode == TradingMode.LIVE else []

        # 清空现有持仓
        for code in list(self.position_monitor.positions.keys()):
            self.position_monitor.remove_position(code)

        # 添加当前持仓
        for pos in positions:
            self.position_monitor.update_position(
                code=pos.code,
                name=pos.name,
                shares=pos.shares,
                avg_cost=pos.avg_cost,
                current_price=prices.get(pos.code, pos.last_price)
            )

        self._positions_synced = True

    # ========== 交易执行 ==========

    def execute_signal(
        self,
        signal: TradingSignal,
        dry_run: bool = None
    ) -> Tuple[bool, str, TradeExecution]:
        """
        执行单个交易信号

        Args:
            signal: 交易信号
            dry_run: 是否模拟执行（None=根据模式自动决定）

        Returns:
            (success, message, execution)
        """
        if dry_run is None:
            dry_run = (self.mode == TradingMode.PAPER)

        try:
            # 发送预处理通知
            if self.notification_config.enable_dingtalk and self.notification_config.dingtalk_webhook:
                self._send_signal_notification(signal)

            # 执行交易
            if signal.signal_type == 'BUY':
                # 检查资金
                cost = signal.price * signal.quantity
                account = self.broker.get_account_info()
                if cost > account.cash and not dry_run:
                    return False, f"资金不足: 需要¥{cost:,.0f}, 可用¥{account.cash:,.0f}", None

                # 下单
                result = self.broker.place_order(
                    code=signal.code,
                    side='buy',
                    price=signal.price,
                    shares=signal.quantity
                )

            elif signal.signal_type == 'SELL':
                # 获取持仓
                positions = self.broker.get_positions()
                pos = next((p for p in positions if p.code == signal.code), None)

                if not pos:
                    return False, f"无持仓可卖: {signal.code}", None

                # 下单
                result = self.broker.place_order(
                    code=signal.code,
                    side='sell',
                    price=signal.price,
                    shares=min(signal.quantity, pos.available_shares)
                )
            else:
                return False, f"未知信号类型: {signal.signal_type}", None

            # 构建执行记录
            execution = TradeExecution(
                order_id=result.get('order_id', 'N/A'),
                timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                code=signal.code,
                name=signal.name,
                signal_type=signal.signal_type,
                price=signal.price,
                quantity=signal.quantity,
                amount=signal.price * signal.quantity,
                commission=0.0,
                status='dry_run' if dry_run else result.get('message', 'submitted'),
                signal_confidence=signal.confidence,
                execution_time_ms=0.0
            )

            # 记录交易
            if not dry_run:
                self.journal.log_trade(execution)

            # 触发回调
            for callback in self._trade_callbacks:
                try:
                    callback(signal, execution)
                except Exception:
                    pass

            success = result.get('success', False)
            return success, result.get('message', ''), execution

        except Exception as e:
            error_msg = f"执行失败: {str(e)}"
            self.error_handler.handle_error(e, context={'signal': signal.to_dict()})
            return False, error_msg, None

    def execute_signals(
        self,
        signals: List[TradingSignal],
        dry_run: bool = None
    ) -> List[TradeExecution]:
        """批量执行信号"""
        executions = []

        for signal in signals:
            success, msg, execution = self.execute_signal(signal, dry_run)
            if execution:
                executions.append(execution)

            # 避免过度交易
            if success and not dry_run:
                time.sleep(0.5)

        return executions

    def _send_signal_notification(self, signal: TradingSignal):
        """发送信号通知"""
        ntsignal = NTSignal(
            code=signal.code,
            name=signal.name,
            signal_type=signal.signal_type,
            price=signal.price,
            strength=signal.confidence,
            reason=signal.reason,
            strategy=signal.source,
            target_price=signal.target_price
        )
        self.notifier.notify(ntsignal, NotificationLevel.INFO)

    # ========== 持仓监控 ==========

    def update_prices(self, prices: Dict[str, float]):
        """更新持仓价格并检查告警"""
        # 更新监控器价格
        for code, price in prices.items():
            if code in self.position_monitor.positions:
                pos = self.position_monitor.positions[code]
                self.position_monitor.update_position(
                    code=code,
                    name=pos['name'],
                    shares=pos['shares'],
                    avg_cost=pos['avg_cost'],
                    current_price=price
                )

        # 更新行情监控器
        for code, price in prices.items():
            self.quote_monitor.update_quote(code, {
                'name': code,
                'current': price,
                'timestamp': datetime.now().strftime('%H:%M:%S')
            })

        # 获取总资产
        account = self.broker.get_account_info()
        total_assets = account.total_assets

        # 检查止损/止盈
        alerts = self.position_monitor.check_stops(total_assets)

        # 处理告警
        if alerts:
            self.position_monitor.process_alerts(alerts)

        # 快照持仓
        if self._should_snapshot():
            snapshots = self.position_monitor.get_snapshots(total_assets)
            for callback in self.position_monitor._snapshot_callbacks:
                try:
                    callback(snapshots)
                except Exception:
                    pass

    def _should_snapshot(self) -> bool:
        """判断是否应该快照（每小时或持仓变化时）"""
        now = datetime.now()
        # 每小时快照
        if now.minute == 0:
            return True
        return False

    # ========== 扫描与执行完整周期 ==========

    def scan_and_execute(
        self,
        codes: List[str],
        strategies: List = None,
        dry_run: bool = None,
        min_confidence: float = 50.0
    ) -> Dict:
        """
        完整交易周期：扫描 -> 信号生成 -> 聚合 -> 执行

        Args:
            codes: 股票代码列表
            strategies: 策略列表
            dry_run: 是否模拟执行
            min_confidence: 最小置信度

        Returns:
            执行结果字典
        """
        if dry_run is None:
            dry_run = (self.mode == TradingMode.PAPER)

        print(f"\n{'='*60}")
        print(f"[{datetime.now().strftime('%H:%M:%S')}] 交易周期开始 (模式: {'模拟' if dry_run else '实盘'})")
        print(f"{'='*60}")

        # Step 1: 获取实时价格
        from data.akshare_data import fetch_realtime_quotes
        prices = fetch_realtime_quotes(codes)
        self.update_prices(prices)

        # Step 2: 扫描信号
        signals = self.executor.scan_opportunities(
            codes=codes,
            strategies=strategies,
            min_confidence=min_confidence
        )

        print(f"\n生成 {len(signals)} 个信号")

        # Step 2.5: 置信度分布统计
        if signals:
            confidences = [s.confidence for s in signals]
            buy_confs = [s.confidence for s in signals if s.signal_type == 'BUY']
            sell_confs = [s.confidence for s in signals if s.signal_type == 'SELL']
            print(f"  置信度分布: 全部=[min={min(confidences):.1f}, max={max(confidences):.1f}, avg={sum(confidences)/len(confidences):.1f}]")
            if buy_confs:
                print(f"    买入: n={len(buy_confs)}, avg={sum(buy_confs)/len(buy_confs):.1f}")
            if sell_confs:
                print(f"    卖出: n={len(sell_confs)}, avg={sum(sell_confs)/len(sell_confs):.1f}")
            print(f"  置信度阈值: {self.min_confidence_threshold:.1%} (低于此值不建仓)")

        # Step 3: 过滤已有持仓的卖出信号
        positions = self.broker.get_positions()
        position_codes = {p.code for p in positions}
        filtered_signals = []
        for sig in signals:
            if sig.signal_type == 'BUY' or sig.code in position_codes:
                filtered_signals.append(sig)

        # Step 4: 执行信号
        executions = self.execute_signals(filtered_signals, dry_run=dry_run)

        # Step 5: 同步持仓
        self.sync_positions(prices)

        # Step 6: 返回结果
        account = self.broker.get_account_info()

        return {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'mode': 'PAPER' if dry_run else 'LIVE',
            'signals_generated': len(signals),
            'signals_filtered': len(filtered_signals),
            'executions': [e.__dict__ for e in executions],
            'account': {
                'cash': account.cash,
                'total_assets': account.total_assets,
                'total_pnl': account.total_pnl,
                'positions_count': len(positions)
            }
        }

    # ========== 账户状态 ==========

    def get_status(self) -> Dict:
        """获取账户状态"""
        account = self.broker.get_account_info()
        prices = {p.code: p.last_price for p in self.broker.get_positions()}

        return {
            'mode': self.mode.value,
            'broker': self.broker_type,
            'connected': self.broker.connected,
            'account': {
                'cash': account.cash,
                'frozen_cash': account.frozen_cash,
                'market_value': account.market_value,
                'total_assets': account.total_assets,
                'total_pnl': account.total_pnl,
                'total_pnl_pct': account.total_pnl_pct,
                'status': account.status
            },
            'positions': [
                {
                    'code': p.code,
                    'name': p.name,
                    'shares': p.shares,
                    'avg_cost': p.avg_cost,
                    'current_price': prices.get(p.code, p.last_price),
                    'market_value': p.market_value,
                    'unrealized_pnl': p.unrealized_pnl,
                    'unrealized_pnl_pct': p.unrealized_pnl_pct
                }
                for p in self.broker.get_positions()
            ],
            'positions_count': len(self.broker.get_positions()),
            'snapshots': self.position_monitor.get_snapshots(account.total_assets),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

    # ========== 事件回调 ==========

    def add_trade_callback(self, callback: Callable):
        """添加交易回调"""
        self._trade_callbacks.append(callback)

    def add_signal_callback(self, callback: Callable):
        """添加信号回调"""
        self._signal_callbacks.append(callback)

    # ========== 模式切换 ==========

    def switch_mode(self, new_mode: TradingMode):
        """切换交易模式"""
        if new_mode == self.mode:
            return

        print(f"切换交易模式: {self.mode.value} -> {new_mode.value}")
        self.mode = new_mode

        # 重新初始化组件
        self._init_components()

    # ========== 配置保存/加载 ==========

    def save_config(self):
        """保存配置"""
        config = {
            'initial_cash': self.initial_cash,
            'mode': self.mode.value,
            'broker_type': self.broker_type,
            'broker_config': self.broker_config,
            'notification_config': self.notification_config.__dict__
        }

        try:
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
            print(f"配置已保存: {self.config_path}")
        except Exception as e:
            print(f"保存配置失败: {e}")

    def load_config(self, path: str = None) -> bool:
        """加载配置"""
        path = path or self.config_path
        if not os.path.exists(path):
            return False

        try:
            with open(path, 'r', encoding='utf-8') as f:
                config = json.load(f)

            self.initial_cash = config.get('initial_cash', self.initial_cash)
            self.mode = TradingMode(config.get('mode', 'paper'))
            self.broker_type = config.get('broker_type', 'simulated')
            self.broker_config = config.get('broker_config', {})

            return True
        except Exception as e:
            print(f"加载配置失败: {e}")
            return False


# ============================================================
# 第三部分：配置文件
# ============================================================

def create_default_notification_config() -> NotificationConfig:
    """创建默认通知配置"""
    return NotificationConfig(
        enable_desktop=True,
        enable_sound=False,
        enable_dingtalk=False,
        enable_feishu=False,
        enable_email=False,
        min_strength=50.0,
        enable_dedup=True,
        dedup_window=300
    )


def create_default_gateway_config() -> Dict:
    """创建默认网关配置"""
    return {
        'initial_cash': 100000.0,
        'mode': 'paper',
        'broker_type': 'simulated',
        'broker_config': {},
        'notification_config': {
            'enable_desktop': True,
            'enable_sound': False,
            'enable_dingtalk': False,
            'dingtalk_webhook': '',
            'dingtalk_secret': '',
            'enable_feishu': False,
            'feishu_webhook': '',
            'enable_email': False,
            'email_config': {},
            'enable_webhook': False,
            'webhook_url': '',
            'min_strength': 50.0,
            'enable_dedup': True,
            'dedup_window': 300
        },
        'position_monitor': {
            'stop_loss_pct': 0.07,
            'take_profit_pct': 0.15,
            'update_interval': 5.0
        }
    }


# ============================================================
# Demo
# ============================================================

def demo():
    """演示函数"""
    print("=" * 70)
    print("Signal Portfolio Integrator Demo")
    print("=" * 70)

    # 创建交易网关
    gateway = TradingGateway(
        initial_cash=100000,
        mode=TradingMode.PAPER
    )

    # 测试股票
    codes = ['600519', '000858', '601318', '000333', '600036']

    # 运行交易周期
    result = gateway.scan_and_execute(
        codes=codes,
        min_confidence=40.0
    )

    print(f"\n执行结果:")
    print(f"  模式: {result['mode']}")
    print(f"  生成信号: {result['signals_generated']}")
    print(f"  执行交易: {len(result['executions'])}")
    print(f"  总资产: ¥{result['account']['total_assets']:,.2f}")

    # 获取状态
    status = gateway.get_status()
    print(f"\n持仓状态:")
    for pos in status['positions']:
        print(f"  {pos['code']} {pos['name']}: {pos['shares']}股, "
              f"均价¥{pos['avg_cost']:.2f}, 现价¥{pos['current_price']:.2f}, "
              f"盈亏¥{pos['unrealized_pnl']:+.2f}")


if __name__ == '__main__':
    demo()
