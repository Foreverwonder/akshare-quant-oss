"""
增强版风控日志记录模块
支持更详细的风险指标和实时监控
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from enum import Enum
import json
import os
import numpy as np
import sqlite3
from collections import defaultdict
from contextlib import contextmanager
import threading
import time


class LogLevel(Enum):
    """日志级别"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class RiskEventType(Enum):
    """风险事件类型"""
    POSITION_LIMIT = "position_limit"
    DRAWOWN_LIMIT = "drawdown_limit"
    SINGLE_POSITION_LIMIT = "single_position"
    CASH_SHORTAGE = "cash_shortage"
    LEVERAGE_LIMIT = "leverage_limit"
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    ACCOUNT_LOCKED = "account_locked"
    TRADING_BAN = "trading_ban"
    VOLATILITY_SPIKE = "volatility_spike"
    CORRELATION_BREAK = "correlation_break"
    DRAWDOWN_WARNING = "drawdown_warning"


@dataclass
class RiskEvent:
    """风险事件"""
    event_id: str
    event_type: str
    level: str
    message: str
    timestamp: str
    details: Dict = field(default_factory=dict)
    resolved: bool = False
    resolve_time: str = None
    resolve_action: str = ""


@dataclass
class TradeLog:
    """交易日志"""
    log_id: str
    timestamp: str
    action: str
    code: str
    name: str
    price: float
    shares: int
    amount: float
    commission: float
    balance_before: float
    balance_after: float
    strategy: str
    order_id: str
    notes: str = ""


@dataclass
class PositionSnapshot:
    """持仓快照"""
    snapshot_id: str
    timestamp: str
    code: str
    name: str
    shares: int
    avg_cost: float
    current_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    position_pct: float


@dataclass
class CapitalSnapshot:
    """资金快照"""
    snapshot_id: str
    timestamp: str
    cash: float
    frozen_cash: float
    market_value: float
    total_assets: float
    total_pnl: float
    total_pnl_pct: float
    peak_assets: float
    drawdown: float
    position_pct: float


@dataclass
class RiskMetricsSnapshot:
    """风险指标快照"""
    snapshot_id: str
    timestamp: str
    var_95: float
    var_99: float
    cvar_95: float
    max_consecutive_loss: int
    win_loss_ratio: float
    profit_factor: float
    beta: float
    alpha: float
    tracking_error: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    volatility: float


@dataclass
class StrategyPerformance:
    """策略性能快照"""
    strategy_id: str
    strategy_name: str
    timestamp: str
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    max_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    total_return: float
    period_return: float


class EnhancedRiskControlLogger:
    """
    增强版风控日志记录器

    新增功能:
    - 风险指标快照
    - 策略性能跟踪
    - 实时风险监控
    - 风险预警历史
    - 相关性分析
    - VaR/CVaR计算
    """

    def __init__(self, db_path: str = None):
        if db_path is None:
            db_path = os.path.join(
                os.path.dirname(__file__),
                'logs',
                f'enhanced_risk_{datetime.now().strftime("%Y%m%d")}.db'
            )

        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        self._init_database()
        self._event_counter = 0
        self._trade_counter = 0
        self._snapshot_counter = 0
        self._strategy_counter = 0
        self._lock = threading.Lock()

    def _init_database(self):
        """初始化数据库"""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # 原有表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS trade_logs (
                    log_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    action TEXT NOT NULL,
                    code TEXT,
                    name TEXT,
                    price REAL,
                    shares INTEGER,
                    amount REAL,
                    commission REAL,
                    balance_before REAL,
                    balance_after REAL,
                    strategy TEXT,
                    order_id TEXT,
                    notes TEXT
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS position_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    code TEXT NOT NULL,
                    name TEXT,
                    shares INTEGER,
                    avg_cost REAL,
                    current_price REAL,
                    market_value REAL,
                    unrealized_pnl REAL,
                    unrealized_pnl_pct REAL,
                    position_pct REAL
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS capital_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    cash REAL,
                    frozen_cash REAL,
                    market_value REAL,
                    total_assets REAL,
                    total_pnl REAL,
                    total_pnl_pct REAL,
                    peak_assets REAL,
                    drawdown REAL,
                    position_pct REAL
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS risk_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    level TEXT NOT NULL,
                    message TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    details TEXT,
                    resolved INTEGER DEFAULT 0,
                    resolve_time TEXT,
                    resolve_action TEXT
                )
            ''')

            # 新增：风险指标快照表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS risk_metrics_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    var_95 REAL,
                    var_99 REAL,
                    cvar_95 REAL,
                    max_consecutive_loss INTEGER,
                    win_loss_ratio REAL,
                    profit_factor REAL,
                    beta REAL,
                    alpha REAL,
                    tracking_error REAL,
                    sharpe_ratio REAL,
                    sortino_ratio REAL,
                    calmar_ratio REAL,
                    volatility REAL
                )
            ''')

            # 新增：策略性能表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS strategy_performance (
                    record_id TEXT PRIMARY KEY,
                    strategy_id TEXT NOT NULL,
                    strategy_name TEXT,
                    timestamp TEXT NOT NULL,
                    total_trades INTEGER,
                    winning_trades INTEGER,
                    losing_trades INTEGER,
                    win_rate REAL,
                    avg_win REAL,
                    avg_loss REAL,
                    profit_factor REAL,
                    max_drawdown REAL,
                    sharpe_ratio REAL,
                    sortino_ratio REAL,
                    calmar_ratio REAL,
                    total_return REAL,
                    period_return REAL
                )
            ''')

            # 新增：实时监控日志
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS monitoring_logs (
                    log_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    metric_type TEXT NOT NULL,
                    metric_name TEXT,
                    value REAL,
                    threshold REAL,
                    status TEXT,
                    details TEXT
                )
            ''')

            # 索引
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_trade_timestamp ON trade_logs(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_trade_code ON trade_logs(code)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_snapshot_timestamp ON position_snapshots(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_event_timestamp ON risk_events(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_risk_metrics_timestamp ON risk_metrics_snapshots(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_strategy_timestamp ON strategy_performance(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_monitoring_timestamp ON monitoring_logs(timestamp)')

            conn.commit()

    @contextmanager
    def _get_connection(self):
        """获取数据库连接"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _generate_id(self, prefix: str) -> str:
        """生成ID"""
        now = datetime.now()
        with self._lock:
            if prefix == 'EVT':
                self._event_counter += 1
                return f"EVT{now.strftime('%Y%m%d%H%M%S')}{self._event_counter:03d}"
            elif prefix == 'TRD':
                self._trade_counter += 1
                return f"TRD{now.strftime('%Y%m%d%H%M%S')}{self._trade_counter:03d}"
            elif prefix == 'SNP':
                self._snapshot_counter += 1
                return f"SNP{now.strftime('%Y%m%d%H%M%S')}{self._snapshot_counter:03d}"
            elif prefix == 'STP':
                self._strategy_counter += 1
                return f"STP{now.strftime('%Y%m%d%H%M%S')}{self._strategy_counter:03d}"
            elif prefix == 'MON':
                self._snapshot_counter += 1
                return f"MON{now.strftime('%Y%m%d%H%M%S')}{self._snapshot_counter:03d}"
        return f"{prefix}{now.strftime('%Y%m%d%H%M%S')}"

    # ========== 交易日志 ==========

    def log_trade(self, action: str, code: str, name: str, price: float,
                  shares: int, amount: float, commission: float,
                  balance_before: float, balance_after: float,
                  strategy: str = "", order_id: str = "", notes: str = "") -> str:
        """记录交易"""
        log = TradeLog(
            log_id=self._generate_id('TRD'),
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            action=action, code=code, name=name, price=price, shares=shares,
            amount=amount, commission=commission, balance_before=balance_before,
            balance_after=balance_after, strategy=strategy, order_id=order_id, notes=notes
        )

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO trade_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                log.log_id, log.timestamp, log.action, log.code, log.name,
                log.price, log.shares, log.amount, log.commission,
                log.balance_before, log.balance_after, log.strategy,
                log.order_id, log.notes
            ))
            conn.commit()

        return log.log_id

    # ========== 持仓快照 ==========

    def snapshot_position(self, code: str, name: str, shares: int,
                         avg_cost: float, current_price: float,
                         market_value: float, unrealized_pnl: float,
                         unrealized_pnl_pct: float, position_pct: float) -> str:
        """记录持仓快照"""
        snapshot = PositionSnapshot(
            snapshot_id=self._generate_id('SNP'),
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            code=code, name=name, shares=shares, avg_cost=avg_cost,
            current_price=current_price, market_value=market_value,
            unrealized_pnl=unrealized_pnl, unrealized_pnl_pct=unrealized_pnl_pct,
            position_pct=position_pct
        )

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO position_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                snapshot.snapshot_id, snapshot.timestamp, snapshot.code,
                snapshot.name, snapshot.shares, snapshot.avg_cost,
                snapshot.current_price, snapshot.market_value,
                snapshot.unrealized_pnl, snapshot.unrealized_pnl_pct,
                snapshot.position_pct
            ))
            conn.commit()

        return snapshot.snapshot_id

    # ========== 资金快照 ==========

    def snapshot_capital(self, capital_manager, prices: Dict[str, float]) -> str:
        """记录资金快照"""
        balance = capital_manager.get_account_balance(prices)
        position_pct = capital_manager.get_total_position_pct(prices)
        total_assets = balance.total_assets
        peak = capital_manager.peak_assets
        drawdown = (peak - total_assets) / peak if peak > 0 else 0

        snapshot = CapitalSnapshot(
            snapshot_id=self._generate_id('SNP'),
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            cash=balance.cash, frozen_cash=balance.frozen_cash,
            market_value=balance.market_value, total_assets=total_assets,
            total_pnl=balance.total_pnl, total_pnl_pct=balance.total_pnl_pct,
            peak_assets=peak, drawdown=drawdown, position_pct=position_pct
        )

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO capital_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                snapshot.snapshot_id, snapshot.timestamp, snapshot.cash,
                snapshot.frozen_cash, snapshot.market_value, snapshot.total_assets,
                snapshot.total_pnl, snapshot.total_pnl_pct, snapshot.peak_assets,
                snapshot.drawdown, snapshot.position_pct
            ))
            conn.commit()

        return snapshot.snapshot_id

    # ========== 风险指标快照 ==========

    def snapshot_risk_metrics(self, risk_metrics: RiskMetricsSnapshot) -> str:
        """记录风险指标快照"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO risk_metrics_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                risk_metrics.snapshot_id, risk_metrics.timestamp,
                risk_metrics.var_95, risk_metrics.var_99, risk_metrics.cvar_95,
                risk_metrics.max_consecutive_loss, risk_metrics.win_loss_ratio,
                risk_metrics.profit_factor, risk_metrics.beta, risk_metrics.alpha,
                risk_metrics.tracking_error, risk_metrics.sharpe_ratio,
                risk_metrics.sortino_ratio, risk_metrics.calmar_ratio,
                risk_metrics.volatility
            ))
            conn.commit()

        return risk_metrics.snapshot_id

    # ========== 策略性能记录 ==========

    def record_strategy_performance(self, performance: StrategyPerformance) -> str:
        """记录策略性能"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO strategy_performance VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                self._generate_id('STP'),
                performance.strategy_id, performance.strategy_name,
                performance.timestamp, performance.total_trades,
                performance.winning_trades, performance.losing_trades,
                performance.win_rate, performance.avg_win, performance.avg_loss,
                performance.profit_factor, performance.max_drawdown,
                performance.sharpe_ratio, performance.sortino_ratio,
                performance.calmar_ratio, performance.total_return,
                performance.period_return
            ))
            conn.commit()

        return performance.strategy_id

    # ========== 实时监控日志 ==========

    def log_monitoring_event(
        self,
        metric_type: str,
        metric_name: str,
        value: float,
        threshold: float,
        status: str,
        details: Dict = None
    ) -> str:
        """记录监控事件"""
        log_id = self._generate_id('MON')

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO monitoring_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                log_id,
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                metric_type, metric_name, value, threshold, status,
                json.dumps(details or {})
            ))
            conn.commit()

        return log_id

    # ========== 风险事件 ==========

    def log_risk_event(self, event_type: str, level: str, message: str,
                       details: Dict = None) -> str:
        """记录风险事件"""
        event = RiskEvent(
            event_id=self._generate_id('EVT'),
            event_type=event_type,
            level=level,
            message=message,
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            details=details or {}
        )

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO risk_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                event.event_id, event.event_type, event.level,
                event.message, event.timestamp, json.dumps(event.details),
                0, None, ""
            ))
            conn.commit()

        return event.event_id

    # ========== 统计查询 ==========

    def get_risk_metrics_history(self, days: int = 30) -> List[Dict]:
        """获取风险指标历史"""
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM risk_metrics_snapshots
                WHERE timestamp >= ?
                ORDER BY timestamp
            ''', (start_date,))
            return [dict(row) for row in cursor.fetchall()]

    def get_strategy_performance_history(
        self,
        strategy_id: str = None,
        days: int = 30
    ) -> List[Dict]:
        """获取策略性能历史"""
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')

        query = "SELECT * FROM strategy_performance WHERE timestamp >= ?"
        params = [start_date]

        if strategy_id:
            query += " AND strategy_id = ?"
            params.append(strategy_id)

        query += " ORDER BY timestamp"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    def get_monitoring_events(
        self,
        metric_type: str = None,
        status: str = None,
        hours: int = 24
    ) -> List[Dict]:
        """获取监控事件"""
        start_time = (datetime.now() - timedelta(hours=hours)).strftime('%Y-%m-%d %H:%M:%S')

        query = "SELECT * FROM monitoring_logs WHERE timestamp >= ?"
        params = [start_time]

        if metric_type:
            query += " AND metric_type = ?"
            params.append(metric_type)

        if status:
            query += " AND status = ?"
            params.append(status)

        query += " ORDER BY timestamp DESC"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            events = []
            for row in rows:
                evt = dict(row)
                evt['details'] = json.loads(evt.get('details', '{}'))
                events.append(evt)
            return events

    def get_capital_analysis(self, days: int = 30) -> Dict:
        """获取资金分析"""
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM capital_snapshots
                WHERE timestamp >= ?
                ORDER BY timestamp
            ''', (start_date,))
            rows = cursor.fetchall()

        if not rows:
            return {}

        snapshots = [dict(row) for row in rows]
        total_assets = [s['total_assets'] for s in snapshots]
        drawdowns = [s['drawdown'] for s in snapshots]
        pnls = [s['total_pnl'] for s in snapshots]

        if len(snapshots) > 1:
            assets = np.array(total_assets, dtype=float)
            returns = (assets[1:] - assets[:-1]) / assets[:-1]
            avg_return = float(np.mean(returns)) if len(returns) > 0 else 0.0
            std_return = float(np.std(returns)) if len(returns) > 0 else 0.0
        else:
            avg_return = 0.0
            std_return = 0.0

        return {
            'days': days,
            'initial_assets': total_assets[0] if total_assets else 0,
            'final_assets': total_assets[-1] if total_assets else 0,
            'max_assets': max(total_assets) if total_assets else 0,
            'min_assets': min(total_assets) if total_assets else 0,
            'max_drawdown': max(drawdowns) if drawdowns else 0,
            'avg_drawdown': sum(drawdowns) / len(drawdowns) if drawdowns else 0,
            'total_pnl': pnls[-1] if pnls else 0,
            'max_pnl': max(pnls) if pnls else 0,
            'min_pnl': min(pnls) if pnls else 0,
            'avg_return': avg_return,
            'std_return': std_return,
            'sharpe_ratio': avg_return / std_return if std_return > 0 else 0,
            'snapshots': snapshots
        }

    def get_risk_summary(self, days: int = 30) -> Dict:
        """获取风险汇总"""
        risk_metrics = self.get_risk_metrics_history(days)
        events = self.get_risk_events(days=days)
        monitoring = self.get_monitoring_events(hours=days * 24)

        # 计算风险评分
        risk_score = 0
        if risk_metrics:
            latest = risk_metrics[-1]
            if latest.get('var_95', 0) > 0.05:
                risk_score += 25
            if latest.get('var_99', 0) > 0.10:
                risk_score += 25
            if latest.get('max_consecutive_loss', 0) > 3:
                risk_score += 20

        # 未解决的风险事件
        unresolved_events = [e for e in events if not e.get('resolved')]

        return {
            'risk_score': min(risk_score, 100),
            'risk_level': 'HIGH' if risk_score > 50 else ('MEDIUM' if risk_score > 25 else 'LOW'),
            'total_events': len(events),
            'unresolved_events': len(unresolved_events),
            'var_95': risk_metrics[-1].get('var_95', 0) if risk_metrics else 0,
            'var_99': risk_metrics[-1].get('var_99', 0) if risk_metrics else 0,
            'cvar_95': risk_metrics[-1].get('cvar_95', 0) if risk_metrics else 0,
            'monitoring_alerts': len([m for m in monitoring if m.get('status') == 'ALERT']),
            'latest_update': risk_metrics[-1].get('timestamp') if risk_metrics else None
        }

    def export_full_report(self, export_path: str) -> str:
        """导出完整报告"""
        os.makedirs(os.path.dirname(export_path), exist_ok=True)

        report = {
            'export_time': datetime.now().isoformat(),
            'risk_summary': self.get_risk_summary(),
            'capital_analysis': self.get_capital_analysis(),
            'trade_statistics': self.get_trade_statistics(),
            'risk_events': self.get_risk_events(limit=1000),
            'monitoring_events': self.get_monitoring_events(hours=168)
        }

        with open(export_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        return export_path


class RealTimeRiskMonitor:
    """
    实时风险监控器

    持续监控账户风险状态，触发预警并记录
    """

    def __init__(self, logger: EnhancedRiskControlLogger = None):
        self.logger = logger or EnhancedRiskControlLogger()
        self.alert_thresholds = {
            'max_drawdown': 0.15,
            'max_position': 0.85,
            'max_single_position': 0.25,
            'max_daily_loss': 0.05,
            'min_cash_ratio': 0.05,
            'var_95_limit': 0.05,
            'var_99_limit': 0.10
        }
        self.running = False
        self._monitor_thread = None

    def check_all_risks(
        self,
        capital_manager,
        prices: Dict[str, float],
        trade_history: List[Dict] = None
    ) -> List[RiskEvent]:
        """检查所有风险指标"""
        events = []
        balance = capital_manager.get_account_balance(prices)
        positions = capital_manager.get_positions(prices)
        total_assets = balance.total_assets
        peak = capital_manager.peak_assets

        # 回撤检查
        if peak > 0:
            drawdown = (peak - total_assets) / peak
            self.logger.log_monitoring_event(
                'DRAWDOWN', 'current_drawdown', drawdown,
                self.alert_thresholds['max_drawdown'],
                'ALERT' if drawdown > self.alert_thresholds['max_drawdown'] else 'OK'
            )

            if drawdown > self.alert_thresholds['max_drawdown']:
                event_id = self.logger.log_risk_event(
                    event_type=RiskEventType.DRAWOWN_LIMIT.value,
                    level=LogLevel.CRITICAL.value,
                    message=f"回撤超限: {drawdown:.1%} > {self.alert_thresholds['max_drawdown']:.1%}",
                    details={'drawdown': drawdown, 'threshold': self.alert_thresholds['max_drawdown']}
                )
                events.append(event_id)

        # 仓位检查
        position_pct = capital_manager.get_total_position_pct(prices)
        if position_pct > self.alert_thresholds['max_position']:
            event_id = self.logger.log_risk_event(
                event_type=RiskEventType.POSITION_LIMIT.value,
                level=LogLevel.WARNING.value,
                message=f"仓位超限: {position_pct:.1%} > {self.alert_thresholds['max_position']:.1%}",
                details={'position_pct': position_pct, 'threshold': self.alert_thresholds['max_position']}
            )
            events.append(event_id)

        # 单只仓位检查
        for pos in positions:
            if pos.position_pct > self.alert_thresholds['max_single_position']:
                event_id = self.logger.log_risk_event(
                    event_type=RiskEventType.SINGLE_POSITION_LIMIT.value,
                    level=LogLevel.WARNING.value,
                    message=f"单只仓位超限: {pos.code} {pos.position_pct:.1%} > {self.alert_thresholds['max_single_position']:.1%}",
                    details={'code': pos.code, 'position_pct': pos.position_pct}
                )
                events.append(event_id)

        # 现金比例检查
        cash_ratio = balance.cash / total_assets if total_assets > 0 else 0
        if cash_ratio < self.alert_thresholds['min_cash_ratio']:
            event_id = self.logger.log_risk_event(
                event_type=RiskEventType.CASH_SHORTAGE.value,
                level=LogLevel.WARNING.value,
                message=f"现金比例过低: {cash_ratio:.1%} < {self.alert_thresholds['min_cash_ratio']:.1%}",
                details={'cash_ratio': cash_ratio}
            )
            events.append(event_id)

        return events

    def start_monitoring(self, capital_manager, get_prices_func: Callable, interval: int = 60):
        """启动实时监控"""
        self.running = True

        def monitor_loop():
            while self.running:
                try:
                    prices = get_prices_func()
                    self.check_all_risks(capital_manager, prices)
                except Exception as e:
                    print(f"[RiskMonitor] Error: {e}")

                time.sleep(interval)

        self._monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
        self._monitor_thread.start()

    def stop_monitoring(self):
        """停止监控"""
        self.running = False


def demo():
    """演示函数"""
    print("=" * 60)
    print("Enhanced Risk Control Logger Demo")
    print("=" * 60)

    from live_trading import LiveCapitalManager

    # 创建增强版日志记录器
    logger = EnhancedRiskControlLogger()

    # 创建资金管理器
    cm = LiveCapitalManager(initial_cash=100000)
    cm.execute_buy('600519', '贵州茅台', 1800, 100)

    print(f"\n[Initial] Capital: ¥{cm.cash:,.2f}")

    # 记录交易
    print(f"\n[Log Trade]")
    log_id = logger.log_trade(
        action='BUY', code='600519', name='贵州茅台',
        price=1800, shares=100, amount=180000, commission=54.3,
        balance_before=100000, balance_after=99946,
        strategy='MACD', order_id='ORD001'
    )
    print(f"  Log ID: {log_id}")

    # 记录资金快照
    print(f"\n[Capital Snapshot]")
    snapshot_id = logger.snapshot_capital(cm, {'600519': 1850})
    print(f"  Snapshot ID: {snapshot_id}")

    # 记录风险事件
    print(f"\n[Risk Events]")
    evt_id = logger.log_risk_event(
        event_type=RiskEventType.DRAWOWN_LIMIT.value,
        level=LogLevel.WARNING.value,
        message="回撤达到12%，接近阈值15%",
        details={'drawdown': 0.12, 'threshold': 0.15}
    )
    print(f"  Event ID: {evt_id}")

    # 记录监控事件
    print(f"\n[Monitoring Events]")
    mon_id = logger.log_monitoring_event(
        metric_type='DRAWDOWN',
        metric_name='current_drawdown',
        value=0.12,
        threshold=0.15,
        status='ALERT',
        details={'peak_assets': 100000, 'current_assets': 88000}
    )
    print(f"  Monitor ID: {mon_id}")

    # 获取风险汇总
    print(f"\n[Risk Summary]")
    summary = logger.get_risk_summary()
    print(f"  Risk Level: {summary['risk_level']}")
    print(f"  Risk Score: {summary['risk_score']}")
    print(f"  Unresolved Events: {summary['unresolved_events']}")

    # 获取资金分析
    print(f"\n[Capital Analysis]")
    analysis = logger.get_capital_analysis()
    if analysis:
        print(f"  Final Assets: ¥{analysis['final_assets']:,.2f}")
        print(f"  Max Drawdown: {analysis['max_drawdown']:.2%}")

    # 导出完整报告
    print(f"\n[Export Report]")
    report_path = logger.export_full_report(
        os.path.join(os.path.dirname(__file__), 'logs', 'risk_report.json')
    )
    print(f"  Report saved: {report_path}")


if __name__ == '__main__':
    demo()