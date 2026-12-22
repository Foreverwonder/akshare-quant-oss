"""
风控日志记录模块 (Risk Control Logging)
支持：
1. 交易日志详细记录
2. 持仓监控日志
3. 风险事件日志
4. 资金变动日志
5. 性能统计日志
6. 日志分析与告警
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from enum import Enum
import json
import os
import sqlite3
from collections import defaultdict
from contextlib import contextmanager


class LogLevel(Enum):
    """日志级别"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class RiskEventType(Enum):
    """风险事件类型"""
    POSITION_LIMIT = "position_limit"           # 仓位超限
    DRAWOWN_LIMIT = "drawdown_limit"           # 回撤超限
    SINGLE_POSITION_LIMIT = "single_position"  # 单只仓位超限
    CASH_SHORTAGE = "cash_shortage"           # 资金不足
    LEVERAGE_LIMIT = "leverage_limit"          # 杠杆超限
    STOP_LOSS = "stop_loss"                   # 止损触发
    TAKE_PROFIT = "take_profit"               # 止盈触发
    ACCOUNT_LOCKED = "account_locked"          # 账户锁定
    TRADING_BAN = "trading_ban"               # 交易禁止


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
    action: str           # BUY/SELL/DEPOSIT/WITHDRAW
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


class RiskControlLogger:
    """
    风控日志记录器

    功能:
    - SQLite数据库存储
    - 交易记录
    - 持仓快照
    - 资金快照
    - 风险事件
    - 日志分析统计
    """

    def __init__(self, db_path: str = None):
        if db_path is None:
            db_path = os.path.join(
                os.path.dirname(__file__),
                'logs',
                f'risk_control_{datetime.now().strftime("%Y%m%d")}.db'
            )

        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        self._init_database()
        self._event_counter = 0
        self._trade_counter = 0
        self._snapshot_counter = 0

    def _init_database(self):
        """初始化数据库"""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # 交易日志表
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

            # 持仓快照表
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

            # 资金快照表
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

            # 风险事件表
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

            # 索引
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_trade_timestamp ON trade_logs(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_trade_code ON trade_logs(code)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_snapshot_timestamp ON position_snapshots(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_event_timestamp ON risk_events(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_event_type ON risk_events(event_type)')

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
        if prefix == 'EVT':
            self._event_counter += 1
            return f"EVT{now.strftime('%Y%m%d%H%M%S')}{self._event_counter:03d}"
        elif prefix == 'TRD':
            self._trade_counter += 1
            return f"TRD{now.strftime('%Y%m%d%H%M%S')}{self._trade_counter:03d}"
        elif prefix == 'SNP':
            self._snapshot_counter += 1
            return f"SNP{now.strftime('%Y%m%d%H%M%S')}{self._snapshot_counter:03d}"
        return f"{prefix}{now.strftime('%Y%m%d%H%M%S')}"

    # ========== 交易日志 ==========

    def log_trade(
        self,
        action: str,
        code: str,
        name: str,
        price: float,
        shares: int,
        amount: float,
        commission: float,
        balance_before: float,
        balance_after: float,
        strategy: str = "",
        order_id: str = "",
        notes: str = ""
    ) -> str:
        """记录交易"""
        log = TradeLog(
            log_id=self._generate_id('TRD'),
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            action=action,
            code=code,
            name=name,
            price=price,
            shares=shares,
            amount=amount,
            commission=commission,
            balance_before=balance_before,
            balance_after=balance_after,
            strategy=strategy,
            order_id=order_id,
            notes=notes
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

    def get_trade_logs(
        self,
        start_date: str = None,
        end_date: str = None,
        code: str = None,
        action: str = None,
        limit: int = 100
    ) -> List[Dict]:
        """获取交易日志"""
        query = "SELECT * FROM trade_logs WHERE 1=1"
        params = []

        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        if code:
            query += " AND code = ?"
            params.append(code)
        if action:
            query += " AND action = ?"
            params.append(action)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()

        return [dict(row) for row in rows]

    # ========== 持仓快照 ==========

    def snapshot_position(
        self,
        code: str,
        name: str,
        shares: int,
        avg_cost: float,
        current_price: float,
        market_value: float,
        unrealized_pnl: float,
        unrealized_pnl_pct: float,
        position_pct: float
    ) -> str:
        """记录持仓快照"""
        snapshot = PositionSnapshot(
            snapshot_id=self._generate_id('SNP'),
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            code=code,
            name=name,
            shares=shares,
            avg_cost=avg_cost,
            current_price=current_price,
            market_value=market_value,
            unrealized_pnl=unrealized_pnl,
            unrealized_pnl_pct=unrealized_pnl_pct,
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

    def snapshot_all_positions(self, capital_manager, prices: Dict[str, float]):
        """快照所有持仓"""
        positions = capital_manager.get_positions(prices)
        for pos in positions:
            self.snapshot_position(
                code=pos.code,
                name=pos.name,
                shares=pos.shares,
                avg_cost=pos.avg_cost,
                current_price=pos.current_price,
                market_value=pos.market_value,
                unrealized_pnl=pos.unrealized_pnl,
                unrealized_pnl_pct=pos.unrealized_pnl_pct,
                position_pct=pos.position_pct
            )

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
            cash=balance.cash,
            frozen_cash=balance.frozen_cash,
            market_value=balance.market_value,
            total_assets=total_assets,
            total_pnl=balance.total_pnl,
            total_pnl_pct=balance.total_pnl_pct,
            peak_assets=peak,
            drawdown=drawdown,
            position_pct=position_pct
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

    def get_capital_history(
        self,
        start_date: str = None,
        end_date: str = None,
        limit: int = 100
    ) -> List[Dict]:
        """获取资金历史"""
        query = "SELECT * FROM capital_snapshots WHERE 1=1"
        params = []

        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()

        return [dict(row) for row in rows]

    # ========== 风险事件 ==========

    def log_risk_event(
        self,
        event_type: str,
        level: str,
        message: str,
        details: Dict = None
    ) -> str:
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

    def resolve_risk_event(
        self,
        event_id: str,
        action: str = ""
    ) -> bool:
        """解决风险事件"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE risk_events
                SET resolved = 1, resolve_time = ?, resolve_action = ?
                WHERE event_id = ?
            ''', (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), action, event_id))
            conn.commit()
            return cursor.rowcount > 0

    def get_risk_events(
        self,
        event_type: str = None,
        level: str = None,
        resolved: bool = None,
        start_date: str = None,
        end_date: str = None,
        limit: int = 100
    ) -> List[Dict]:
        """获取风险事件"""
        query = "SELECT * FROM risk_events WHERE 1=1"
        params = []

        if event_type:
            query += " AND event_type = ?"
            params.append(event_type)
        if level:
            query += " AND level = ?"
            params.append(level)
        if resolved is not None:
            query += " AND resolved = ?"
            params.append(1 if resolved else 0)
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()

        events = []
        for row in rows:
            event = dict(row)
            event['details'] = json.loads(event.get('details', '{}'))
            events.append(event)

        return events

    # ========== 统计分析 ==========

    def get_trade_statistics(
        self,
        start_date: str = None,
        end_date: str = None
    ) -> Dict:
        """获取交易统计"""
        query = "SELECT action, COUNT(*) as count, SUM(amount) as total_amount, SUM(commission) as total_commission FROM trade_logs WHERE 1=1"
        params = []

        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)

        query += " GROUP BY action"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()

        stats = {}
        for row in rows:
            stats[row['action']] = {
                'count': row['count'],
                'total_amount': row['total_amount'] or 0,
                'total_commission': row['total_commission'] or 0
            }

        return stats

    def get_position_analysis(
        self,
        code: str,
        days: int = 30
    ) -> Dict:
        """获取持仓分析"""
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # 获取持仓历史
            cursor.execute('''
                SELECT * FROM position_snapshots
                WHERE code = ? AND timestamp >= ?
                ORDER BY timestamp
            ''', (code, start_date))
            rows = cursor.fetchall()

        if not rows:
            return {}

        snapshots = [dict(row) for row in rows]

        # 计算统计
        market_values = [s['market_value'] for s in snapshots]
        unrealized_pnls = [s['unrealized_pnl'] for s in snapshots]

        return {
            'code': code,
            'name': snapshots[0]['name'] if snapshots else '',
            'days': days,
            'avg_market_value': sum(market_values) / len(market_values) if market_values else 0,
            'max_market_value': max(market_values) if market_values else 0,
            'min_market_value': min(market_values) if market_values else 0,
            'final_market_value': market_values[-1] if market_values else 0,
            'total_pnl': sum(unrealized_pnls) if unrealized_pnls else 0,
            'max_pnl': max(unrealized_pnls) if unrealized_pnls else 0,
            'min_pnl': min(unrealized_pnls) if unrealized_pnls else 0,
            'final_pnl': unrealized_pnls[-1] if unrealized_pnls else 0,
            'snapshots': snapshots
        }

    def get_capital_analysis(
        self,
        days: int = 30
    ) -> Dict:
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

        # 计算收益率
        if len(snapshots) > 1:
            returns = []
            for i in range(1, len(snapshots)):
                ret = (snapshots[i]['total_assets'] - snapshots[i-1]['total_assets']) / snapshots[i-1]['total_assets']
                returns.append(ret)
            avg_return = sum(returns) / len(returns) if returns else 0
            std_return = (sum((r - avg_return) ** 2 for r in returns) / len(returns)) ** 0.5 if returns else 0
        else:
            avg_return = 0
            std_return = 0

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

    def get_risk_event_summary(
        self,
        days: int = 30
    ) -> Dict:
        """获取风险事件汇总"""
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT event_type, level, COUNT(*) as count,
                       SUM(CASE WHEN resolved = 1 THEN 1 ELSE 0 END) as resolved_count
                FROM risk_events
                WHERE timestamp >= ?
                GROUP BY event_type, level
            ''', (start_date,))
            rows = cursor.fetchall()

        summary = defaultdict(lambda: {'total': 0, 'resolved': 0})
        for row in rows:
            key = f"{row['event_type']}_{row['level']}"
            summary[key]['total'] = row['count']
            summary[key]['resolved'] = row['resolved_count']

        return dict(summary)

    def export_logs(self, export_path: str, format: str = 'json'):
        """导出日志"""
        os.makedirs(os.path.dirname(export_path), exist_ok=True)

        data = {
            'export_time': datetime.now().isoformat(),
            'trade_logs': self.get_trade_logs(limit=10000),
            'risk_events': self.get_risk_events(limit=10000),
            'capital_history': self.get_capital_history(limit=10000)
        }

        if format == 'json':
            with open(export_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        elif format == 'csv':
            # 简化为导出为CSV格式
            import csv
            with open(export_path.replace('.json', '_trades.csv'), 'w', newline='', encoding='utf-8') as f:
                if data['trade_logs']:
                    writer = csv.DictWriter(f, fieldnames=data['trade_logs'][0].keys())
                    writer.writeheader()
                    writer.writerows(data['trade_logs'])

        return export_path


class RiskAlertEngine:
    """
    风险预警引擎

    监控账户状态，触发预警并记录
    """

    def __init__(self, logger: RiskControlLogger = None):
        self.logger = logger or RiskControlLogger()
        self.alert_thresholds = {
            'max_drawdown': 0.15,        # 最大回撤15%
            'max_position': 0.85,         # 最大仓位85%
            'max_single_position': 0.25,   # 单只仓位25%
            'max_daily_loss': 0.05,       # 单日最大亏损5%
            'min_cash_ratio': 0.05        # 最小现金比例5%
        }

    def check_and_alert(
        self,
        capital_manager,
        prices: Dict[str, float]
    ) -> List[RiskEvent]:
        """检查并生成预警"""
        events = []
        balance = capital_manager.get_account_balance(prices)
        positions = capital_manager.get_positions(prices)
        total_assets = balance.total_assets
        peak = capital_manager.peak_assets

        # 回撤检查
        if peak > 0:
            drawdown = (peak - total_assets) / peak
            if drawdown > self.alert_thresholds['max_drawdown']:
                event_id = self.logger.log_risk_event(
                    event_type=RiskEventType.DRAWOWN_LIMIT.value,
                    level=LogLevel.CRITICAL.value,
                    message=f"回撤超限: {drawdown:.1%} > {self.alert_thresholds['max_drawdown']:.1%}",
                    details={'drawdown': drawdown, 'threshold': self.alert_thresholds['max_drawdown']}
                )
                events.append(RiskEvent(event_id=event_id, event_type=RiskEventType.DRAWOWN_LIMIT.value,
                                        level=LogLevel.CRITICAL.value, message=f"回撤超限: {drawdown:.1%}"))

        # 仓位检查
        position_pct = capital_manager.get_total_position_pct(prices)
        if position_pct > self.alert_thresholds['max_position']:
            event_id = self.logger.log_risk_event(
                event_type=RiskEventType.POSITION_LIMIT.value,
                level=LogLevel.WARNING.value,
                message=f"仓位超限: {position_pct:.1%} > {self.alert_thresholds['max_position']:.1%}",
                details={'position_pct': position_pct, 'threshold': self.alert_thresholds['max_position']}
            )
            events.append(RiskEvent(event_id=event_id, event_type=RiskEventType.POSITION_LIMIT.value,
                                    level=LogLevel.WARNING.value, message=f"仓位超限: {position_pct:.1%}"))

        # 单只仓位检查
        for pos in positions:
            if pos.position_pct > self.alert_thresholds['max_single_position']:
                event_id = self.logger.log_risk_event(
                    event_type=RiskEventType.SINGLE_POSITION_LIMIT.value,
                    level=LogLevel.WARNING.value,
                    message=f"单只仓位超限: {pos.code} {pos.position_pct:.1%} > {self.alert_thresholds['max_single_position']:.1%}",
                    details={'code': pos.code, 'position_pct': pos.position_pct}
                )
                events.append(RiskEvent(event_id=event_id, event_type=RiskEventType.SINGLE_POSITION_LIMIT.value,
                                        level=LogLevel.WARNING.value, message=f"单只仓位超限: {pos.code}"))

        # 现金比例检查
        cash_ratio = balance.cash / total_assets if total_assets > 0 else 0
        if cash_ratio < self.alert_thresholds['min_cash_ratio']:
            event_id = self.logger.log_risk_event(
                event_type=RiskEventType.CASH_SHORTAGE.value,
                level=LogLevel.WARNING.value,
                message=f"现金比例过低: {cash_ratio:.1%} < {self.alert_thresholds['min_cash_ratio']:.1%}",
                details={'cash_ratio': cash_ratio}
            )
            events.append(RiskEvent(event_id=event_id, event_type=RiskEventType.CASH_SHORTAGE.value,
                                    level=LogLevel.WARNING.value, message=f"现金比例过低: {cash_ratio:.1%}"))

        return events


def demo():
    """演示函数"""
    print("=" * 60)
    print("Risk Control Logging Demo")
    print("=" * 60)

    from live_trading import LiveCapitalManager

    # 创建日志记录器
    logger = RiskControlLogger()

    # 创建资金管理器
    cm = LiveCapitalManager(initial_cash=100000)
    cm.execute_buy('600519', '贵州茅台', 1800, 100)

    print(f"\n[Initial] Capital: ¥{cm.cash:,.2f}")

    # 记录交易
    print(f"\n[Log Trade]")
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
    print(f"  Log ID: {log_id}")

    # 记录资金快照
    print(f"\n[Capital Snapshot]")
    snapshot_id = logger.snapshot_capital(cm, {'600519': 1850})
    print(f"  Snapshot ID: {snapshot_id}")

    # 记录持仓快照
    print(f"\n[Position Snapshot]")
    positions = cm.get_positions({'600519': 1850})
    for pos in positions:
        snap_id = logger.snapshot_position(
            code=pos.code,
            name=pos.name,
            shares=pos.shares,
            avg_cost=pos.avg_cost,
            current_price=pos.current_price,
            market_value=pos.market_value,
            unrealized_pnl=pos.unrealized_pnl,
            unrealized_pnl_pct=pos.unrealized_pnl_pct,
            position_pct=pos.position_pct
        )
        print(f"  {pos.code}: Snapshot {snap_id}")

    # 记录风险事件
    print(f"\n[Risk Events]")
    evt_id = logger.log_risk_event(
        event_type=RiskEventType.DRAWOWN_LIMIT.value,
        level=LogLevel.WARNING.value,
        message="回撤达到12%，接近阈值15%",
        details={'drawdown': 0.12, 'threshold': 0.15}
    )
    print(f"  Event ID: {evt_id}")

    # 查询统计
    print(f"\n[Statistics]")
    stats = logger.get_trade_statistics()
    print(f"  Trade stats: {stats}")

    capital_analysis = logger.get_capital_analysis(days=7)
    print(f"  Capital analysis keys: {list(capital_analysis.keys())}")

    # 风险预警
    print(f"\n[Risk Alert Engine]")
    alert_engine = RiskAlertEngine(logger)
    events = alert_engine.check_and_alert(cm, {'600519': 1700})
    print(f"  Alerts triggered: {len(events)}")
    for evt in events:
        print(f"    [{evt.level}] {evt.message}")


if __name__ == '__main__':
    demo()