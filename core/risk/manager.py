"""
Risk Manager Module

风控管理器 - 整合风控日志记录和实时监控功能
"""

import os
import json
import sqlite3
import threading
import time
import numpy as np
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Callable

from core.utils.validators import validate_range

from .metrics import (
    LogLevel,
    RiskEventType,
    RiskEvent,
    TradeLog,
    PositionSnapshot,
    CapitalSnapshot,
    RiskMetricsSnapshot,
    StrategyPerformance,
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


class StrategyRiskManager:
    """
    策略级风控管理器

    整合风控日志记录、实时监控和风险指标计算

    职责：系统级风险指标计算、策略性能跟踪、实时监控、风控日志记录
    包含：VaR/CVaR 计算、夏普/索提诺/卡玛比率、回撤监控、风险事件记录

    注意：区别于 TradingRiskManager（core/strategy/risk_manager.py），
    后者负责交易级风控（止损/止盈/仓位管理/连续止损冻结）。
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        max_drawdown: float = 0.15,
        max_position: float = 0.85,
        max_single_position: float = 0.25,
        min_cash_ratio: float = 0.05,
    ):
        # Validate risk parameters
        validate_range(max_drawdown, 0.0, 1.0, "max_drawdown")
        validate_range(max_position, 0.0, 1.0, "max_position")
        validate_range(max_single_position, 0.0, 1.0, "max_single_position")
        validate_range(min_cash_ratio, 0.0, 1.0, "min_cash_ratio")
        
        self.alert_thresholds = {
            'max_drawdown': max_drawdown,
            'max_position': max_position,
            'max_single_position': max_single_position,
            'min_cash_ratio': min_cash_ratio,
            'max_daily_loss': 0.05,
            'var_95_limit': 0.05,
            'var_99_limit': 0.10,
        }
        self.logger = EnhancedRiskControlLogger(db_path)
        self.monitor = RealTimeRiskMonitor(self.logger, self.alert_thresholds)

    def check_risks(
        self,
        capital_manager,
        prices: Dict[str, float],
        trade_history: Optional[List[Dict]] = None,
    ) -> List[RiskEvent]:
        """检查所有风险"""
        return self.monitor.check_all_risks(capital_manager, prices, trade_history)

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
        notes: str = "",
    ) -> str:
        """记录交易"""
        return self.logger.log_trade(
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
            notes=notes,
        )

    def snapshot_capital(self, capital_manager, prices: Dict[str, float]) -> str:
        """记录资金快照"""
        return self.logger.snapshot_capital(capital_manager, prices)

    def snapshot_risk_metrics(self, risk_metrics: RiskMetricsSnapshot) -> str:
        """记录风险指标快照"""
        return self.logger.snapshot_risk_metrics(risk_metrics)

    def get_risk_summary(self, days: int = 30) -> Dict:
        """获取风险汇总"""
        return self.logger.get_risk_summary(days)

    def get_capital_analysis(self, days: int = 30) -> Dict:
        """获取资金分析"""
        return self.logger.get_capital_analysis(days)

    def calculate_portfolio_metrics(
        self,
        returns: List[float],
        assets: List[float],
        trades: List[Dict],
    ) -> RiskMetrics:
        """计算投资组合风险指标"""
        var_95 = calculate_var(returns, 0.95)
        var_99 = calculate_var(returns, 0.99)
        cvar_95 = calculate_cvar(returns, 0.95)
        sharpe = calculate_sharpe_ratio(returns)
        sortino = calculate_sortino_ratio(returns)
        max_dd = calculate_max_drawdown(assets)
        calmar = calculate_calmar_ratio(returns, max_dd)
        win_loss = calculate_win_loss_ratio(trades)
        profit_factor = calculate_profit_factor(trades)

        volatility = float(np.std(returns, ddof=0)) if returns else 0.0

        return RiskMetrics(
            var_95=var_95,
            var_99=var_99,
            cvar_95=cvar_95,
            max_consecutive_loss=self._count_max_consecutive_losses(trades),
            win_loss_ratio=win_loss,
            profit_factor=profit_factor,
            beta=0.0,
            alpha=0.0,
            tracking_error=0.0,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            volatility=volatility,
        )

    def _count_max_consecutive_losses(self, trades: List[Dict]) -> int:
        """计算最大连续亏损次数"""
        if not trades:
            return 0
        max_consecutive = 0
        current_consecutive = 0
        for trade in trades:
            if trade.get('pnl', 0) < 0:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0
        return max_consecutive

    def check_signal_confidence(
        self,
        signals: List[Dict],
        min_confidence: float = 0.60,
    ) -> List[str]:
        """
        检查信号置信度，低于阈值的信号触发风险事件
        
        Args:
            signals: 信号列表，每个信号包含 code, signal_type, confidence 字段
            min_confidence: 最低置信度阈值 (0-1)
            
        Returns:
            List of risk event IDs for low confidence signals
        """
        events = []
        for sig in signals:
            confidence = sig.get('confidence', 0)
            # Normalize confidence if it's in 0-100 range
            if confidence > 1:
                confidence = confidence / 100.0
            
            if confidence < min_confidence:
                event_id = self.logger.log_risk_event(
                    event_type=RiskEventType.LOW_CONFIDENCE_SIGNAL.value,
                    level=LogLevel.WARNING.value,
                    message=f"低置信度信号: {sig.get('code')} {sig.get('signal_type')} 置信度 {confidence:.1%} < {min_confidence:.1%}",
                    details={
                        'code': sig.get('code'),
                        'signal_type': sig.get('signal_type'),
                        'confidence': confidence,
                        'threshold': min_confidence
                    }
                )
                events.append(event_id)
        return events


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

    def get_risk_events(self, days: int = 30, limit: int = 100) -> List[Dict]:
        """获取风险事件"""
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM risk_events
                WHERE timestamp >= ?
                ORDER BY timestamp DESC
                LIMIT ?
            ''', (start_date, limit))
            rows = cursor.fetchall()
            events = []
            for row in rows:
                evt = dict(row)
                evt['details'] = json.loads(evt.get('details', '{}'))
                evt['resolved'] = bool(evt.get('resolved'))
                events.append(evt)
            return events

    def get_trade_statistics(self) -> Dict:
        """获取交易统计"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT COUNT(*) as total FROM trade_logs')
            total = cursor.fetchone()['total']

            cursor.execute("SELECT COUNT(*) as count FROM trade_logs WHERE action = 'BUY'")
            buys = cursor.fetchone()['count']

            cursor.execute("SELECT COUNT(*) as count FROM trade_logs WHERE action = 'SELL'")
            sells = cursor.fetchone()['count']

            cursor.execute('SELECT SUM(amount) as total FROM trade_logs')
            total_volume = cursor.fetchone()['total'] or 0

            cursor.execute('SELECT SUM(commission) as total FROM trade_logs')
            total_commission = cursor.fetchone()['total'] or 0

        return {
            'total_trades': total,
            'buy_trades': buys,
            'sell_trades': sells,
            'total_volume': total_volume,
            'total_commission': total_commission,
        }

    def get_risk_summary(self, days: int = 30) -> Dict:
        """获取风险汇总"""
        risk_metrics = self.get_risk_metrics_history(days)
        events = self.get_risk_events(days=days)
        monitoring = self.get_monitoring_events(hours=days * 24)

        risk_score = 0
        if risk_metrics:
            latest = risk_metrics[-1]
            if latest.get('var_95', 0) > 0.05:
                risk_score += 25
            if latest.get('var_99', 0) > 0.10:
                risk_score += 25
            if latest.get('max_consecutive_loss', 0) > 3:
                risk_score += 20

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

    def __init__(
        self,
        logger: EnhancedRiskControlLogger = None,
        alert_thresholds: Dict = None,
    ):
        self.logger = logger or EnhancedRiskControlLogger()
        self.alert_thresholds = alert_thresholds or {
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
    ) -> List[str]:
        """检查所有风险指标"""
        events = []
        balance = capital_manager.get_account_balance(prices)
        positions = capital_manager.get_positions(prices)
        total_assets = balance.total_assets
        peak = capital_manager.peak_assets

        if peak > 0:
            drawdown = (peak - total_assets) / peak
            self.logger.log_monitoring_event(
                'DRAWDOWN', 'current_drawdown', drawdown,
                self.alert_thresholds['max_drawdown'],
                'ALERT' if drawdown > self.alert_thresholds['max_drawdown'] else 'OK'
            )

            if drawdown > self.alert_thresholds['max_drawdown']:
                event_id = self.logger.log_risk_event(
                    event_type=RiskEventType.DRAWDOWN_LIMIT.value,
                    level=LogLevel.CRITICAL.value,
                    message=f"回撤超限: {drawdown:.1%} > {self.alert_thresholds['max_drawdown']:.1%}",
                    details={'drawdown': drawdown, 'threshold': self.alert_thresholds['max_drawdown']}
                )
                events.append(event_id)

        position_pct = capital_manager.get_total_position_pct(prices)
        if position_pct > self.alert_thresholds['max_position']:
            event_id = self.logger.log_risk_event(
                event_type=RiskEventType.POSITION_LIMIT.value,
                level=LogLevel.WARNING.value,
                message=f"仓位超限: {position_pct:.1%} > {self.alert_thresholds['max_position']:.1%}",
                details={'position_pct': position_pct, 'threshold': self.alert_thresholds['max_position']}
            )
            events.append(event_id)

        for pos in positions:
            if pos.position_pct > self.alert_thresholds['max_single_position']:
                event_id = self.logger.log_risk_event(
                    event_type=RiskEventType.SINGLE_POSITION_LIMIT.value,
                    level=LogLevel.WARNING.value,
                    message=f"单只仓位超限: {pos.code} {pos.position_pct:.1%} > {self.alert_thresholds['max_single_position']:.1%}",
                    details={'code': pos.code, 'position_pct': pos.position_pct}
                )
                events.append(event_id)

        cash_ratio = balance.cash / total_assets if total_assets > 0 else 0
        if cash_ratio < self.alert_thresholds['min_cash_ratio']:
            event_id = self.logger.log_risk_event(
                event_type=RiskEventType.CASH_SHORTAGE.value,
                level=LogLevel.WARNING.value,
                message=f"现金比例过低: {cash_ratio:.1%} < {self.alert_thresholds['min_cash_ratio']:.1%}",
                details={'cash_ratio': cash_ratio}
            )
            events.append(event_id)

        # Check for zero or negative prices
        for code, price in prices.items():
            if price <= 0:
                event_id = self.logger.log_risk_event(
                    event_type=RiskEventType.ZERO_PRICE.value,
                    level=LogLevel.WARNING.value,
                    message=f"零或负价格: {code} 价格为 {price}",
                    details={'code': code, 'price': price}
                )
                events.append(event_id)

        # Check for short positions (negative position_pct)
        for pos in positions:
            if pos.position_pct < 0:
                event_id = self.logger.log_risk_event(
                    event_type=RiskEventType.SHORT_POSITION.value,
                    level=LogLevel.WARNING.value,
                    message=f"做空仓位: {pos.code} 仓位为 {pos.position_pct:.1%}",
                    details={'code': pos.code, 'position_pct': pos.position_pct}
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


# ── 向后兼容别名 ──
# core/risk/manager.py 中的 RiskManager 已重命名为 StrategyRiskManager
# 以区分于 core/strategy/risk_manager.py 中的 TradingRiskManager
# 旧代码仍可使用 RiskManager，会自动指向 StrategyRiskManager
RiskManager = StrategyRiskManager
