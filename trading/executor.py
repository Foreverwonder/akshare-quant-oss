"""
交易执行模块
统一的交易执行接口
"""

import json
import time
import shutil
from typing import Dict, List, Optional, Protocol
from datetime import datetime, timedelta
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"


@dataclass
class Order:
    """订单"""
    code: str
    side: OrderSide
    quantity: int
    price: Optional[float] = None  # None for market orders
    order_type: OrderType = OrderType.MARKET
    timestamp: datetime = field(default_factory=datetime.now)
    order_id: Optional[str] = None


@dataclass
class Trade:
    """成交记录"""
    code: str
    side: OrderSide
    quantity: int
    price: float
    timestamp: datetime
    order_id: str
    commission: float = 0.0
    pnl: Optional[float] = None


class Broker(ABC):
    """券商接口基类"""

    @abstractmethod
    def place_order(self, order: Order) -> Optional[str]:
        """下单"""
        pass

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """撤单"""
        pass

    @abstractmethod
    def get_positions(self) -> Dict[str, int]:
        """获取持仓"""
        pass

    @abstractmethod
    def get_cash(self) -> float:
        """获取现金"""
        pass

    @abstractmethod
    def get_account_value(self) -> float:
        """获取账户总资产"""
        pass


class JournalRotationMixin:
    """
    日志轮转混合类
    提供交易日志的自动轮转功能:
    1. 保留最近N个交易日的日志数据
    2. 归档旧日志到带时间戳的文件
    """

    DEFAULT_RETENTION_DAYS = 30
    _archive_counter = 0
    _counter_lock = False

    def __init__(self, retention_days: int = DEFAULT_RETENTION_DAYS):
        self.retention_days = retention_days

    def get_trading_dates(self, trades: List[Dict]) -> List[str]:
        """从交易记录中提取所有交易日期"""
        dates = set()
        for trade in trades:
            timestamp = trade.get('timestamp') or trade.get('filled_time', '')
            if timestamp:
                date_part = timestamp.split(' ')[0] if ' ' in timestamp else timestamp.split('T')[0]
                if date_part:
                    dates.add(date_part)
        return sorted(list(dates))

    def filter_trades_by_days(self, trades: List[Dict], days: int) -> List[Dict]:
        """保留最近N个交易日的交易记录"""
        if not trades:
            return []

        dates = self.get_trading_dates(trades)
        if not dates:
            return trades

        cutoff_date = dates[-days] if len(dates) >= days else dates[0]
        cutoff = datetime.strptime(cutoff_date, '%Y-%m-%d')

        filtered = []
        for trade in trades:
            timestamp = trade.get('timestamp') or trade.get('filled_time', '')
            if timestamp:
                try:
                    date_part = timestamp.split(' ')[0] if ' ' in timestamp else timestamp.split('T')[0]
                    trade_date = datetime.strptime(date_part, '%Y-%m-%d')
                    if trade_date >= cutoff:
                        filtered.append(trade)
                except (ValueError, IndexError):
                    filtered.append(trade)

        return filtered

    def filter_snapshots_by_days(self, snapshots: List[Dict], days: int) -> List[Dict]:
        """保留最近N个交易日的快照数据"""
        if not snapshots:
            return []

        dates = set()
        for snap in snapshots:
            timestamp = snap.get('timestamp', '')
            if timestamp:
                date_part = timestamp.split(' ')[0] if ' ' in timestamp else timestamp.split('T')[0]
                if date_part:
                    dates.add(date_part)

        if not dates:
            return snapshots

        dates_sorted = sorted(list(dates))
        cutoff_date = dates_sorted[-days] if len(dates_sorted) >= days else dates_sorted[0]
        cutoff = datetime.strptime(cutoff_date, '%Y-%m-%d')

        filtered = []
        for snap in snapshots:
            timestamp = snap.get('timestamp', '')
            if timestamp:
                try:
                    date_part = timestamp.split(' ')[0] if ' ' in timestamp else timestamp.split('T')[0]
                    snap_date = datetime.strptime(date_part, '%Y-%m-%d')
                    if snap_date >= cutoff:
                        filtered.append(snap)
                except (ValueError, IndexError):
                    filtered.append(snap)

        return filtered

    def archive_journal(self, journal_path: str, archive_dir: Optional[str] = None) -> Optional[str]:
        """归档当前日志文件到带时间戳的文件"""
        if not os.path.exists(journal_path):
            return None

        if archive_dir is None:
            archive_dir = os.path.dirname(journal_path)

        os.makedirs(archive_dir, exist_ok=True)

        # 使用递增计数器确保唯一性，避免同一微秒内多次调用的文件名冲突
        JournalRotationMixin._archive_counter += 1
        counter = JournalRotationMixin._archive_counter
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        basename = os.path.splitext(os.path.basename(journal_path))[0]
        archive_path = os.path.join(archive_dir, f"{basename}_{timestamp}_{counter:04d}.json")

        shutil.copy2(journal_path, archive_path)
        return archive_path

    def rotate_journal(
        self,
        journal_path: str,
        retention_days: Optional[int] = None,
        archive: bool = True,
        archive_dir: Optional[str] = None
    ) -> Dict[str, any]:
        """
        执行日志轮转

        Args:
            journal_path: 日志文件路径
            retention_days: 保留天数，默认使用 self.retention_days
            archive: 是否归档旧数据
            archive_dir: 归档目录，默认与日志文件相同目录

        Returns:
            dict: 包含操作结果的字典
                - rotated: bool, 是否执行了轮转
                - archived_path: str, 归档文件路径（如果有）
                - trades_removed: int, 删除的交易数
                - snapshots_removed: int, 删除的快照数
                - trades_retained: int, 保留的交易数
                - snapshots_retained: int, 保留的快照数
        """
        retention = retention_days if retention_days is not None else self.retention_days
        result = {
            'rotated': False,
            'archived_path': None,
            'trades_removed': 0,
            'snapshots_removed': 0,
            'trades_retained': 0,
            'snapshots_retained': 0
        }

        if not os.path.exists(journal_path):
            return result

        try:
            with open(journal_path, 'r', encoding='utf-8') as f:
                journal = json.load(f)
        except (json.JSONDecodeError, IOError):
            return result

        trades = journal.get('trades', [])
        snapshots = journal.get('snapshots', [])

        original_trade_count = len(trades)
        original_snapshot_count = len(snapshots)

        filtered_trades = self.filter_trades_by_days(trades, retention)
        filtered_snapshots = self.filter_snapshots_by_days(snapshots, retention)

        result['trades_removed'] = original_trade_count - len(filtered_trades)
        result['snapshots_removed'] = original_snapshot_count - len(filtered_snapshots)
        result['trades_retained'] = len(filtered_trades)
        result['snapshots_retained'] = len(filtered_snapshots)

        if result['trades_removed'] > 0 or result['snapshots_removed'] > 0:
            result['rotated'] = True

            if archive:
                result['archived_path'] = self.archive_journal(journal_path, archive_dir)

            journal['trades'] = filtered_trades
            journal['snapshots'] = filtered_snapshots

            with open(journal_path, 'w', encoding='utf-8') as f:
                json.dump(journal, f, ensure_ascii=False, indent=2)

        return result

    def get_archive_files(self, journal_path: str, archive_dir: Optional[str] = None) -> List[str]:
        """获取指定日志文件的所有归档"""
        if archive_dir is None:
            archive_dir = os.path.dirname(journal_path)

        if not os.path.exists(archive_dir):
            return []

        basename = os.path.splitext(os.path.basename(journal_path))[0]
        archives = []

        for fname in os.listdir(archive_dir):
            if fname.startswith(basename) and fname.endswith('.json') and fname != os.path.basename(journal_path):
                archives.append(os.path.join(archive_dir, fname))

        return sorted(archives)

    def cleanup_old_archives(self, journal_path: str, archive_dir: Optional[str] = None, keep_count: int = 10) -> int:
        """清理旧归档文件，保留最近的N个"""
        archives = self.get_archive_files(journal_path, archive_dir)
        removed = 0

        if len(archives) > keep_count:
            for archive_path in archives[:-keep_count]:
                try:
                    os.remove(archive_path)
                    removed += 1
                except OSError:
                    pass

        return removed


# 使用 os.path 的 import 放在文件顶部，但由于是条件使用，放在这里避免循环导入问题
import os


class SimulatedBroker(Broker):
    """模拟券商（用于回测和模拟盘）"""
    
    def __init__(self, initial_cash: float = 100000.0):
        self._cash = initial_cash
        self._positions: Dict[str, int] = {}
        self._orders: Dict[str, Order] = {}
        self._trades: List[Trade] = []
        self._order_counter = 0
    
    def place_order(self, order: Order) -> Optional[str]:
        """下单（模拟立即成交）"""
        self._order_counter += 1
        order_id = f"SIM{self._order_counter:06d}"
        order.order_id = order_id
        self._orders[order_id] = order
        
        # 模拟成交
        trade = Trade(
            code=order.code,
            side=order.side,
            quantity=order.quantity,
            price=order.price or 0.0,
            timestamp=order.timestamp,
            order_id=order_id
        )
        
        if order.side == OrderSide.BUY:
            self._cash -= trade.price * trade.quantity
            self._positions[order.code] = self._positions.get(order.code, 0) + trade.quantity
        else:
            self._cash += trade.price * trade.quantity
            self._positions[order.code] = self._positions.get(order.code, 0) - trade.quantity
        
        self._trades.append(trade)
        return order_id
    
    def cancel_order(self, order_id: str) -> bool:
        return False  # 模拟盘订单立即成交，无法撤单
    
    def get_positions(self) -> Dict[str, int]:
        return {k: v for k, v in self._positions.items() if v > 0}
    
    def get_cash(self) -> float:
        return self._cash
    
    def get_account_value(self) -> float:
        return self._cash  # 简化版本，不考虑持仓市值
    
    def get_trades(self) -> List[Trade]:
        return self._trades


class TradingExecutor(JournalRotationMixin):
    """交易执行器"""

    def __init__(self, broker: Broker, retention_days: int = 30):
        JournalRotationMixin.__init__(self, retention_days=retention_days)
        self._broker = broker
        self._journal_path: Optional[str] = None

    def set_journal_path(self, path: str):
        """设置交易日志路径"""
        self._journal_path = path

    def rotate_journal_if_needed(self, archive: bool = True) -> Dict[str, any]:
        """
        检查并执行日志轮转（如果需要）

        Args:
            archive: 是否归档旧数据

        Returns:
            dict: 轮转操作结果
        """
        if not self._journal_path:
            return {'rotated': False, 'error': 'journal path not set'}

        return self.rotate_journal(
            journal_path=self._journal_path,
            retention_days=self.retention_days,
            archive=archive
        )

    def get_journal_stats(self) -> Dict[str, any]:
        """获取当前日志统计信息"""
        if not self._journal_path or not os.path.exists(self._journal_path):
            return {'exists': False, 'trades': 0, 'snapshots': 0, 'oldest_date': None, 'newest_date': None}

        try:
            with open(self._journal_path, 'r', encoding='utf-8') as f:
                journal = json.load(f)

            trades = journal.get('trades', [])
            snapshots = journal.get('snapshots', [])

            dates = self.get_trading_dates(trades)

            return {
                'exists': True,
                'trades': len(trades),
                'snapshots': len(snapshots),
                'oldest_date': dates[0] if dates else None,
                'newest_date': dates[-1] if dates else None,
                'unique_trading_days': len(dates)
            }
        except (json.JSONDecodeError, IOError):
            return {'exists': False, 'error': 'failed to read journal', 'trades': 0, 'snapshots': 0}
    
    def buy(self, code: str, quantity: int, price: Optional[float] = None) -> Optional[str]:
        """买入"""
        order = Order(
            code=code,
            side=OrderSide.BUY,
            quantity=quantity,
            price=price,
            order_type=OrderType.LIMIT if price else OrderType.MARKET
        )
        order_id = self._broker.place_order(order)
        if order_id and self._journal_path:
            self._log_trade(order)
        return order_id
    
    def sell(self, code: str, quantity: int, price: Optional[float] = None) -> Optional[str]:
        """卖出"""
        order = Order(
            code=code,
            side=OrderSide.SELL,
            quantity=quantity,
            price=price,
            order_type=OrderType.LIMIT if price else OrderType.MARKET
        )
        order_id = self._broker.place_order(order)
        if order_id and self._journal_path:
            self._log_trade(order)
        return order_id
    
    def _log_trade(self, order: Order):
        """记录交易日志"""
        if not self._journal_path:
            return
        
        try:
            # 读取现有日志
            try:
                with open(self._journal_path, 'r', encoding='utf-8') as f:
                    journal = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                journal = {'trades': [], 'positions': {}}
            
            # 添加新交易
            journal['trades'].append({
                'code': order.code,
                'side': order.side.value,
                'quantity': order.quantity,
                'price': order.price,
                'timestamp': order.timestamp.isoformat(),
                'order_id': order.order_id
            })
            
            # 更新持仓
            if order.side == OrderSide.BUY:
                journal['positions'][order.code] = journal['positions'].get(order.code, 0) + order.quantity
            else:
                journal['positions'][order.code] = journal['positions'].get(order.code, 0) - order.quantity
            
            # 写回日志
            with open(self._journal_path, 'w', encoding='utf-8') as f:
                json.dump(journal, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
    
    def get_positions(self) -> Dict[str, int]:
        return self._broker.get_positions()
    
    def get_cash(self) -> float:
        return self._broker.get_cash()