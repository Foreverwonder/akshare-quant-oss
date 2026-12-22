"""
交易日志轮转测试

运行方式:
    python -m pytest tests/test_journal_rotation.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import unittest
import json
import os
import tempfile
import shutil
from datetime import datetime, timedelta

from trading.executor import (
    TradingExecutor, SimulatedBroker, JournalRotationMixin,
    OrderSide, OrderType, Order
)


class TestJournalRotationMixin(unittest.TestCase):
    """测试日志轮转混合类"""

    def setUp(self):
        """初始化测试环境"""
        self.temp_dir = tempfile.mkdtemp()
        self.mixin = JournalRotationMixin(retention_days=30)

    def tearDown(self):
        """清理"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_get_trading_dates(self):
        """测试从交易记录中提取日期"""
        trades = [
            {'timestamp': '2026-03-25 08:48:29'},
            {'timestamp': '2026-03-26 10:30:00'},
            {'timestamp': '2026-03-27 14:15:00'},
        ]

        dates = self.mixin.get_trading_dates(trades)
        self.assertEqual(dates, ['2026-03-25', '2026-03-26', '2026-03-27'])

    def test_get_trading_dates_empty(self):
        """测试空交易记录"""
        dates = self.mixin.get_trading_dates([])
        self.assertEqual(dates, [])

    def test_filter_trades_by_days(self):
        """测试按天数过滤交易"""
        trades = []
        for i in range(40):
            date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
            trades.append({
                'timestamp': f'{date} 10:00:00',
                'code': '600519',
                'trade_id': f'T{i:06d}'
            })

        filtered = self.mixin.filter_trades_by_days(trades, 30)
        self.assertEqual(len(filtered), 30)

        dates = self.mixin.get_trading_dates(filtered)
        self.assertEqual(len(dates), 30)

    def test_filter_trades_by_days_less_than_total(self):
        """测试当过滤天数小于总天数时"""
        trades = []
        for i in range(10):
            date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
            trades.append({
                'timestamp': f'{date} 10:00:00',
                'code': '600519',
                'trade_id': f'T{i:06d}'
            })

        filtered = self.mixin.filter_trades_by_days(trades, 30)
        self.assertEqual(len(filtered), 10)

    def test_filter_snapshots_by_days(self):
        """测试按天数过滤快照"""
        snapshots = []
        for i in range(40):
            date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
            snapshots.append({
                'timestamp': f'{date} 15:00:00',
                'positions': []
            })

        filtered = self.mixin.filter_snapshots_by_days(snapshots, 30)
        self.assertEqual(len(filtered), 30)

    def test_archive_journal(self):
        """测试归档日志"""
        journal_path = os.path.join(self.temp_dir, 'test_journal.json')
        with open(journal_path, 'w', encoding='utf-8') as f:
            json.dump({'trades': [], 'snapshots': []}, f)

        archive_path = self.mixin.archive_journal(journal_path)

        self.assertIsNotNone(archive_path)
        self.assertTrue(os.path.exists(archive_path))
        self.assertNotEqual(archive_path, journal_path)

        with open(archive_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.assertIn('trades', data)

    def test_archive_journal_nonexistent(self):
        """测试归档不存在的日志"""
        journal_path = os.path.join(self.temp_dir, 'nonexistent.json')
        archive_path = self.mixin.archive_journal(journal_path)
        self.assertIsNone(archive_path)

    def test_rotate_journal(self):
        """测试日志轮转"""
        journal_path = os.path.join(self.temp_dir, 'trading_journal.json')

        trades = []
        for i in range(40):
            date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
            trades.append({
                'timestamp': f'{date} 10:00:00',
                'code': '600519',
                'trade_id': f'T{i:06d}'
            })

        with open(journal_path, 'w', encoding='utf-8') as f:
            json.dump({'trades': trades, 'snapshots': [], 'cash': 100000}, f)

        result = self.mixin.rotate_journal(journal_path, retention_days=30, archive=True)

        self.assertTrue(result['rotated'])
        self.assertEqual(result['trades_removed'], 10)
        self.assertEqual(result['trades_retained'], 30)
        self.assertIsNotNone(result['archived_path'])
        self.assertTrue(os.path.exists(result['archived_path']))

        with open(journal_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.assertEqual(len(data['trades']), 30)
            self.assertEqual(data['cash'], 100000)

    def test_rotate_journal_no_rotation_needed(self):
        """测试不需要轮转时"""
        journal_path = os.path.join(self.temp_dir, 'trading_journal.json')

        trades = []
        for i in range(5):
            date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
            trades.append({
                'timestamp': f'{date} 10:00:00',
                'code': '600519',
                'trade_id': f'T{i:06d}'
            })

        with open(journal_path, 'w', encoding='utf-8') as f:
            json.dump({'trades': trades, 'snapshots': []}, f)

        result = self.mixin.rotate_journal(journal_path, retention_days=30, archive=True)

        self.assertFalse(result['rotated'])
        self.assertEqual(result['trades_removed'], 0)
        self.assertEqual(result['trades_retained'], 5)

    def test_rotate_journal_nonexistent(self):
        """测试轮转不存在的日志"""
        journal_path = os.path.join(self.temp_dir, 'nonexistent.json')
        result = self.mixin.rotate_journal(journal_path)
        self.assertFalse(result['rotated'])

    def test_get_archive_files(self):
        """测试获取归档文件列表"""
        journal_path = os.path.join(self.temp_dir, 'trading_journal.json')

        with open(journal_path, 'w', encoding='utf-8') as f:
            json.dump({'trades': []}, f)

        self.mixin.archive_journal(journal_path)
        self.mixin.archive_journal(journal_path)

        archives = self.mixin.get_archive_files(journal_path)
        self.assertEqual(len(archives), 2)

    def test_cleanup_old_archives(self):
        """测试清理旧归档"""
        journal_path = os.path.join(self.temp_dir, 'trading_journal.json')

        with open(journal_path, 'w', encoding='utf-8') as f:
            json.dump({'trades': []}, f)

        for _ in range(15):
            self.mixin.archive_journal(journal_path)

        removed = self.mixin.cleanup_old_archives(journal_path, keep_count=10)
        self.assertEqual(removed, 5)

        archives = self.mixin.get_archive_files(journal_path)
        self.assertEqual(len(archives), 10)


class TestTradingExecutorJournalRotation(unittest.TestCase):
    """测试TradingExecutor的日志轮转功能"""

    def setUp(self):
        """初始化测试环境"""
        self.temp_dir = tempfile.mkdtemp()
        self.broker = SimulatedBroker(initial_cash=100000.0)
        self.executor = TradingExecutor(self.broker, retention_days=30)
        self.journal_path = os.path.join(self.temp_dir, 'trading_journal.json')
        self.executor.set_journal_path(self.journal_path)

    def tearDown(self):
        """清理"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_journal_stats_empty(self):
        """测试空日志统计"""
        stats = self.executor.get_journal_stats()
        self.assertFalse(stats['exists'])
        self.assertEqual(stats['trades'], 0)

    def test_journal_stats_with_data(self):
        """测试有数据的日志统计"""
        trades = []
        for i in range(5):
            date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
            trades.append({
                'timestamp': f'{date} 10:00:00',
                'code': '600519',
                'trade_id': f'T{i:06d}'
            })

        with open(self.journal_path, 'w', encoding='utf-8') as f:
            json.dump({'trades': trades, 'snapshots': [], 'cash': 100000}, f)

        stats = self.executor.get_journal_stats()
        self.assertTrue(stats['exists'])
        self.assertEqual(stats['trades'], 5)
        self.assertEqual(stats['unique_trading_days'], 5)

    def test_rotate_journal_if_needed(self):
        """测试按需轮转"""
        trades = []
        for i in range(40):
            date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
            trades.append({
                'timestamp': f'{date} 10:00:00',
                'code': '600519',
                'trade_id': f'T{i:06d}'
            })

        with open(self.journal_path, 'w', encoding='utf-8') as f:
            json.dump({'trades': trades, 'snapshots': [], 'cash': 100000}, f)

        result = self.executor.rotate_journal_if_needed()

        self.assertTrue(result['rotated'])
        self.assertEqual(result['trades_removed'], 10)
        self.assertEqual(result['trades_retained'], 30)

        stats = self.executor.get_journal_stats()
        self.assertEqual(stats['trades'], 30)

    def test_rotate_journal_no_path(self):
        """测试未设置路径时的轮转"""
        executor_no_path = TradingExecutor(self.broker, retention_days=30)
        result = executor_no_path.rotate_journal_if_needed()
        self.assertFalse(result['rotated'])
        self.assertIn('error', result)

    def test_backward_compatibility(self):
        """测试向后兼容性 - 数据结构保持不变"""
        trades = [
            {
                'trade_id': 'T000001',
                'order_id': 'ORD20260325084829001',
                'timestamp': '2026-03-25 08:48:29',
                'code': '600519',
                'name': 'Kweichow Moutai',
                'action': 'BUY',
                'price': 1800.0,
                'shares': 100,
                'amount': 180000.0,
                'commission': 54.0,
                'strategy': 'MACD',
                'signal_reason': 'Golden Cross Buy'
            }
        ]

        with open(self.journal_path, 'w', encoding='utf-8') as f:
            json.dump({
                'cash': 60000.0,
                'trades': trades,
                'snapshots': []
            }, f)

        self.executor.rotate_journal_if_needed()

        with open(self.journal_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.assertIn('cash', data)
        self.assertIn('trades', data)
        self.assertIn('snapshots', data)
        self.assertEqual(data['cash'], 60000.0)
        self.assertEqual(len(data['trades']), 1)
        self.assertEqual(data['trades'][0]['trade_id'], 'T000001')


class TestTradingExecutorBuySell(unittest.TestCase):
    """测试TradingExecutor买卖和日志记录"""

    def setUp(self):
        """初始化测试环境"""
        self.temp_dir = tempfile.mkdtemp()
        self.broker = SimulatedBroker(initial_cash=100000.0)
        self.executor = TradingExecutor(self.broker, retention_days=30)
        self.journal_path = os.path.join(self.temp_dir, 'trading_journal.json')
        self.executor.set_journal_path(self.journal_path)

    def tearDown(self):
        """清理"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_buy_logs_trade(self):
        """测试买入时记录交易"""
        order_id = self.executor.buy('600519', 100, 1800.0)

        self.assertIsNotNone(order_id)
        self.assertTrue(os.path.exists(self.journal_path))

        with open(self.journal_path, 'r', encoding='utf-8') as f:
            journal = json.load(f)

        self.assertEqual(len(journal['trades']), 1)
        self.assertEqual(journal['trades'][0]['code'], '600519')
        self.assertEqual(journal['trades'][0]['side'], 'buy')

    def test_sell_logs_trade(self):
        """测试卖出时记录交易"""
        self.executor.buy('600519', 100, 1800.0)
        order_id = self.executor.sell('600519', 50, 1850.0)

        self.assertIsNotNone(order_id)

        with open(self.journal_path, 'r', encoding='utf-8') as f:
            journal = json.load(f)

        self.assertEqual(len(journal['trades']), 2)
        self.assertEqual(journal['trades'][1]['side'], 'sell')


if __name__ == '__main__':
    unittest.main()
