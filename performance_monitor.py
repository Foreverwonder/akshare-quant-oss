"""
性能监控模块 (Performance Monitoring)

功能：
1. 交易延迟监控
2. 系统资源监控
3. 吞吐量统计
4. 性能报告生成
5. 告警阈值配置
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import psutil
import threading
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import deque, defaultdict
import json
import os


@dataclass
class LatencyRecord:
    """延迟记录"""
    timestamp: str
    operation: str
    latency_ms: float
    success: bool
    error: str = ""


@dataclass
class ThroughputRecord:
    """吞吐量记录"""
    timestamp: str
    operations: int
    successes: int
    failures: int
    duration_ms: float


@dataclass
class SystemMetrics:
    """系统指标"""
    timestamp: str
    cpu_percent: float
    memory_percent: float
    memory_used_mb: float
    disk_percent: float
    network_sent_mb: float
    network_recv_mb: float


@dataclass
class PerformanceReport:
    """性能报告"""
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


class LatencyTracker:
    """
    延迟追踪器

    记录和统计操作延迟
    """

    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self._records: deque = deque(maxlen=window_size)
        self._lock = threading.Lock()

    def record(self, operation: str, latency_ms: float, success: bool = True, error: str = ""):
        """记录延迟"""
        record = LatencyRecord(
            timestamp=datetime.now().isoformat(),
            operation=operation,
            latency_ms=latency_ms,
            success=success,
            error=error
        )
        with self._lock:
            self._records.append(record)

    def get_statistics(self, operation: str = None) -> Dict:
        """获取统计信息"""
        with self._lock:
            records = self._records
            if operation:
                records = [r for r in records if r.operation == operation]

            if not records:
                return {
                    'count': 0,
                    'success_rate': 0,
                    'avg_latency_ms': 0,
                    'p50_latency_ms': 0,
                    'p95_latency_ms': 0,
                    'p99_latency_ms': 0,
                    'max_latency_ms': 0,
                    'min_latency_ms': 0
                }

            latencies = sorted([r.latency_ms for r in records])
            successes = sum(1 for r in records if r.success)

            n = len(latencies)
            return {
                'count': n,
                'success_rate': successes / n if n > 0 else 0,
                'avg_latency_ms': sum(latencies) / n if n > 0 else 0,
                'p50_latency_ms': latencies[int(n * 0.5)] if n > 0 else 0,
                'p95_latency_ms': latencies[int(n * 0.95)] if n > 0 else 0,
                'p99_latency_ms': latencies[int(n * 0.99)] if n > 0 else 0,
                'max_latency_ms': max(latencies) if latencies else 0,
                'min_latency_ms': min(latencies) if latencies else 0
            }

    def get_recent_records(self, count: int = 10) -> List[LatencyRecord]:
        """获取最近记录"""
        with self._lock:
            return list(self._records)[-count:]


class ThroughputTracker:
    """
    吞吐量追踪器

    统计每秒操作数
    """

    def __init__(self, window_seconds: int = 60):
        self.window_seconds = window_seconds
        self._operations: deque = deque()  # (timestamp, success)
        self._lock = threading.Lock()

    def record(self, success: bool = True):
        """记录操作"""
        with self._lock:
            now = time.time()
            self._operations.append((now, success))
            # 清理过期记录
            cutoff = now - self.window_seconds
            while self._operations and self._operations[0][0] < cutoff:
                self._operations.popleft()

    def get_throughput(self) -> Tuple[float, int, int]:
        """获取吞吐量 (ops/s, successes, failures)"""
        with self._lock:
            now = time.time()
            cutoff = now - self.window_seconds

            # 清理过期记录
            while self._operations and self._operations[0][0] < cutoff:
                self._operations.popleft()

            total = len(self._operations)
            if total == 0:
                return 0.0, 0, 0

            successes = sum(1 for _, s in self._operations if s)
            failures = total - successes
            ops_per_second = total / self.window_seconds

            return ops_per_second, successes, failures


class SystemMonitor:
    """
    系统资源监控

    监控 CPU、内存、磁盘、网络
    """

    def __init__(self):
        self._process = psutil.Process()
        self._last_net_io = None
        self._last_net_time = None
        self._lock = threading.Lock()

    def get_metrics(self) -> SystemMetrics:
        """获取系统指标"""
        # CPU
        cpu_percent = self._process.cpu_percent(interval=0.1)

        # 内存
        mem_info = self._process.memory_info()
        mem_percent = self._process.memory_percent()
        mem_used_mb = mem_info.rss / 1024 / 1024

        # 磁盘
        disk = psutil.disk_usage('/')

        # 网络
        net_io = psutil.net_io_counters()
        with self._lock:
            now = time.time()
            if self._last_net_io is None:
                self._last_net_io = net_io
                self._last_net_time = now
                return SystemMetrics(
                    timestamp=datetime.now().isoformat(),
                    cpu_percent=cpu_percent,
                    memory_percent=mem_percent,
                    memory_used_mb=mem_used_mb,
                    disk_percent=disk.percent,
                    network_sent_mb=0,
                    network_recv_mb=0
                )

            elapsed = now - self._last_net_time
            sent_mb = (net_io.bytes_sent - self._last_net_io.bytes_sent) / elapsed / 1024 / 1024
            recv_mb = (net_io.bytes_recv - self._last_net_io.bytes_recv) / elapsed / 1024 / 1024

            self._last_net_io = net_io
            self._last_net_time = now

            return SystemMetrics(
                timestamp=datetime.now().isoformat(),
                cpu_percent=cpu_percent,
                memory_percent=mem_percent,
                memory_used_mb=mem_used_mb,
                disk_percent=disk.percent,
                network_sent_mb=sent_mb,
                network_recv_mb=recv_mb
            )


class PerformanceMonitor:
    """
    性能监控器

    综合监控延迟、吞吐量、系统资源
    """

    def __init__(self, db_path: str = None):
        if db_path is None:
            db_path = os.path.join(
                os.path.dirname(__file__),
                'logs',
                f'performance_{datetime.now().strftime("%Y%m%d")}.json'
            )
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        self.latency_tracker = LatencyTracker(window_size=10000)
        self.throughput_tracker = ThroughputTracker(window_seconds=60)
        self.system_monitor = SystemMonitor()

        self._metrics_history: deque = deque(maxlen=1000)
        self._alert_thresholds = {
            'max_latency_ms': 1000,       # 最大延迟1秒
            'max_error_rate': 0.05,        # 最大错误率5%
            'min_throughput': 10,           # 最小吞吐量10笔/秒
            'max_cpu_percent': 80,         # 最大CPU使用率80%
            'max_memory_percent': 85       # 最大内存使用率85%
        }

        self._callbacks: Dict[str, List[callable]] = {
            'alert': [],
            'threshold_exceeded': []
        }

        # 启动系统监控线程
        self._monitor_thread = None
        self._running = False

    def start(self, interval_seconds: int = 5):
        """启动监控"""
        self._running = True
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(interval_seconds,),
            daemon=True
        )
        self._monitor_thread.start()

    def stop(self):
        """停止监控"""
        self._running = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)

    def _monitor_loop(self, interval: int):
        """监控循环"""
        while self._running:
            try:
                metrics = self.system_monitor.get_metrics()
                with self._lock:
                    self._metrics_history.append(metrics)

                # 检查阈值
                self._check_thresholds(metrics)

            except Exception as e:
                print(f"Monitor error: {e}")

            time.sleep(interval)

    _lock = threading.Lock()

    def _check_thresholds(self, metrics: SystemMetrics):
        """检查阈值"""
        alerts = []

        if metrics.cpu_percent > self._alert_thresholds['max_cpu_percent']:
            alerts.append({
                'type': 'cpu',
                'level': 'WARNING',
                'message': f"CPU使用率 {metrics.cpu_percent:.1f}% 超过阈值",
                'value': metrics.cpu_percent,
                'threshold': self._alert_thresholds['max_cpu_percent']
            })

        if metrics.memory_percent > self._alert_thresholds['max_memory_percent']:
            alerts.append({
                'type': 'memory',
                'level': 'WARNING',
                'message': f"内存使用率 {metrics.memory_percent:.1f}% 超过阈值",
                'value': metrics.memory_percent,
                'threshold': self._alert_thresholds['max_memory_percent']
            })

        for alert in alerts:
            self._trigger_callbacks('alert', alert)

    def _trigger_callbacks(self, event: str, data):
        """触发回调"""
        for callback in self._callbacks.get(event, []):
            try:
                callback(data)
            except Exception as e:
                print(f"Callback error: {e}")

    def on_alert(self, callback: callable):
        """注册告警回调"""
        self._callbacks['alert'].append(callback)

    def record_trade_latency(
        self,
        order_id: str,
        latency_ms: float,
        success: bool = True,
        error: str = ""
    ):
        """记录交易延迟"""
        self.latency_tracker.record("trade", latency_ms, success, error)
        self.throughput_tracker.record(success)

    def record_operation(
        self,
        operation: str,
        latency_ms: float,
        success: bool = True,
        error: str = ""
    ):
        """记录操作延迟"""
        self.latency_tracker.record(operation, latency_ms, success, error)
        self.throughput_tracker.record(success)

    def record_system_metrics(self, **kwargs):
        """记录系统指标"""
        metrics = SystemMetrics(
            timestamp=datetime.now().isoformat(),
            cpu_percent=kwargs.get('cpu_percent', 0),
            memory_percent=kwargs.get('memory_percent', 0),
            memory_used_mb=kwargs.get('memory_used_mb', 0),
            disk_percent=kwargs.get('disk_percent', 0),
            network_sent_mb=kwargs.get('network_sent_mb', 0),
            network_recv_mb=kwargs.get('network_recv_mb', 0)
        )
        with self._lock:
            self._metrics_history.append(metrics)

    def get_performance_report(self) -> PerformanceReport:
        """获取性能报告"""
        stats = self.latency_tracker.get_statistics()
        throughput, successes, failures = self.throughput_tracker.get_throughput()

        with self._lock:
            recent_metrics = list(self._metrics_history)[-60:] if self._metrics_history else []

        avg_cpu = sum(m.cpu_percent for m in recent_metrics) / len(recent_metrics) if recent_metrics else 0
        avg_mem = sum(m.memory_percent for m in recent_metrics) / len(recent_metrics) if recent_metrics else 0

        return PerformanceReport(
            period="1min",
            start_time=recent_metrics[0].timestamp if recent_metrics else "",
            end_time=recent_metrics[-1].timestamp if recent_metrics else "",
            total_operations=stats['count'],
            success_rate=stats['success_rate'],
            avg_latency_ms=stats['avg_latency_ms'],
            p50_latency_ms=stats['p50_latency_ms'],
            p95_latency_ms=stats['p95_latency_ms'],
            p99_latency_ms=stats['p99_latency_ms'],
            max_latency_ms=stats['max_latency_ms'],
            min_latency_ms=stats['min_latency_ms'],
            ops_per_second=throughput,
            system_metrics={
                'avg_cpu_percent': avg_cpu,
                'avg_memory_percent': avg_mem
            }
        )

    def get_latency_by_operation(self) -> Dict[str, Dict]:
        """按操作类型获取延迟统计"""
        operations = set(r.operation for r in self.latency_tracker._records)
        return {
            op: self.latency_tracker.get_statistics(op)
            for op in operations
        }

    def set_alert_thresholds(self, **kwargs):
        """设置告警阈值"""
        self._alert_thresholds.update(kwargs)

    def export_metrics(self, export_path: str = None) -> str:
        """导出指标到文件"""
        if export_path is None:
            export_path = self.db_path.replace('.json', '_export.json')

        report = self.get_performance_report()
        data = {
            'report': {
                'period': report.period,
                'start_time': report.start_time,
                'end_time': report.end_time,
                'total_operations': report.total_operations,
                'success_rate': report.success_rate,
                'avg_latency_ms': report.avg_latency_ms,
                'p95_latency_ms': report.p95_latency_ms,
                'ops_per_second': report.ops_per_second,
                'system_metrics': report.system_metrics
            },
            'latency_by_operation': self.get_latency_by_operation(),
            'alert_thresholds': self._alert_thresholds
        }

        with open(export_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        return export_path


class MetricsCollector:
    """
    指标收集器

    便捷地收集各种指标
    """

    def __init__(self, monitor: PerformanceMonitor = None):
        self.monitor = monitor or PerformanceMonitor()

    def collect_trade_metrics(
        self,
        order_id: str,
        start_time: float,
        success: bool = True,
        error: str = ""
    ):
        """收集交易指标"""
        latency_ms = (time.time() - start_time) * 1000
        self.monitor.record_trade_latency(order_id, latency_ms, success, error)

    def collect_api_metrics(
        self,
        endpoint: str,
        start_time: float,
        status_code: int
    ):
        """收集API指标"""
        latency_ms = (time.time() - start_time) * 1000
        success = 200 <= status_code < 300
        self.monitor.record_operation(endpoint, latency_ms, success)

    def context(self, operation: str):
        """创建收集上下文"""
        return MetricsContext(self.monitor, operation)


class MetricsContext:
    """
    指标收集上下文

    用法:
    with MetricsContext(monitor, "place_order") as ctx:
        # do something
        ctx.success = True
    """

    def __init__(self, monitor: PerformanceMonitor, operation: str):
        self.monitor = monitor
        self.operation = operation
        self.start_time = time.time()
        self.success = True
        self.error = ""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        latency_ms = (time.time() - self.start_time) * 1000
        if exc_type is not None:
            self.success = False
            self.error = str(exc_val)

        self.monitor.record_operation(
            self.operation,
            latency_ms,
            self.success,
            self.error
        )


def demo():
    """演示函数"""
    print("=" * 60)
    print("Performance Monitor Demo")
    print("=" * 60)

    # 创建监控器
    monitor = PerformanceMonitor()

    # 模拟交易延迟记录
    print("\n[1. Recording Latency]")
    import random

    for i in range(100):
        latency = random.gauss(50, 20)  # 平均50ms，标准差20ms
        success = random.random() > 0.05  # 95%成功率
        monitor.record_trade_latency(f"ORD{i:04d}", latency, success)

    # 获取性能报告
    print("\n[2. Performance Report]")
    report = monitor.get_performance_report()
    print(f"  Total operations: {report.total_operations}")
    print(f"  Success rate: {report.success_rate:.2%}")
    print(f"  Avg latency: {report.avg_latency_ms:.2f}ms")
    print(f"  P95 latency: {report.p95_latency_ms:.2f}ms")
    print(f"  Throughput: {report.ops_per_second:.2f} ops/s")

    # 系统指标
    print("\n[3. System Metrics]")
    sys_monitor = SystemMonitor()
    metrics = sys_monitor.get_metrics()
    print(f"  CPU: {metrics.cpu_percent:.1f}%")
    print(f"  Memory: {metrics.memory_percent:.1f}% ({metrics.memory_used_mb:.1f}MB)")

    # 指标收集器
    print("\n[4. Metrics Collector]")
    collector = MetricsCollector(monitor)

    with collector.context("place_order") as ctx:
        time.sleep(0.05)  # 模拟操作
        ctx.success = True

    print("  Operation completed")

    # 按操作类型统计
    print("\n[5. Latency by Operation]")
    by_op = monitor.get_latency_by_operation()
    for op, stats in by_op.items():
        print(f"  {op}: avg={stats['avg_latency_ms']:.2f}ms, p95={stats['p95_latency_ms']:.2f}ms")

    # 导出指标
    print("\n[6. Export Metrics]")
    export_path = monitor.export_metrics()
    print(f"  Exported to: {export_path}")


if __name__ == '__main__':
    demo()