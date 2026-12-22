"""
增强错误处理和日志记录模块 (Enhanced Error Handling and Logging)

功能：
1. 结构化日志记录
2. 自动重试机制
3. 熔断器模式
4. 错误分类和告警
5. 交易上下文追踪
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import json
import traceback
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import threading
import logging
from collections import defaultdict, deque
import functools


class LogLevel(Enum):
    """日志级别"""
    DEBUG = 10
    INFO = 20
    WARNING = 30
    ERROR = 40
    CRITICAL = 50


class ErrorCategory(Enum):
    """错误分类"""
    NETWORK = "network"               # 网络错误
    AUTHENTICATION = "auth"           # 认证错误
    VALIDATION = "validation"         # 验证错误
    RATE_LIMIT = "rate_limit"         # 频率限制
    BROKER = "broker"                 # 券商错误
    SYSTEM = "system"                 # 系统错误
    UNKNOWN = "unknown"               # 未知错误


@dataclass
class RetryConfig:
    """重试配置"""
    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    retry_on: Tuple = (Exception,)
    retry_exceptions: List[type] = field(default_factory=list)


@dataclass
class CircuitBreakerState:
    """熔断器状态"""
    name: str
    state: str = "closed"  # closed, open, half_open
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: float = 0
    failure_threshold: int = 5
    recovery_timeout: int = 60  # 秒


@dataclass
class LogEntry:
    """日志条目"""
    timestamp: str
    level: str
    logger_name: str
    message: str
    context: Dict = field(default_factory=dict)
    error: str = ""
    stack_trace: str = ""


class CircuitBreaker:
    """
    熔断器 - 防止级联故障

    状态机:
    - Closed: 正常，统计失败
    - Open: 熔断，快速失败
    - Half-Open: 尝试恢复
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: int = 60,
        half_open_max_calls: int = 3
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self.state = CircuitBreakerState(name=name, failure_threshold=failure_threshold)
        self._lock = threading.Lock()
        self._half_open_calls = 0

    def call(self, func: Callable, *args, **kwargs) -> Any:
        """执行带熔断保护的调用"""
        with self._lock:
            if self.state.state == "open":
                if time.time() - self.state.last_failure_time >= self.recovery_timeout:
                    self.state.state = "half_open"
                    self._half_open_calls = 0
                else:
                    raise CircuitBreakerOpen(f"Circuit breaker '{self.name}' is OPEN")

            if self.state.state == "half_open":
                if self._half_open_calls >= self.half_open_max_calls:
                    raise CircuitBreakerOpen(f"Circuit breaker '{self.name}' half_open limit reached")
                self._half_open_calls += 1

        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise

    def _on_success(self):
        """记录成功"""
        with self._lock:
            self.state.success_count += 1
            if self.state.state == "half_open" and self.state.success_count >= self.half_open_max_calls:
                self.state.state = "closed"
                self.state.failure_count = 0
                self.state.success_count = 0

    def _on_failure(self):
        """记录失败"""
        with self._lock:
            self.state.failure_count += 1
            self.state.last_failure_time = time.time()
            if self.state.state == "half_open":
                self.state.state = "open"
            elif self.state.failure_count >= self.failure_threshold:
                self.state.state = "open"

    def get_state(self) -> Dict:
        """获取熔断器状态"""
        return {
            'name': self.state.name,
            'state': self.state.state,
            'failure_count': self.state.failure_count,
            'success_count': self.state.success_count,
            'last_failure_time': self.state.last_failure_time
        }


class CircuitBreakerOpen(Exception):
    """熔断器开启异常"""
    pass


class StructuredLogger:
    """
    结构化日志记录器

    特点:
    - JSON格式输出
    - 上下文追踪
    - 分类筛选
    - 多输出目标
    """

    def __init__(self, name: str, level: int = LogLevel.INFO.value):
        self.name = name
        self.level = level
        self.handlers: List[logging.Handler] = []
        self._context: Dict = {}

        # 创建默认控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        ))
        self.add_handler(console_handler)

    def add_handler(self, handler: logging.Handler):
        """添加日志处理器"""
        handler.set_name(self.name)
        self.handlers.append(handler)

    def set_context(self, **kwargs):
        """设置日志上下文"""
        self._context.update(kwargs)

    def clear_context(self):
        """清除日志上下文"""
        self._context = {}

    def _format_message(self, level: str, message: str, **kwargs) -> str:
        """格式化日志消息"""
        log_data = {
            'timestamp': datetime.now().isoformat(),
            'logger': self.name,
            'level': level,
            'message': message,
            **self._context,
            **kwargs
        }
        return json.dumps(log_data, ensure_ascii=False, default=str)

    def debug(self, message: str, **kwargs):
        """调试日志"""
        if self.level <= LogLevel.DEBUG.value:
            for h in self.handlers:
                h.emit(logging.LogRecord(
                    self.name, logging.DEBUG, message, 0,
                    self._format_message('DEBUG', message, **kwargs), (), None
                ))

    def info(self, message: str, **kwargs):
        """信息日志"""
        if self.level <= LogLevel.INFO.value:
            for h in self.handlers:
                h.emit(logging.LogRecord(
                    self.name, logging.INFO, message, 0,
                    self._format_message('INFO', message, **kwargs), (), None
                ))

    def warning(self, message: str, **kwargs):
        """警告日志"""
        if self.level <= LogLevel.WARNING.value:
            for h in self.handlers:
                h.emit(logging.LogRecord(
                    self.name, logging.WARNING, message, 0,
                    self._format_message('WARNING', message, **kwargs), (), None
                ))

    def error(self, message: str, error: Exception = None, **kwargs):
        """错误日志"""
        if self.level <= LogLevel.ERROR.value:
            stack = traceback.format_exc() if error else ""
            for h in self.handlers:
                h.emit(logging.LogRecord(
                    self.name, logging.ERROR, message, 0,
                    self._format_message('ERROR', message, error=str(error), stack_trace=stack, **kwargs), (), None
                ))

    def critical(self, message: str, error: Exception = None, **kwargs):
        """严重错误日志"""
        if self.level <= LogLevel.CRITICAL.value:
            stack = traceback.format_exc() if error else ""
            for h in self.handlers:
                h.emit(logging.LogRecord(
                    self.name, logging.CRITICAL, message, 0,
                    self._format_message('CRITICAL', message, error=str(error), stack_trace=stack, **kwargs), (), None
                ))


class ErrorHandler:
    """
    统一错误处理器

    功能:
    - 自动重试
    - 熔断器
    - 错误分类
    - 告警触发
    """

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0
    ):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base

        self._circuit_breakers: Dict[str, CircuitBreaker] = {}
        self._error_counts: Dict[str, int] = defaultdict(int)
        self._error_history: deque = deque(maxlen=1000)
        self._lock = threading.Lock()

        # 告警回调
        self.on_error: Callable = None
        self.on_circuit_breaker_open: Callable = None

    def add_circuit_breaker(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: int = 60
    ):
        """添加熔断器"""
        self._circuit_breakers[name] = CircuitBreaker(
            name=name,
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout
        )

    def get_circuit_breaker(self, name: str) -> Optional[CircuitBreaker]:
        """获取熔断器"""
        return self._circuit_breakers.get(name)

    def retry_on_exception(
        self,
        max_retries: int = None,
        exceptions: Tuple = (Exception,),
        base_delay: float = None
    ):
        """
        重试装饰器

        用法:
        @error_handler.retry_on_exception(max_retries=3, exceptions=(ConnectionError,))
        def my_function():
            pass
        """
        max_retries = max_retries or self.max_retries
        base_delay = base_delay or self.base_delay

        def decorator(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                last_exception = None
                for attempt in range(max_retries + 1):
                    try:
                        return func(*args, **kwargs)
                    except exceptions as e:
                        last_exception = e
                        if attempt < max_retries:
                            delay = min(
                                base_delay * (self.exponential_base ** attempt),
                                self.max_delay
                            )
                            time.sleep(delay)
                        else:
                            self._record_error(func.__name__, e)

                if last_exception:
                    raise last_exception

            return wrapper
        return decorator

    def call_with_circuit_breaker(
        self,
        breaker_name: str,
        func: Callable,
        *args,
        **kwargs
    ) -> Any:
        """使用熔断器调用"""
        breaker = self._circuit_breakers.get(breaker_name)
        if not breaker:
            return func(*args, **kwargs)

        try:
            return breaker.call(func, *args, **kwargs)
        except CircuitBreakerOpen as e:
            self._record_error(f"circuit_breaker:{breaker_name}", e)
            if self.on_circuit_breaker_open:
                self.on_circuit_breaker_open(breaker_name, str(e))
            raise

    def _record_error(self, operation: str, error: Exception):
        """记录错误"""
        with self._lock:
            self._error_counts[operation] += 1
            self._error_history.append({
                'timestamp': datetime.now().isoformat(),
                'operation': operation,
                'error_type': type(error).__name__,
                'error_message': str(error)
            })

    def get_error_stats(self) -> Dict:
        """获取错误统计"""
        with self._lock:
            return {
                'error_counts': dict(self._error_counts),
                'total_errors': len(self._error_history),
                'recent_errors': list(self._error_history)[-10:],
                'circuit_breakers': {
                    name: cb.get_state()
                    for name, cb in self._circuit_breakers.items()
                }
            }

    def classify_error(self, error: Exception) -> ErrorCategory:
        """分类错误"""
        error_str = str(error).lower()

        if any(kw in error_str for kw in ['timeout', 'connection', 'network', 'dns']):
            return ErrorCategory.NETWORK
        elif any(kw in error_str for kw in ['auth', 'login', 'password', 'token']):
            return ErrorCategory.AUTHENTICATION
        elif any(kw in error_str for kw in ['validation', 'invalid', 'format']):
            return ErrorCategory.VALIDATION
        elif any(kw in error_str for kw in ['rate', 'limit', 'quota']):
            return ErrorCategory.RATE_LIMIT
        elif any(kw in error_str for kw in ['broker', 'order', 'trade']):
            return ErrorCategory.BROKER
        else:
            return ErrorCategory.UNKNOWN


class TradeLogger:
    """
    交易专用日志记录器

    继承 StructuredLogger，添加交易特定功能
    """

    def __init__(self, name: str = "trading"):
        self.logger = StructuredLogger(name)
        self._trade_context = {}

    def set_trade_context(
        self,
        account_id: str = None,
        broker_id: str = None,
        strategy: str = None,
        mode: str = None
    ):
        """设置交易上下文"""
        if account_id:
            self._trade_context['account_id'] = account_id
        if broker_id:
            self._trade_context['broker_id'] = broker_id
        if strategy:
            self._trade_context['strategy'] = strategy
        if mode:
            self._trade_context['mode'] = mode

        self.logger.set_context(**self._trade_context)

    def log_order_submit(
        self,
        order_id: str,
        code: str,
        side: str,
        price: float,
        shares: int,
        order_type: str = "limit"
    ):
        """记录订单提交"""
        self.logger.info(
            "Order submitted",
            event="order_submit",
            order_id=order_id,
            code=code,
            side=side,
            price=price,
            shares=shares,
            order_type=order_type
        )

    def log_order_fill(
        self,
        order_id: str,
        code: str,
        side: str,
        price: float,
        shares: int,
        commission: float
    ):
        """记录订单成交"""
        self.logger.info(
            "Order filled",
            event="order_fill",
            order_id=order_id,
            code=code,
            side=side,
            price=price,
            shares=shares,
            amount=price * shares,
            commission=commission
        )

    def log_order_cancel(
        self,
        order_id: str,
        code: str,
        reason: str = ""
    ):
        """记录订单撤销"""
        self.logger.info(
            "Order cancelled",
            event="order_cancel",
            order_id=order_id,
            code=code,
            reason=reason
        )

    def log_order_reject(
        self,
        order_id: str,
        code: str,
        reason: str
    ):
        """记录订单拒绝"""
        self.logger.error(
            "Order rejected",
            event="order_reject",
            order_id=order_id,
            code=code,
            reason=reason
        )

    def log_trade_error(
        self,
        operation: str,
        code: str,
        error: Exception,
        context: Dict = None
    ):
        """记录交易错误"""
        self.logger.error(
            f"Trade error: {operation}",
            event="trade_error",
            operation=operation,
            code=code,
            error=str(error),
            context=context or {}
        )

    def log_risk_alert(
        self,
        alert_type: str,
        level: str,
        message: str,
        details: Dict = None
    ):
        """记录风险告警"""
        log_func = self.logger.warning if level == "WARNING" else self.logger.error
        log_func(
            f"Risk alert: {message}",
            event="risk_alert",
            alert_type=alert_type,
            level=level,
            details=details or {}
        )


class ErrorRecoveryManager:
    """
    错误恢复管理器

    针对不同错误类型自动执行恢复策略
    """

    def __init__(self, error_handler: ErrorHandler):
        self.error_handler = error_handler
        self._recovery_strategies: Dict[ErrorCategory, Callable] = {}

        # 注册默认恢复策略
        self._register_default_strategies()

    def _register_default_strategies(self):
        """注册默认恢复策略"""

        # 网络错误: 指数退避重试
        def network_recovery(operation: str, func: Callable, *args, **kwargs):
            time.sleep(2 ** self.error_handler._error_counts.get(operation, 0))
            return func(*args, **kwargs)

        # 频率限制: 等待后重试
        def rate_limit_recovery(operation: str, func: Callable, *args, **kwargs):
            time.sleep(60)  # 等待1分钟
            return func(*args, **kwargs)

        self._recovery_strategies[ErrorCategory.NETWORK] = network_recovery
        self._recovery_strategies[ErrorCategory.RATE_LIMIT] = rate_limit_recovery

    def register_recovery(
        self,
        category: ErrorCategory,
        strategy: Callable
    ):
        """注册恢复策略"""
        self._recovery_strategies[category] = strategy

    def execute_with_recovery(
        self,
        operation: str,
        func: Callable,
        *args,
        **kwargs
    ) -> Any:
        """执行带恢复的调用"""
        try:
            return func(*args, **kwargs)
        except Exception as e:
            category = self.error_handler.classify_error(e)
            strategy = self._recovery_strategies.get(category)

            if strategy:
                self.error_handler.logger.info(
                    f"Applying recovery strategy for {category.value}",
                    operation=operation
                )
                return strategy(operation, func, *args, **kwargs)
            else:
                raise


def demo():
    """演示函数"""
    print("=" * 60)
    print("Enhanced Error Handler Demo")
    print("=" * 60)

    # 1. 结构化日志
    print("\n[1. Structured Logger]")
    logger = StructuredLogger('demo')
    logger.info("Test message", code="600519", action="buy")

    # 2. 重试装饰器
    print("\n[2. Retry Decorator]")
    error_handler = ErrorHandler(max_retries=3, base_delay=0.1)

    call_count = {'attempt': 0}

    @error_handler.retry_on_exception(max_retries=3, exceptions=(ConnectionError,))
    def unreliable_function():
        call_count['attempt'] += 1
        if call_count['attempt'] < 3:
            raise ConnectionError("Simulated connection error")
        return "Success!"

    result = unreliable_function()
    print(f"  Result: {result} (attempts: {call_count['attempt']})")

    # 3. 熔断器
    print("\n[3. Circuit Breaker]")
    error_handler.add_circuit_breaker('test_api', failure_threshold=3, recovery_timeout=5)

    breaker = error_handler.get_circuit_breaker('test_api')
    print(f"  Initial state: {breaker.get_state()['state']}")

    # 4. 交易日志
    print("\n[4. Trade Logger]")
    trade_logger = TradeLogger()
    trade_logger.set_trade_context(account_id="ACC001", broker_id="SIM", strategy="MACD")
    trade_logger.log_order_submit("ORD001", "600519", "buy", 1800.0, 100)
    trade_logger.log_order_fill("ORD001", "600519", "buy", 1800.0, 100, 5.4)
    trade_logger.log_risk_alert("drawdown", "WARNING", "Drawdown exceeded 10%", {'drawdown': 0.12})

    # 5. 错误统计
    print("\n[5. Error Statistics]")
    stats = error_handler.get_error_stats()
    print(f"  Error counts: {stats['error_counts']}")
    print(f"  Circuit breakers: {list(stats['circuit_breakers'].keys())}")


if __name__ == '__main__':
    demo()