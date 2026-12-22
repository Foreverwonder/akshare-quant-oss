"""
重试装饰器模块
提供指数退避重试机制，用于网络请求等不稳定操作
"""

import time
import random
import logging
from functools import wraps
from typing import Callable, Tuple, Type, Optional

logger = logging.getLogger(__name__)


class RetryableError(Exception):
    """可重试的错误（临时性错误，如网络超时）"""
    pass


class NonRetryableError(Exception):
    """不可重试的错误（永久性错误，如配置错误）"""
    pass


def is_retryable_exception(exc: Exception) -> bool:
    """
    判断异常是否可重试

    返回 True 表示临时性错误，应该重试
    返回 False 表示永久性错误，不应重试
    """
    # 网络相关临时错误 - 可重试
    retryable_names = (
        'Timeout',
        'ConnectionError',
        'ConnectionReset',
        'ConnectionRefused',
        'HTTPError',  # 5xx 错误
        'SSLError',
        'ProxyError',
        'ChunkedEncodingError',
    )

    # 不可重试的错误 - 4xx 客户端错误
    non_retryable_names = (
        '400',
        '401',
        '403',
        '404',
    )

    exc_name = type(exc).__name__
    exc_str = str(exc)

    # 检查是否是客户端错误（不需要重试）
    for name in non_retryable_names:
        if name in exc_str or name in exc_name:
            return False

    # 检查是否是可重试错误
    for name in retryable_names:
        if name in exc_name:
            return True

    # 默认不重试（保守策略）
    return False


def retry_with_exponential_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter: bool = True,
    retryable_exceptions: Optional[Tuple[Type[Exception], ...]] = None
) -> Callable:
    """
    指数退避重试装饰器

    Args:
        max_retries: 最大重试次数
        base_delay: 基础延迟（秒）
        max_delay: 最大延迟（秒）
        jitter: 是否添加随机抖动
        retryable_exceptions: 可重试的异常类型元组，None 表示自动判断

    Usage:
        @retry_with_exponential_backoff(max_retries=3)
        def fetch_data(url):
            response = requests.get(url)
            return response.json()
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None

            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e

                    # 检查是否应该重试
                    if attempt >= max_retries:
                        logger.warning(
                            f"[{func.__name__}] 达到最大重试次数 {max_retries}，放弃"
                        )
                        raise

                    # 判断是否可重试
                    if retryable_exceptions:
                        should_retry = isinstance(e, retryable_exceptions)
                    else:
                        should_retry = is_retryable_exception(e)

                    if not should_retry:
                        logger.warning(
                            f"[{func.__name__}] 不可重试的错误: {type(e).__name__}: {e}"
                        )
                        raise

                    # 计算延迟
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    if jitter:
                        delay = delay * (0.5 + random.random() * 0.5)

                    logger.warning(
                        f"[{func.__name__}] 第 {attempt + 1} 次尝试失败: "
                        f"{type(e).__name__}: {e}，{delay:.1f}秒后重试..."
                    )
                    time.sleep(delay)

            # 不应该到达这里，但以防万一
            if last_exception:
                raise last_exception

        return wrapper
    return decorator


def retry_on_condition(
    max_retries: int = 3,
    base_delay: float = 1.0,
    condition: Callable[[any], bool] = None
) -> Callable:
    """
    条件重试装饰器 - 根据返回值条件重试

    Args:
        max_retries: 最大重试次数
        base_delay: 基础延迟（秒）
        condition: 返回 False 时重试的函数，None 表示对 None 值重试

    Usage:
        @retry_on_condition(max_retries=3, condition=lambda x: x is not None)
        def fetch_data(url):
            return requests.get(url).json()
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_result = None

            for attempt in range(max_retries + 1):
                result = func(*args, **kwargs)

                # 检查是否需要重试
                should_retry = False
                if condition:
                    should_retry = not condition(result)
                else:
                    should_retry = result is None

                if not should_retry:
                    return result

                last_result = result

                if attempt >= max_retries:
                    logger.warning(
                        f"[{func.__name__}] 达到最大重试次数 {max_retries}，返回最后结果"
                    )
                    return last_result

                delay = base_delay * (2 ** attempt)
                logger.warning(
                    f"[{func.__name__}] 第 {attempt + 1} 次结果不满足条件，"
                    f"{delay:.1f}秒后重试..."
                )
                time.sleep(delay)

            return last_result

        return wrapper
    return decorator


class RetryContext:
    """重试上下文管理器 - 用于需要手动控制的场景"""

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 30.0,
        jitter: bool = True
    ):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.jitter = jitter
        self.attempt = 0
        self.last_exception = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            return True  # 成功，不需要重试

        self.last_exception = exc_val
        return False  # 异常不吞掉

    def should_retry(self) -> bool:
        """检查是否应该重试"""
        if self.attempt >= self.max_retries:
            return False

        if self.last_exception:
            return is_retryable_exception(self.last_exception)
        return False

    def get_delay(self) -> float:
        """获取下一次重试的延迟"""
        delay = min(self.base_delay * (2 ** self.attempt), self.max_delay)
        if self.jitter:
            delay = delay * (0.5 + random.random() * 0.5)
        return delay

    def increment(self):
        """增加重试计数"""
        self.attempt += 1


def demo():
    """演示重试装饰器"""
    import requests

    # 示例1：基础用法
    @retry_with_exponential_backoff(max_retries=3, base_delay=0.5)
    def unstable_request():
        import random
        if random.random() < 0.7:
            raise requests.exceptions.Timeout("模拟超时")
        return {"status": "success"}

    # 示例2：带条件重试
    @retry_on_condition(max_retries=3, condition=lambda x: x and x.get('data'))
    def fetch_with_retry():
        import random
        return {"status": "ok"} if random.random() > 0.7 else None

    print("Retry decorator demo:")
    print("=" * 50)

    # 测试不稳定请求
    success_count = 0
    for i in range(5):
        try:
            result = unstable_request()
            print(f"  Attempt {i+1}: Success - {result}")
            success_count += 1
        except Exception as e:
            print(f"  Attempt {i+1}: Failed - {e}")

    print(f"\nSuccess rate: {success_count}/5")


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    demo()
