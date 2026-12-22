"""
熔断器测试
测试 CircuitBreaker 类的基本行为
"""
import pytest
import time
from data.akshare_data import CircuitBreaker, CircuitState, _get_circuit_breaker, reset_circuit_breakers, get_circuit_breaker_status


class TestCircuitBreaker:
    """CircuitBreaker 熔断器测试"""
    
    def test_initial_state(self):
        """测试初始状态为 CLOSED"""
        cb = CircuitBreaker(name="test")
        assert cb.state == CircuitState.CLOSED
        assert cb.can_execute() is True
    
    def test_opens_after_threshold(self):
        """测试失败达到阈值后转为 OPEN"""
        cb = CircuitBreaker(failure_threshold=3, name="test")
        
        # 前两次失败不触发熔断
        cb.record_failure()
        assert cb.state == CircuitState.CLOSED
        assert cb.can_execute() is True
        
        cb.record_failure()
        assert cb.state == CircuitState.CLOSED
        assert cb.can_execute() is True
        
        # 第三次失败触发熔断
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        assert cb.can_execute() is False
    
    def test_half_open_after_timeout(self):
        """测试 OPEN 状态超时后转为 HALF_OPEN"""
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=0.1, name="test")
        
        # 触发熔断
        cb.record_failure()
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        
        # 等待恢复超时
        time.sleep(0.15)
        assert cb.state == CircuitState.HALF_OPEN
        assert cb.can_execute() is True
    
    def test_success_resets_failure_count(self):
        """测试成功调用重置失败计数"""
        cb = CircuitBreaker(failure_threshold=3, name="test")
        
        cb.record_failure()
        cb.record_failure()
        assert cb._failure_count == 2
        
        cb.record_success()
        assert cb._failure_count == 0
    
    def test_half_open_success_closes(self):
        """测试 HALF_OPEN 状态下成功调用转为 CLOSED"""
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=0.1, name="test")
        
        # 触发熔断并等待恢复
        cb.record_failure()
        cb.record_failure()
        cb.record_failure()
        time.sleep(0.15)
        
        # 处于 HALF_OPEN 状态
        assert cb.state == CircuitState.HALF_OPEN
        
        # 成功调用
        cb.record_success()
        assert cb.state == CircuitState.CLOSED
    
    def test_half_open_failure_reopens(self):
        """测试 HALF_OPEN 状态下失败调用重新转为 OPEN"""
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=0.1, name="test")
        
        # 触发熔断并等待恢复
        cb.record_failure()
        cb.record_failure()
        cb.record_failure()
        time.sleep(0.15)
        
        # 处于 HALF_OPEN 状态
        assert cb.state == CircuitState.HALF_OPEN
        
        # 失败调用，重新熔断
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
    
    def test_half_open_max_calls(self):
        """测试 HALF_OPEN 状态下的最大调用限制"""
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=0.1, half_open_max_calls=2, name="test")
        
        # 触发熔断并等待恢复
        cb.record_failure()
        cb.record_failure()
        cb.record_failure()
        time.sleep(0.15)
        
        # 两次调用通过
        assert cb.can_execute() is True
        cb._half_open_calls = 1
        assert cb.can_execute() is True
        cb._half_open_calls = 2
        assert cb.can_execute() is False
    
    def test_get_stats(self):
        """测试获取统计信息"""
        cb = CircuitBreaker(failure_threshold=3, name="my_source")
        
        cb.record_failure()
        cb.record_failure()
        
        stats = cb.get_stats()
        assert stats["name"] == "my_source"
        assert stats["state"] == "closed"
        assert stats["failure_count"] == 2


class TestCircuitBreakerGlobalFunctions:
    """测试全局熔断器管理函数"""

    def test_reset_circuit_breaker_resets_state(self):
        """测试 reset() 方法重置熔断器状态"""
        cb = CircuitBreaker(failure_threshold=3, name="test_reset")
        cb.record_failure()
        cb.record_failure()
        cb.record_failure()

        assert cb.state == CircuitState.OPEN
        cb.reset()
        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 0
        assert cb._last_failure_time is None

    def test_reset_circuit_breakers_resets_all(self):
        """测试 reset_circuit_breakers() 重置所有熔断器"""
        cb1 = _get_circuit_breaker("source1")
        cb2 = _get_circuit_breaker("source2")

        # Default failure_threshold is 5, so need 5 failures to OPEN
        for _ in range(5):
            cb1.record_failure()
        for _ in range(5):
            cb2.record_failure()

        assert cb1.state == CircuitState.OPEN
        assert cb2.state == CircuitState.OPEN

        reset_circuit_breakers()

        assert cb1.state == CircuitState.CLOSED
        assert cb1._failure_count == 0
        assert cb2.state == CircuitState.CLOSED
        assert cb2._failure_count == 0

    def test_get_circuit_breaker_status_returns_all(self):
        """测试 get_circuit_breaker_status() 返回所有熔断器状态"""
        _get_circuit_breaker("source_a")
        _get_circuit_breaker("source_b")

        status = get_circuit_breaker_status()

        assert "source_a" in status
        assert "source_b" in status
        assert status["source_a"]["state"] == "closed"
        assert status["source_b"]["state"] == "closed"

    def test_get_circuit_breaker_status_after_failures(self):
        """测试 get_circuit_breaker_status() 在故障后显示正确状态"""
        cb = _get_circuit_breaker("source_c")
        cb.record_failure()
        cb.record_failure()

        status = get_circuit_breaker_status()

        assert status["source_c"]["failure_count"] == 2
        assert status["source_c"]["state"] == "closed"
