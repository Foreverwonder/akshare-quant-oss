"""
统一熔断器模块测试 (P7-21)

测试合并后的 circuit_breaker.py 模块，验证:
1. 两个原模块的功能全部保留
2. 向后兼容 (旧导入路径仍然有效)
3. 统一 API 正确工作
"""
import pytest
import time
from datetime import datetime, time as dt_time

# ── 新模块导入 ──
from core.risk.circuit_breaker import (
    MarketCircuitBreaker,
    MarketCircuitBreakerManager,
    MarketCircuitState,
    MarketState,                   # 别名
    CircuitBreakerType,
    CircuitBreakerConfig,
    CircuitBreakerEvent,
    PriceData,
    MarketCircuitStatus,
    CircuitBreakerMixin,
    CircuitBreakerExecutor,
    DataSourceCircuitBreaker,
    DataSourceCircuitState,
    CircuitState,                  # 别名
    get_market_circuit_breaker,
    reset_market_circuit_breaker,
    _data_source_breakers,
    reset_data_source_breakers,
    get_data_source_breaker_status,
)

# ── 旧导入路径兼容性 ──
from core.risk.market_circuit_breaker import (
    MarketCircuitBreaker as MCBOld,
    MarketState as MarketStateOld,
    CircuitBreakerType as CircuitBreakerTypeOld,
    CircuitBreakerConfig as CircuitBreakerConfigOld,
    get_market_circuit_breaker as get_old,
    reset_market_circuit_breaker as reset_old,
)


# ═══════════════════════════════════════════════════
# P7-21 新增测试: 向后兼容
# ═══════════════════════════════════════════════════

class TestBackwardCompatibility:
    """测试旧导入路径仍然可用 (P7-21 新增)"""

    def test_market_circuit_breaker_same_class(self):
        """旧路径和新路径指向同一个类"""
        assert MarketCircuitBreaker is MCBOld

    def test_market_state_alias(self):
        """MarketState 是 MarketCircuitState 的别名"""
        assert MarketState is MarketCircuitState
        assert MarketState.NORMAL == MarketCircuitState.NORMAL

    def test_circuit_breaker_type_same(self):
        """CircuitBreakerType 从旧路径导入也相同"""
        assert CircuitBreakerType is CircuitBreakerTypeOld

    def test_config_same(self):
        """CircuitBreakerConfig 从旧路径导入也相同"""
        assert CircuitBreakerConfig is CircuitBreakerConfigOld

    def test_state_alias_is_identical(self):
        """CircuitState 别名指向 DataSourceCircuitState"""
        assert CircuitState is DataSourceCircuitState


# ═══════════════════════════════════════════════════
# P7-21 新增测试: 统一后的 MarketCircuitBreaker
# ═══════════════════════════════════════════════════

class TestUnifiedMarketCircuitBreaker:
    """测试统一后的 MarketCircuitBreaker 核心功能 (P7-21 新增)"""

    def setup_method(self):
        reset_market_circuit_breaker()
        MarketCircuitBreaker._instance = None
        config = CircuitBreakerConfig(
            trading_hours=(datetime.min.time(), datetime.max.time()),
        )
        self.breaker = MarketCircuitBreaker(config=config)

    def test_initial_state(self):
        assert self.breaker.market_state == MarketCircuitState.NORMAL
        assert self.breaker.is_circuit_broken is False

    def test_state_and_market_state_same(self):
        """state 和 market_state 属性返回相同值"""
        assert self.breaker.state == self.breaker.market_state

    def test_price_drop_triggers_circuit_break(self):
        self.breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        assert self.breaker.is_circuit_broken is True

    def test_can_buy_returns_tuple(self):
        """can_buy 返回 (bool, str) 兼容原 market_circuit_breaker.py"""
        ok, reason = self.breaker.can_buy()
        assert isinstance(ok, bool)
        assert isinstance(reason, str)

    def test_can_sell_in_circuit_break(self):
        self.breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        ok, reason = self.breaker.can_sell()
        assert ok is True
        assert "允许卖出" in reason

    def test_can_buy_blocked_in_circuit_break(self):
        self.breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        ok, reason = self.breaker.can_buy()
        assert ok is False
        assert "熔断" in reason

    def test_disabled_circuit_breaker(self):
        config = CircuitBreakerConfig(enabled=False)
        breaker = MarketCircuitBreaker(config=config)
        breaker.update_market_data('000001', current_price=500, prev_close=1000)
        ok, _ = breaker.can_buy()
        assert ok is True

    def test_price_spike_triggers(self):
        breaker = MarketCircuitBreaker(CircuitBreakerConfig(
            price_spike_threshold=0.09,
            trading_hours=(datetime.min.time(), datetime.max.time()),
        ))
        breaker.update_market_data('000001', current_price=2000, prev_close=1800)
        assert breaker.is_circuit_broken is True

    def test_circuit_break_auto_recovery(self):
        config = CircuitBreakerConfig(
            cooldown_minutes=0,
            trading_hours=(datetime.min.time(), datetime.max.time()),
        )
        breaker = MarketCircuitBreaker(config=config)
        breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        assert breaker.is_circuit_broken is True
        # 更新数据触发恢复检查
        breaker.update_market_data('600519', current_price=1750, prev_close=1750)
        assert breaker.state == MarketCircuitState.NORMAL

    def test_reset_clears_all(self):
        self.breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        assert self.breaker.is_circuit_broken is True
        self.breaker.reset()
        assert self.breaker.market_state == MarketCircuitState.NORMAL
        assert self.breaker.is_circuit_broken is False

    def test_limit_up_detection(self):
        is_limit_up, msg = self.breaker.check_limit_up('600519', 110, 100)
        assert is_limit_up is True
        assert "涨停" in msg

    def test_limit_down_detection(self):
        is_limit_down, msg = self.breaker.check_limit_down('600519', 90, 100)
        assert is_limit_down is True
        assert "跌停" in msg

    def test_check_and_update_with_price_data(self):
        """测试 check_and_update (原 circuit_breaker.py 接口)"""
        pd = PriceData(
            code='600519',
            current_price=1700,
            previous_close=1800,
            open_price=1790,
            high_price=1800,
            low_price=1690,
            timestamp=datetime.now(),
        )
        status = self.breaker.check_and_update('600519', price_data=pd)
        assert isinstance(status, MarketCircuitStatus)
        assert status.state == MarketCircuitState.CIRCUIT_BREAK

    def test_is_trading_hours(self):
        # 24-hour config 已在 setup_method 中设置
        assert self.breaker.is_trading_hours() is True

    def test_get_circuit_break_remaining_time(self):
        config = CircuitBreakerConfig(
            cooldown_minutes=10,
            trading_hours=(datetime.min.time(), datetime.max.time()),
        )
        breaker = MarketCircuitBreaker(config=config)
        # 非熔断状态返回 None
        assert breaker.get_circuit_break_remaining_time() is None
        # 触发熔断
        breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        remaining = breaker.get_circuit_break_remaining_time()
        assert remaining is not None
        assert 0 <= remaining <= 10




# === P7-21 新增测试: MarketCircuitBreakerManager ===

class TestMarketCircuitBreakerManager:
    def setup_method(self):
        self.mgr = MarketCircuitBreakerManager(CircuitBreakerConfig(
            trading_hours=(datetime.min.time(), datetime.max.time()),
        ))

    def test_create_and_get_breaker(self):
        b = self.mgr.get_breaker('600519')
        assert b is not None
        assert isinstance(b, MarketCircuitBreaker)

    def test_can_buy_and_can_sell(self):
        assert self.mgr.can_buy('600519') is True
        assert self.mgr.can_sell('600519') is True

    def test_reset_all(self):
        b = self.mgr.get_breaker('600519')
        b.update_market_data('600519', current_price=1700, prev_close=1800)
        assert b.is_circuit_broken is True
        self.mgr.reset_all()
        assert b.market_state == MarketCircuitState.NORMAL

    def test_remove_breaker(self):
        self.mgr.get_breaker('600519')
        self.mgr.remove_breaker('600519')
        assert '600519' not in self.mgr._breakers

    def test_get_all_stats(self):
        self.mgr.get_breaker('600519')
        self.mgr.get_breaker('000001')
        stats = self.mgr.get_all_stats()
        assert '600519' in stats
        assert '000001' in stats


# === P7-21 新增测试: DataSourceCircuitBreaker ===

class TestDataSourceCircuitBreaker:
    def test_initial_state_closed(self):
        cb = DataSourceCircuitBreaker(name='test')
        assert cb.state == DataSourceCircuitState.CLOSED
        assert cb.can_execute() is True

    def test_opens_after_threshold(self):
        cb = DataSourceCircuitBreaker(failure_threshold=3, name='test')
        cb.record_failure()
        cb.record_failure()
        assert cb.state == DataSourceCircuitState.CLOSED
        cb.record_failure()
        assert cb.state == DataSourceCircuitState.OPEN
        assert cb.can_execute() is False

    def test_half_open_after_timeout(self):
        cb = DataSourceCircuitBreaker(failure_threshold=3, recovery_timeout=0.1, name='test')
        cb.record_failure(); cb.record_failure(); cb.record_failure()
        assert cb.state == DataSourceCircuitState.OPEN
        time.sleep(0.15)
        assert cb.state == DataSourceCircuitState.HALF_OPEN
        assert cb.can_execute() is True

    def test_success_resets_failure_count(self):
        cb = DataSourceCircuitBreaker(failure_threshold=3, name='test')
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        assert cb._failure_count == 0

    def test_half_open_success_closes(self):
        cb = DataSourceCircuitBreaker(failure_threshold=3, recovery_timeout=0.1, name='test')
        cb.record_failure(); cb.record_failure(); cb.record_failure()
        time.sleep(0.15)
        assert cb.state == DataSourceCircuitState.HALF_OPEN
        cb.record_success()
        assert cb.state == DataSourceCircuitState.CLOSED

    def test_half_open_failure_reopens(self):
        cb = DataSourceCircuitBreaker(failure_threshold=3, recovery_timeout=0.1, name='test')
        cb.record_failure(); cb.record_failure(); cb.record_failure()
        time.sleep(0.15)
        assert cb.state == DataSourceCircuitState.HALF_OPEN
        cb.record_failure()
        assert cb.state == DataSourceCircuitState.OPEN

    def test_reset_method(self):
        cb = DataSourceCircuitBreaker(failure_threshold=2, name='test')
        cb.record_failure()
        cb.record_failure()
        assert cb.state == DataSourceCircuitState.OPEN
        cb.reset()
        assert cb.state == DataSourceCircuitState.CLOSED

    def test_get_stats(self):
        cb = DataSourceCircuitBreaker(name='my_source')
        cb.record_failure()
        stats = cb.get_stats()
        assert stats['name'] == 'my_source'
        assert stats['failure_count'] == 1

    def test_half_open_max_calls(self):
        cb = DataSourceCircuitBreaker(failure_threshold=3, recovery_timeout=0.1, half_open_max_calls=2, name='test')
        cb.record_failure(); cb.record_failure(); cb.record_failure()
        time.sleep(0.15)
        cb._half_open_calls = 1
        assert cb.can_execute() is True
        cb._half_open_calls = 2
        assert cb.can_execute() is False


# === P7-21 新增测试: Integration ===

class TestIntegration:
    def test_singleton_pattern(self):
        MarketCircuitBreaker._instance = None
        b1 = get_market_circuit_breaker()
        b2 = get_market_circuit_breaker()
        assert b1 is b2

    def test_reset_clears_all_state(self):
        config = CircuitBreakerConfig(
            cooldown_minutes=0,
            trading_hours=(datetime.min.time(), datetime.max.time()),
        )
        MarketCircuitBreaker._instance = None
        b = MarketCircuitBreaker(config=config)
        b.update_market_data('600519', current_price=1700, prev_close=1800)
        assert b.is_circuit_broken is True
        reset_market_circuit_breaker()
        assert b.market_state == MarketCircuitState.NORMAL

    def test_events_carry_trigger_type(self):
        breaker = MarketCircuitBreaker(CircuitBreakerConfig(
            trading_hours=(datetime.min.time(), datetime.max.time()),
        ))
        breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        events = breaker.get_events()
        assert len(events) > 0
        assert events[-1].event_type == CircuitBreakerType.PRICE_DROP

    def test_limit_up_streak_triggers(self):
        config = CircuitBreakerConfig(
            limit_up_streak=3,
            trading_hours=(datetime.min.time(), datetime.max.time()),
        )
        breaker = MarketCircuitBreaker(config)
        for i in range(3):
            is_limit, _ = breaker.check_limit_up('600519', 110 + i, 100)
            assert is_limit is True
        assert breaker.is_circuit_broken is True

    def test_limit_down_streak_triggers(self):
        config = CircuitBreakerConfig(
            limit_down_streak=3,
            trading_hours=(datetime.min.time(), datetime.max.time()),
        )
        breaker = MarketCircuitBreaker(config)
        for i in range(3):
            is_limit, _ = breaker.check_limit_down('600519', 90 - i, 100)
            assert is_limit is True
        assert breaker.is_circuit_broken is True

    def test_update_market_index_high_volatility(self):
        """大盘指数小幅下跌触发高波动预警（未达熔断阈值）"""
        breaker = MarketCircuitBreaker(CircuitBreakerConfig(
            trading_hours=(datetime.min.time(), datetime.max.time()),
        ))
        breaker.update_market_index(2900, 3000)  # 3.33% drop => high volatility
        assert breaker.market_state == MarketCircuitState.HIGH_VOLATILITY

    def test_update_market_index_no_trigger(self):
        """大盘指数微跌不触发任何警报"""
        breaker = MarketCircuitBreaker(CircuitBreakerConfig(
            trading_hours=(datetime.min.time(), datetime.max.time()),
        ))
        breaker.update_market_index(2995, 3000)  # 0.17% drop below threshold
        assert breaker.market_state == MarketCircuitState.NORMAL

    def test_check_and_update_without_price_getter_raises(self):
        breaker = MarketCircuitBreaker()
        with pytest.raises(ValueError):
            breaker.check_and_update('600519')

    def test_intraday_volatility_triggers(self):
        breaker = MarketCircuitBreaker(CircuitBreakerConfig(
            volatility_circuit_threshold=0.03,
            trading_hours=(datetime.min.time(), datetime.max.time()),
        ))
        breaker.update_market_data('600519', current_price=105, prev_close=100, high=105, low=95)
        assert breaker.is_circuit_broken is True

    def test_disabled_allows_all(self):
        config = CircuitBreakerConfig(enabled=False)
        breaker = MarketCircuitBreaker(config)
        breaker.update_market_data('600519', current_price=500, prev_close=1800)
        can_buy, _ = breaker.can_buy()
        assert can_buy is True
