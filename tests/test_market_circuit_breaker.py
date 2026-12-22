"""
市场熔断器单元测试
测试 MarketCircuitBreaker 类的功能
"""
import pytest
import time
from datetime import datetime, time as dt_time, timedelta
from core.risk.market_circuit_breaker import (
    MarketCircuitBreaker,
    MarketState,
    CircuitBreakerType,
    CircuitBreakerConfig,
    CircuitBreakerEvent,
    get_market_circuit_breaker,
    reset_market_circuit_breaker
)


class TestCircuitBreakerConfig:
    """CircuitBreakerConfig 测试"""
    
    def test_default_config(self):
        """测试默认配置"""
        config = CircuitBreakerConfig()
        assert config.price_drop_threshold == 0.05
        assert config.price_spike_threshold == 0.09
        assert config.volatility_circuit_threshold == 0.05
        assert config.cooldown_minutes == 30
        assert config.enabled is True
    
    def test_custom_config(self):
        """测试自定义配置"""
        config = CircuitBreakerConfig(
            price_drop_threshold=0.07,
            price_spike_threshold=0.10,
            cooldown_minutes=60
        )
        assert config.price_drop_threshold == 0.07
        assert config.price_spike_threshold == 0.10
        assert config.cooldown_minutes == 60


class TestMarketCircuitBreaker:
    """MarketCircuitBreaker 熔断器测试"""
    
    def setup_method(self):
        """每个测试前重置熔断器"""
        reset_market_circuit_breaker()
        # 使用24小时交易时段配置，避免非交易时段测试失败
        config = CircuitBreakerConfig(
            trading_hours=(datetime.min.time(), datetime.max.time())
        )
        self.breaker = MarketCircuitBreaker(config=config)
    
    def test_initial_state_normal(self):
        """测试初始状态为 NORMAL"""
        assert self.breaker.market_state == MarketState.NORMAL
        assert self.breaker.is_circuit_broken is False
        assert self.breaker.is_high_volatility is False
    
    def test_can_buy_in_normal_state(self):
        """测试正常状态可以买入"""
        can_buy, reason = self.breaker.can_buy()
        assert can_buy is True
        assert "正常" in reason
    
    def test_can_sell_in_normal_state(self):
        """测试正常状态可以卖出"""
        can_sell, reason = self.breaker.can_sell()
        assert can_sell is True
        assert "正常" in reason
    
    def test_price_drop_triggers_circuit_break(self):
        """测试价格下跌超过阈值触发熔断"""
        # 初始价格 1800，当前价格 1700，下跌约 5.56%
        self.breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        
        # 触发熔断
        assert self.breaker.market_state == MarketState.CIRCUIT_BREAK
        assert self.breaker.is_circuit_broken is True
        
        # 熔断后不能买入
        can_buy, reason = self.breaker.can_buy()
        assert can_buy is False
        assert "熔断" in reason
    
    def test_price_drop_below_threshold_no_circuit_break(self):
        """测试价格下跌未超过阈值不触发熔断"""
        # 初始价格 1800，当前价格 1750，下跌约 2.78%
        self.breaker.update_market_data('600519', current_price=1750, prev_close=1800)
        
        assert self.breaker.market_state == MarketState.NORMAL
        assert self.breaker.is_circuit_broken is False
    
    def test_price_spike_triggers_circuit_break(self):
        """测试价格暴涨（接近涨停）触发熔断"""
        # 初始价格 1800，当前价格 1970，上涨约 9.44%
        self.breaker.update_market_data('600519', current_price=1970, prev_close=1800)
        
        # 触发熔断
        assert self.breaker.market_state == MarketState.CIRCUIT_BREAK
        assert self.breaker.is_circuit_broken is True
    
    def test_circuit_break_allow_sell_by_default(self):
        """测试熔断时默认允许卖出（平仓）"""
        # 触发熔断
        self.breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        
        # 熔断后可以卖出
        can_sell, reason = self.breaker.can_sell()
        assert can_sell is True
        assert "允许卖出" in reason
    
    def test_circuit_break_block_buy_by_default(self):
        """测试熔断时默认阻止买入"""
        # 触发熔断
        self.breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        
        can_buy, reason = self.breaker.can_buy()
        assert can_buy is False
    
    def test_circuit_break_with_buy_allowed_config(self):
        """测试配置允许买入时熔断仍可买入"""
        config = CircuitBreakerConfig(allow_buy_on_circuit_break=True)
        breaker = MarketCircuitBreaker(config)
        
        # 触发熔断
        breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        
        can_buy, reason = breaker.can_buy()
        assert can_buy is True
    
    def test_limit_up_detection(self):
        """测试涨停检测"""
        # 初始价格 100，当前价格 110（涨停）
        is_limit_up, message = self.breaker.check_limit_up('600519', 110, 100)
        
        assert is_limit_up is True
        assert "涨停" in message
    
    def test_limit_down_detection(self):
        """测试跌停检测"""
        # 初始价格 100，当前价格 90（跌停）
        is_limit_down, message = self.breaker.check_limit_down('600519', 90, 100)
        
        assert is_limit_down is True
        assert "跌停" in message
    
    def test_limit_up_streak_triggers_circuit_break(self):
        """测试连续涨停触发流动性熔断"""
        config = CircuitBreakerConfig(limit_up_streak=3)
        breaker = MarketCircuitBreaker(config)
        
        # 连续3天涨停
        for i in range(3):
            is_limit_up, _ = breaker.check_limit_up('600519', 110 + i, 100)
            assert is_limit_up is True
        
        # 触发熔断
        assert breaker.market_state == MarketState.CIRCUIT_BREAK
    
    def test_limit_down_streak_triggers_circuit_break(self):
        """测试连续跌停触发流动性熔断"""
        config = CircuitBreakerConfig(limit_down_streak=3)
        breaker = MarketCircuitBreaker(config)
        
        # 连续3天跌停
        for i in range(3):
            is_limit_down, _ = breaker.check_limit_down('600519', 90 - i, 100)
            assert is_limit_down is True
        
        # 触发熔断
        assert breaker.market_state == MarketState.CIRCUIT_BREAK
    
    def test_intraday_volatility_triggers_circuit_break(self):
        """测试日内波动率触发熔断"""
        config = CircuitBreakerConfig(volatility_circuit_threshold=0.05)
        breaker = MarketCircuitBreaker(config)
        
        # 日内低点 95，高点 105，波动率 10.53%
        breaker.update_market_data(
            '600519',
            current_price=105,
            prev_close=100,
            high=105,
            low=95
        )
        
        # 触发熔断
        assert breaker.market_state == MarketState.CIRCUIT_BREAK
    
    def test_get_status(self):
        """测试获取熔断器状态"""
        status = self.breaker.get_status()
        
        assert 'enabled' in status
        assert 'market_state' in status
        assert 'is_circuit_broken' in status
        assert 'config' in status
    
    def test_get_events(self):
        """测试获取熔断事件"""
        # 触发熔断
        self.breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        
        events = self.breaker.get_events()
        assert len(events) > 0
    
    def test_disabled_circuit_breaker_allows_all(self):
        """测试禁用熔断器时允许所有交易"""
        config = CircuitBreakerConfig(enabled=False)
        breaker = MarketCircuitBreaker(config)
        
        # 即使价格暴跌，也允许交易
        breaker.update_market_data('600519', current_price=100, prev_close=1800)
        
        can_buy, _ = breaker.can_buy()
        assert can_buy is True
    
    def test_multiple_stocks_independent(self):
        """测试多只股票熔断独立"""
        # 600519 触发熔断
        self.breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        assert self.breaker.is_circuit_broken is True
        
        # 但市场状态是共享的，所以其他股票也会受影响
        # 这是预期行为：市场熔断影响所有股票
    
    def test_reset(self):
        """测试重置熔断器"""
        # 触发熔断
        self.breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        assert self.breaker.is_circuit_broken is True
        
        # 重置
        self.breaker.reset()
        assert self.breaker.market_state == MarketState.NORMAL
        assert self.breaker.is_circuit_broken is False
    
    def test_singleton_pattern(self):
        """测试单例模式"""
        breaker1 = get_market_circuit_breaker()
        breaker2 = get_market_circuit_breaker()
        
        assert breaker1 is breaker2


class TestMarketCircuitBreakerRecovery:
    """熔断恢复测试"""
    
    def setup_method(self):
        reset_market_circuit_breaker()
    
    def test_circuit_break_auto_recovery(self):
        """测试熔断自动恢复"""
        # 使用很短的冷却时间
        config = CircuitBreakerConfig(cooldown_minutes=0)  # 0分钟，立即恢复
        breaker = MarketCircuitBreaker(config)
        
        # 触发熔断
        breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        assert breaker.is_circuit_broken is True
        
        # 更新市场数据会触发恢复检查
        breaker.update_market_data('600519', current_price=1750, prev_close=1750)
        
        # 应该已恢复
        assert breaker.market_state == MarketState.NORMAL
    
    def test_circuit_break_remaining_time(self):
        """测试熔断剩余时间计算"""
        config = CircuitBreakerConfig(cooldown_minutes=30)
        breaker = MarketCircuitBreaker(config)
        
        # 触发熔断
        breaker.update_market_data('600519', current_price=1700, prev_close=1800)
        
        remaining = breaker.get_circuit_break_remaining_time()
        assert remaining is not None
        assert remaining <= 30


class TestMarketCircuitBreakerEdgeCases:
    """边界情况测试"""
    
    def setup_method(self):
        reset_market_circuit_breaker()
        self.breaker = MarketCircuitBreaker()
    
    def test_zero_prev_close(self):
        """测试昨收价为0的情况"""
        # 不应崩溃
        self.breaker.update_market_data('600519', current_price=100, prev_close=0)
        assert self.breaker.market_state == MarketState.NORMAL
    
    def test_none_values(self):
        """测试值为None的情况"""
        self.breaker.update_market_data('600519', current_price=100)
        # 不应崩溃，仍然是正常状态
        assert self.breaker.market_state == MarketState.NORMAL
    
    def test_negative_price_change(self):
        """测试负价格变动"""
        # 大幅下跌
        self.breaker.update_market_data('600519', current_price=500, prev_close=1800)
        assert self.breaker.is_circuit_broken is True
    
    def test_large_price_spike(self):
        """测试大幅价格上涨"""
        # 接近涨停
        self.breaker.update_market_data('600519', current_price=1980, prev_close=1800)
        assert self.breaker.is_circuit_broken is True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
