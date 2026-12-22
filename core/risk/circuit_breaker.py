"""
统一熔断器模块 (Unified Circuit Breaker Module)

合并自:
  - core/risk/circuit_breaker.py (原 per-stock 熔断器 + 交易执行集成)
  - core/risk/market_circuit_breaker.py (原市场级熔断器 + 涨跌停检测 + 单例)

功能:
  1. 单票价格波动监控 (drop/spike/volatility)
  2. 涨跌停检测与连续涨跌停流动性枯竭预警
  3. 大盘指数监控
  4. 熔断事件历史记录
  5. 交易执行器集成 (Mixin + Executor wrapper)
  6. 数据源 API 熔断器 (CLOSED/OPEN/HALF_OPEN 模式)
  7. 多股票管理器 + 全局单例
  8. 冷却自动恢复

所有旧导入路径保持向后兼容:
  from core.risk.circuit_breaker import MarketCircuitBreaker  # ✓
  from core.risk.market_circuit_breaker import MarketCircuitBreaker  # ✓
  from core.risk import MarketCircuitBreaker  # ✓
  from data.akshare_data import CircuitBreaker  # ✓ (保持不变)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, time as _time
from enum import Enum
from typing import Dict, List, Optional, Callable, Tuple, Any, TYPE_CHECKING
import threading
import time as _time_module

if TYPE_CHECKING:
    from trading.executor import TradingExecutor

# ──────────────────────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────────────────────

class MarketCircuitState(Enum):
    """熔断器状态 (统一名称, 兼容原 MarketCircuitState 和 MarketState)"""
    NORMAL = "normal"
    HIGH_VOLATILITY = "high_volatility"
    CIRCUIT_BREAK = "circuit_break"


# 别名: 兼容原 market_circuit_breaker.py 的 MarketState
MarketState = MarketCircuitState


class CircuitBreakerType(Enum):
    """熔断触发类型"""
    PRICE_DROP = "price_drop"       # 价格下跌熔断
    PRICE_SPIKE = "price_spike"     # 价格暴涨熔断(涨停)
    VOLATILITY = "volatility"       # 波动率熔断
    LIQUIDITY = "liquidity"         # 流动性熔断(涨跌停)


class DataSourceCircuitState(Enum):
    """数据源 API 熔断器状态"""
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


# 别名: 兼容原 data.akshare_data.py 的 CircuitState
CircuitState = DataSourceCircuitState


# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CircuitBreakerConfig:
    """
    统一熔断器配置 (合并两个原模块的所有字段)
    """
    # --- 价格变动阈值 ---
    drop_threshold: float = 0.05       # 日内跌幅阈值 (5%)  — 原 circuit_breaker.py
    price_drop_threshold: float = 0.05  # 下跌熔断阈值 (5%)  — 原 market_circuit_breaker.py
    rise_threshold: float = 0.10       # 日内涨幅阈值 (10%)  — 原 circuit_breaker.py
    price_spike_threshold: float = 0.09  # 暴涨熔断阈值 (9%) — 原 market_circuit_breaker.py

    # --- 波动率阈值 ---
    high_volatility_threshold: float = 0.03  # 高波动阈值 (3%) — 原 circuit_breaker.py
    volatility_threshold: float = 0.03       # 预警波动率 (3%)  — 原 market_circuit_breaker.py
    volatility_multiplier: float = 3.0       # 波动率倍数阈值    — 原 circuit_breaker.py
    volatility_circuit_threshold: float = 0.05  # 熔断波动率 (5%) — 原 market_circuit_breaker.py

    # --- 流动性 (涨跌停) ---
    limit_up_streak: int = 3     # 连续涨停触发熔断次数  — 原 market_circuit_breaker.py
    limit_down_streak: int = 3   # 连续跌停触发熔断次数  — 原 market_circuit_breaker.py

    # --- 冷却/恢复 ---
    cooldown_seconds: int = 300   # 冷却时间 (秒)  — 原 circuit_breaker.py
    cooldown_minutes: int = 30    # 冷却时间 (分钟) — 原 market_circuit_breaker.py (优先级)

    # --- 检查窗口 ---
    check_window_minutes: int = 5  # 波动率检查窗口 (原 circuit_breaker.py)
    high_volatility_window: int = 5  # 高波动升级窗口 (分钟) (原 market_circuit_breaker.py)

    # --- 交易时段 ---
    trading_hours: Tuple[_time, _time] = field(default_factory=lambda: (_time(9, 30), _time(15, 0)))

    # --- 启用/开关 ---
    enabled: bool = True

    # --- 熔断后允许的操作 ---
    allow_sell_on_circuit_break: bool = True   # 熔断时允许卖出(平仓)
    allow_buy_on_circuit_break: bool = False   # 熔断时禁止买入


# ──────────────────────────────────────────────────────────────
# Data Classes
# ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PriceData:
    """价格数据 (兼容原 circuit_breaker.py)"""
    code: str
    current_price: float
    previous_close: float
    open_price: float
    high_price: float
    low_price: float
    timestamp: datetime


@dataclass
class MarketCircuitStatus:
    """熔断器状态信息 (兼容原 circuit_breaker.py 的 MarketCircuitStatus)"""
    state: MarketCircuitState
    code: str
    price_change_pct: float
    volatility: float
    blocked_orders: int
    last_triggered: Optional[datetime]
    trigger_reason: str


@dataclass
class CircuitBreakerEvent:
    """熔断事件记录 (兼容原 market_circuit_breaker.py)"""
    timestamp: str
    event_type: CircuitBreakerType
    market_state: MarketCircuitState
    trigger_value: float
    threshold: float
    message: str
    code: Optional[str] = None


# ──────────────────────────────────────────────────────────────
# Unified MarketCircuitBreaker (合并两个同名类)
# ──────────────────────────────────────────────────────────────

class MarketCircuitBreaker:
    """
    统一市场熔断器
    
    合并了两个原模块的功能:
    - Per-stock 价格波动监控与交易执行集成 (原 circuit_breaker.py)
    - 涨跌停检测、流动性枯竭预警、大盘指数监控、事件日志 (原 market_circuit_breaker.py)

    使用示例:
    ```python
    breaker = MarketCircuitBreaker(config=CircuitBreakerConfig())

    # 更新价格数据
    breaker.update_market_data('600519', current_price=1700, prev_close=1800)

    # 检查是否允许交易
    ok, reason = breaker.can_buy()
    ```
    """

    # 全局单例 (来自原 market_circuit_breaker.py)
    _instance: Optional['MarketCircuitBreaker'] = None
    _lock = threading.RLock()

    def __init__(
        self,
        config: Optional[CircuitBreakerConfig] = None,
        price_getter: Optional[Callable[[str], PriceData]] = None,
    ):
        self._config = config or CircuitBreakerConfig()
        self._price_getter = price_getter

        # 状态 (统一)
        self._state = MarketCircuitState.NORMAL
        self._state_lock = threading.RLock()

        # 价格追踪 — dict 风格 (原 market_circuit_breaker.py 兼容)
        self._price_data: Dict[str, Dict] = {}

        # 涨跌停计数
        self._limit_streak: Dict[str, Dict] = {}

        # 事件日志 (原 market_circuit_breaker.py)
        self._events: List[CircuitBreakerEvent] = []

        # 熔断/高波动时间
        self._circuit_break_start: Optional[datetime] = None
        self._high_volatility_start: Optional[datetime] = None

        # Per-stock 风格字段 (原 circuit_breaker.py)
        self._price_cache: Dict[str, List[float]] = {}
        self._blocked_orders = 0
        self._last_triggered: Optional[datetime] = None
        self._trigger_reason = ""
        self._circuit_start_time: Optional[datetime] = None

        # 线程安全
        self._data_lock = threading.RLock()

        # 单例注册 (原 market_circuit_breaker.py 行为)
        with MarketCircuitBreaker._lock:
            MarketCircuitBreaker._instance = self

    # ── classmethod / 单例 ──

    @classmethod
    def get_instance(cls) -> 'MarketCircuitBreaker':
        """获取全局单例 (原 market_circuit_breaker.py)"""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    # ── Properties (来自两个原模块) ──

    @property
    def config(self) -> CircuitBreakerConfig:
        return self._config

    @property
    def state(self) -> MarketCircuitState:
        with self._state_lock:
            return self._state

    @property
    def market_state(self) -> MarketCircuitState:
        """别名: 兼容原 market_circuit_breaker.py 的 market_state"""
        return self.state

    @property
    def is_circuit_broken(self) -> bool:
        with self._state_lock:
            return self._state == MarketCircuitState.CIRCUIT_BREAK

    @property
    def is_high_volatility(self) -> bool:
        with self._state_lock:
            return self._state == MarketCircuitState.HIGH_VOLATILITY

    # ── 核心: can_buy / can_sell ──

    def can_buy(self, code: Optional[str] = None) -> Tuple[bool, str]:
        """
        检查是否可以买入
        
        Returns:
            Tuple[bool, str]: (可以买入, 原因) — 兼容 market_circuit_breaker.py
        """
        if not self._config.enabled:
            return True, "熔断器未启用"

        with self._state_lock:
            if self._state == MarketCircuitState.CIRCUIT_BREAK:
                if self._config.allow_buy_on_circuit_break:
                    return True, "熔断中但允许买入"
                remaining = self.get_circuit_break_remaining_time()
                return False, f"市场熔断中，剩余冷却时间约{remaining}分钟"

            if not self.is_trading_hours():
                return False, "非交易时段"

            if self._state == MarketCircuitState.HIGH_VOLATILITY:
                return True, "高波动预警，建议谨慎"

            return True, "正常"

    def can_sell(self, code: Optional[str] = None) -> Tuple[bool, str]:
        """
        检查是否可以卖出 — 始终允许卖出平仓
        """
        if not self._config.enabled:
            return True, "熔断器未启用"

        with self._state_lock:
            if self._state == MarketCircuitState.CIRCUIT_BREAK:
                if self._config.allow_sell_on_circuit_break:
                    return True, "熔断中但允许卖出（平仓）"
                remaining = self.get_circuit_break_remaining_time()
                return False, f"市场熔断中，剩余冷却时间约{remaining}分钟"

            return True, "正常"

    # 兼容原 circuit_breaker.py 的 bool-only 接口
    def can_buy_simple(self, code: str) -> bool:
        ok, _ = self.can_buy(code)
        return ok

    def can_sell_simple(self, code: str) -> bool:
        ok, _ = self.can_sell(code)
        return ok

    # ── 数据更新 ──

    def update_market_data(
        self,
        code: str,
        current_price: float,
        prev_close: Optional[float] = None,
        open_price: Optional[float] = None,
        high: Optional[float] = None,
        low: Optional[float] = None,
    ) -> bool:
        """
        更新单票市场数据 (原 market_circuit_breaker.py)
        
        Returns:
            bool: 是否触发了状态变化
        """
        if not self._config.enabled:
            return False

        with self._data_lock:
            if code not in self._price_data:
                self._price_data[code] = {}

            self._price_data[code]['current'] = current_price
            if prev_close is not None:
                self._price_data[code]['prev_close'] = prev_close
            if open_price is not None:
                self._price_data[code]['open'] = open_price
            if high is not None:
                self._price_data[code]['high'] = high
            if low is not None:
                self._price_data[code]['low'] = low

            return self._check_and_update_state(
                code,
                current_price=current_price,
                prev_close=prev_close,
            )

    def update_market_index(self, index_value: float, prev_index_value: float) -> bool:
        """更新大盘指数数据"""
        if not self._config.enabled:
            return False

        with self._data_lock:
            return self._check_and_update_state(
                '__market_index__',
                current_price=index_value,
                prev_close=prev_index_value,
            )

    def check_and_update(
        self,
        code: str,
        price_data: Optional[PriceData] = None,
    ) -> MarketCircuitStatus:
        """
        检查并更新熔断器状态 (原 circuit_breaker.py check_and_update 接口)
        """
        if price_data is None:
            if self._price_getter is None:
                raise ValueError("price_getter not set and price_data not provided")
            price_data = self._price_getter(code)

        # 也用 dict 风格更新
        self.update_market_data(
            code,
            current_price=price_data.current_price,
            prev_close=price_data.previous_close,
            open_price=price_data.open_price,
            high=price_data.high_price,
            low=price_data.low_price,
        )

        return self._evaluate_state(code, price_data)

    # ── 涨跌停检测 (原 market_circuit_breaker.py) ──

    def check_limit_up(self, code: str, current_price: float, prev_close: float) -> Tuple[bool, str]:
        """检查是否涨停"""
        if prev_close == 0:
            return False, ""

        change_pct = (current_price - prev_close) / prev_close
        limit_threshold = 0.099

        if change_pct >= limit_threshold:
            if code not in self._limit_streak:
                self._limit_streak[code] = {'limit_up_count': 0, 'limit_down_count': 0}

            self._limit_streak[code]['limit_up_count'] += 1
            self._limit_streak[code]['limit_down_count'] = 0

            streak = self._limit_streak[code]['limit_up_count']

            if streak >= self._config.limit_up_streak:
                message = f"连续{streak}天涨停，流动性枯竭预警"
                self._record_event(
                    code, MarketCircuitState.NORMAL, MarketCircuitState.HIGH_VOLATILITY,
                    CircuitBreakerType.LIQUIDITY, streak,
                    self._config.limit_up_streak, message,
                )
                self._trigger_circuit_break(
                    code, CircuitBreakerType.LIQUIDITY, streak,
                    self._config.limit_up_streak, message,
                )

            return True, f"涨停（涨幅{change_pct:.2%}）"

        if code in self._limit_streak:
            self._limit_streak[code]['limit_up_count'] = 0

        return False, ""

    def check_limit_down(self, code: str, current_price: float, prev_close: float) -> Tuple[bool, str]:
        """检查是否跌停"""
        if prev_close == 0:
            return False, ""

        change_pct = (current_price - prev_close) / prev_close
        limit_threshold = -0.099

        if change_pct <= limit_threshold:
            if code not in self._limit_streak:
                self._limit_streak[code] = {'limit_up_count': 0, 'limit_down_count': 0}

            self._limit_streak[code]['limit_down_count'] += 1
            self._limit_streak[code]['limit_up_count'] = 0

            streak = self._limit_streak[code]['limit_down_count']

            if streak >= self._config.limit_down_streak:
                message = f"连续{streak}天跌停，流动性枯竭预警"
                self._record_event(
                    code, MarketCircuitState.NORMAL, MarketCircuitState.HIGH_VOLATILITY,
                    CircuitBreakerType.LIQUIDITY, streak,
                    self._config.limit_down_streak, message,
                )
                self._trigger_circuit_break(
                    code, CircuitBreakerType.LIQUIDITY, streak,
                    self._config.limit_down_streak, message,
                )

            return True, f"跌停（跌幅{abs(change_pct):.2%}）"

        if code in self._limit_streak:
            self._limit_streak[code]['limit_down_count'] = 0

        return False, ""

    # ── 内部评估 (合并两个模块的逻辑) ──

    def _check_and_update_state(
        self,
        code: str,
        current_price: Optional[float] = None,
        prev_close: Optional[float] = None,
    ) -> bool:
        """检查并更新市场状态 (来自原 market_circuit_breaker.py)"""
        if code not in self._price_data and current_price is None:
            return False

        price_data = self._price_data.get(code, {})

        if current_price is None:
            current_price = price_data.get('current')
        if prev_close is None:
            prev_close = price_data.get('prev_close')

        if current_price is None or prev_close is None or prev_close == 0:
            return False

        price_change_pct = (current_price - prev_close) / prev_close

        if code not in self._limit_streak:
            self._limit_streak[code] = {'limit_up_count': 0, 'limit_down_count': 0}

        prev_state = self._state
        state_changed = False

        with self._state_lock:
            # 检查恢复
            if self._state == MarketCircuitState.CIRCUIT_BREAK:
                if self._should_recover():
                    self._recover_from_circuit_break()
                    state_changed = False  # 恢复不触发事件记录

            if self._state != MarketCircuitState.CIRCUIT_BREAK:
                triggered = False
                trigger_type = None
                trigger_value = 0.0
                threshold = 0.0
                message = ""

                # 1. 价格下跌熔断
                if price_change_pct <= -self._config.price_drop_threshold:
                    triggered = True
                    trigger_type = CircuitBreakerType.PRICE_DROP
                    trigger_value = price_change_pct
                    threshold = self._config.price_drop_threshold
                    message = f"价格下跌{abs(price_change_pct):.2%}，超过阈值{abs(threshold):.2%}"

                # 2. 价格暴涨熔断
                elif price_change_pct >= self._config.price_spike_threshold:
                    triggered = True
                    trigger_type = CircuitBreakerType.PRICE_SPIKE
                    trigger_value = price_change_pct
                    threshold = self._config.price_spike_threshold
                    message = f"价格暴涨{price_change_pct:.2%}，接近涨停"

                # 3. 日内波动率
                if not triggered:
                    high = price_data.get('high')
                    low = price_data.get('low')
                    if high is not None and low is not None and low > 0:
                        intraday_volatility = (high - low) / low
                        if intraday_volatility >= self._config.volatility_circuit_threshold:
                            triggered = True
                            trigger_type = CircuitBreakerType.VOLATILITY
                            trigger_value = intraday_volatility
                            threshold = self._config.volatility_circuit_threshold
                            message = f"日内波动率{intraday_volatility:.2%}超过阈值{threshold:.2%}"

                if triggered:
                    self._trigger_circuit_break(code, trigger_type, trigger_value, threshold, message)
                    state_changed = True

                # 4. 高波动预警
                elif self._state == MarketCircuitState.NORMAL:
                    if abs(price_change_pct) >= self._config.volatility_threshold:
                        self._set_high_volatility()
                        state_changed = True

        if state_changed and prev_state != self._state:
            self._record_event(
                code, prev_state, self._state,
                trigger_type, trigger_value, threshold, message,
            )

        return state_changed

    def _evaluate_state(self, code: str, price_data: PriceData) -> MarketCircuitStatus:
        """评估状态 (来自原 circuit_breaker.py, 适配统一逻辑)"""
        with self._state_lock:
            # 冷却恢复
            if self._state == MarketCircuitState.CIRCUIT_BREAK:
                if self._last_triggered:
                    elapsed = (datetime.now() - self._last_triggered).total_seconds()
                    cooldown = self._config.cooldown_minutes * 60
                    if elapsed >= cooldown:
                        self._state = MarketCircuitState.NORMAL
                        self._trigger_reason = ""

            price_change_pct = self._calculate_price_change(price_data)
            volatility = self._calculate_volatility(code, price_data.current_price)
            self._assess_market_conditions(code, price_data, price_change_pct, volatility)

            return self._create_status(code, price_data)

    def _calculate_price_change(self, price_data: PriceData) -> float:
        if price_data.previous_close <= 0:
            return 0.0
        return (price_data.current_price - price_data.previous_close) / price_data.previous_close

    def _calculate_volatility(self, code: str, current_price: float) -> float:
        if code not in self._price_cache:
            self._price_cache[code] = []

        self._price_cache[code].append(current_price)
        max_prices = self._config.check_window_minutes
        if len(self._price_cache[code]) > max_prices:
            self._price_cache[code] = self._price_cache[code][-max_prices:]

        prices = self._price_cache[code]
        if len(prices) < 2:
            return 0.0

        returns = []
        for i in range(1, len(prices)):
            if prices[i - 1] > 0:
                returns.append((prices[i] - prices[i - 1]) / prices[i - 1])

        if not returns:
            return 0.0

        mean = sum(returns) / len(returns)
        variance = sum((r - mean) ** 2 for r in returns) / len(returns)
        return variance ** 0.5

    def _assess_market_conditions(
        self,
        code: str,
        price_data: PriceData,
        price_change_pct: float,
        volatility: float,
    ) -> None:
        """评估市场条件 (来自原 circuit_breaker.py, 但尊重统一状态)"""
        # 避免覆盖来自 _check_and_update_state 的 CIRCUIT_BREAK
        if self._state == MarketCircuitState.CIRCUIT_BREAK:
            return

        if price_change_pct <= -self._config.drop_threshold:
            self._trigger_circuit_break(
                code,
                CircuitBreakerType.PRICE_DROP,
                price_change_pct,
                self._config.drop_threshold,
                f"跌幅超限: {price_change_pct:.2%} < -{self._config.drop_threshold:.2%}",
            )
            return

        if price_change_pct >= self._config.rise_threshold:
            self._trigger_circuit_break(
                code,
                CircuitBreakerType.PRICE_SPIKE,
                price_change_pct,
                self._config.rise_threshold,
                f"涨幅超限(涨停): {price_change_pct:.2%} >= {self._config.rise_threshold:.2%}",
            )
            return

        if abs(price_change_pct) >= self._config.high_volatility_threshold:
            if self._state == MarketCircuitState.NORMAL:
                self._state = MarketCircuitState.HIGH_VOLATILITY
                self._trigger_reason = f"高波动: {price_change_pct:.2%}"
        else:
            if self._state == MarketCircuitState.HIGH_VOLATILITY:
                self._state = MarketCircuitState.NORMAL
                self._trigger_reason = ""

    # ── 状态管理 ──

    def _should_recover(self) -> bool:
        if self._circuit_break_start is None:
            return True
        elapsed_minutes = (datetime.now() - self._circuit_break_start).total_seconds() / 60
        return elapsed_minutes >= self._config.cooldown_minutes

    def _recover_from_circuit_break(self) -> None:
        self._state = MarketCircuitState.NORMAL
        self._circuit_break_start = None
        self._high_volatility_start = None
        for code in self._limit_streak:
            self._limit_streak[code] = {'limit_up_count': 0, 'limit_down_count': 0}

    def _trigger_circuit_break(
        self,
        code: str,
        trigger_type: CircuitBreakerType,
        trigger_value: float,
        threshold: float,
        message: str,
    ) -> None:
        self._state = MarketCircuitState.CIRCUIT_BREAK
        self._circuit_break_start = datetime.now()
        self._high_volatility_start = None
        self._last_triggered = datetime.now()
        self._trigger_reason = message
        self._circuit_start_time = datetime.now()

    def _set_high_volatility(self) -> None:
        if self._high_volatility_start is None:
            self._high_volatility_start = datetime.now()

        elapsed_minutes = (datetime.now() - self._high_volatility_start).total_seconds() / 60

        if elapsed_minutes >= self._config.high_volatility_window:
            self._state = MarketCircuitState.CIRCUIT_BREAK
            self._circuit_break_start = datetime.now()
        else:
            self._state = MarketCircuitState.HIGH_VOLATILITY

    def _record_event(
        self,
        code: str,
        from_state: MarketCircuitState,
        to_state: MarketCircuitState,
        trigger_type: Optional[CircuitBreakerType] = None,
        trigger_value: float = 0,
        threshold: float = 0,
        message: str = "",
    ) -> None:
        event = CircuitBreakerEvent(
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            event_type=trigger_type or CircuitBreakerType.VOLATILITY,
            market_state=to_state,
            trigger_value=trigger_value,
            threshold=threshold,
            message=message or f"状态变更: {from_state.value} -> {to_state.value}",
            code=code if code != '__market_index__' else None,
        )

        with self._data_lock:
            self._events.append(event)
            if len(self._events) > 1000:
                self._events = self._events[-500:]

    def _create_status(self, code: str, price_data: PriceData) -> MarketCircuitStatus:
        price_change_pct = self._calculate_price_change(price_data)
        volatility = self._calculate_volatility(code, price_data.current_price)

        return MarketCircuitStatus(
            state=self._state,
            code=code,
            price_change_pct=price_change_pct,
            volatility=volatility,
            blocked_orders=self._blocked_orders,
            last_triggered=self._last_triggered,
            trigger_reason=self._trigger_reason,
        )

    # ── 公共查询 ──

    def is_trading_hours(self) -> bool:
        """检查是否在交易时段内"""
        now = datetime.now().time()
        start, end = self._config.trading_hours
        return start <= now <= end

    def get_circuit_break_remaining_time(self) -> Optional[int]:
        """获取熔断剩余时间（分钟）"""
        with self._state_lock:
            if self._state != MarketCircuitState.CIRCUIT_BREAK:
                return None
            if self._circuit_break_start is None:
                return self._config.cooldown_minutes
            elapsed = (datetime.now() - self._circuit_break_start).total_seconds() / 60
            remaining = max(0, self._config.cooldown_minutes - elapsed)
            return int(remaining)

    def get_status(self, code: str = "", price_data: Optional[PriceData] = None) -> Dict:
        """
        获取熔断器状态 (兼容两种调用方式)
        - 无 code: 返回全局状态 (原 market_circuit_breaker.py)
        - 有 code + price_data: 返回 MarketCircuitStatus (原 circuit_breaker.py)
        """
        if code and price_data is not None:
            return self._create_status(code, price_data)

        with self._state_lock:
            status = {
                'enabled': self._config.enabled,
                'market_state': self._state.value,
                'is_circuit_broken': self._state == MarketCircuitState.CIRCUIT_BREAK,
                'is_high_volatility': self._state == MarketCircuitState.HIGH_VOLATILITY,
                'is_trading_hours': self.is_trading_hours(),
                'can_buy': self.can_buy()[0],
                'can_sell': self.can_sell()[0],
                'circuit_break_remaining_minutes': self.get_circuit_break_remaining_time(),
                'config': {
                    'price_drop_threshold': self._config.price_drop_threshold,
                    'price_spike_threshold': self._config.price_spike_threshold,
                    'volatility_circuit_threshold': self._config.volatility_circuit_threshold,
                    'cooldown_minutes': self._config.cooldown_minutes,
                },
            }

            limit_streaks = {}
            for cd, streak in self._limit_streak.items():
                if streak['limit_up_count'] > 0 or streak['limit_down_count'] > 0:
                    limit_streaks[cd] = streak
            status['limit_streaks'] = limit_streaks

            return status

    def get_events(self, limit: int = 100) -> List[CircuitBreakerEvent]:
        """获取最近的熔断事件"""
        with self._data_lock:
            return self._events[-limit:]

    def get_stats(self) -> Dict:
        """获取统计信息 (兼容原 circuit_breaker.py + market_circuit_breaker.py)"""
        with self._state_lock:
            return {
                "state": self._state.value,
                "blocked_orders": self._blocked_orders,
                "last_triggered": self._last_triggered.isoformat() if self._last_triggered else None,
                "trigger_reason": self._trigger_reason,
                "circuit_duration": (
                    (datetime.now() - self._circuit_start_time).total_seconds()
                    if self._circuit_start_time and self._state == MarketCircuitState.CIRCUIT_BREAK
                    else 0
                ),
            }

    def reset(self) -> None:
        """重置熔断器"""
        with self._state_lock:
            self._state = MarketCircuitState.NORMAL
            self._circuit_break_start = None
            self._high_volatility_start = None
            self._blocked_orders = 0
            self._last_triggered = None
            self._trigger_reason = ""
            self._circuit_start_time = None

        with self._data_lock:
            self._limit_streak.clear()
            self._events.clear()
            self._price_cache.clear()


# ──────────────────────────────────────────────────────────────
# MarketCircuitBreakerManager (原 circuit_breaker.py)
# ──────────────────────────────────────────────────────────────

class MarketCircuitBreakerManager:
    """
    市场熔断器管理器 — 管理多只股票的熔断器
    """

    def __init__(self, config: Optional[CircuitBreakerConfig] = None):
        self._config = config or CircuitBreakerConfig()
        self._breakers: Dict[str, MarketCircuitBreaker] = {}
        self._lock = threading.Lock()

    def get_breaker(self, code: str) -> MarketCircuitBreaker:
        with self._lock:
            if code not in self._breakers:
                self._breakers[code] = MarketCircuitBreaker(config=self._config)
            return self._breakers[code]

    def can_buy(self, code: str) -> bool:
        return self.get_breaker(code).can_buy_simple(code)

    def can_sell(self, code: str) -> bool:
        return self.get_breaker(code).can_sell_simple(code)

    def check_and_update(self, code: str, price_data: Optional[PriceData] = None) -> MarketCircuitStatus:
        return self.get_breaker(code).check_and_update(code, price_data)

    def reset_all(self) -> None:
        with self._lock:
            for breaker in self._breakers.values():
                breaker.reset()

    def get_all_stats(self) -> Dict[str, Dict]:
        with self._lock:
            return {code: breaker.get_stats() for code, breaker in self._breakers.items()}

    def remove_breaker(self, code: str) -> None:
        with self._lock:
            if code in self._breakers:
                del self._breakers[code]


# ──────────────────────────────────────────────────────────────
# CircuitBreakerMixin (原 circuit_breaker.py — 交易执行器集成)
# ──────────────────────────────────────────────────────────────

class CircuitBreakerMixin:
    """
    熔断器混合类 — 为 TradingExecutor 提供市场熔断器功能
    """

    def __init__(
        self,
        circuit_breaker_manager: Optional[MarketCircuitBreakerManager] = None,
        price_getter: Optional[Callable[[str], PriceData]] = None,
    ):
        self._circuit_breaker_manager = circuit_breaker_manager or MarketCircuitBreakerManager()
        self._price_getter = price_getter
        self._last_price_data: Dict[str, PriceData] = {}

    @property
    def circuit_breaker_manager(self) -> MarketCircuitBreakerManager:
        return self._circuit_breaker_manager

    def set_price_getter(self, price_getter: Callable[[str], PriceData]) -> None:
        self._price_getter = price_getter

    def _update_circuit_breaker(self, code: str, price_data: Optional[PriceData] = None) -> MarketCircuitStatus:
        if price_data is None and self._price_getter is not None:
            price_data = self._price_getter(code)
        if price_data is not None:
            self._last_price_data[code] = price_data
            return self._circuit_breaker_manager.check_and_update(code, price_data)
        return self._circuit_breaker_manager.get_breaker(code).get_status(code)

    def check_buy(self, code: str) -> bool:
        return self._circuit_breaker_manager.can_buy(code)

    def check_sell(self, code: str) -> bool:
        return self._circuit_breaker_manager.can_sell(code)

    def get_circuit_status(self, code: str) -> MarketCircuitStatus:
        return self._circuit_breaker_manager.get_breaker(code).get_status(
            code, self._last_price_data.get(code)
        )

    def circuit_breaker_buy(
        self,
        code: str,
        quantity: int,
        price: Optional[float] = None,
        price_data: Optional[PriceData] = None,
    ) -> Tuple[bool, Optional[str], str]:
        status = self._update_circuit_breaker(code, price_data)
        if status.state == MarketCircuitState.CIRCUIT_BREAK:
            return False, None, f"熔断中: {status.trigger_reason}"
        if not self._circuit_breaker_manager.can_buy(code):
            return False, None, "熔断器阻止买入"
        return True, None, "允许买入"

    def circuit_breaker_sell(
        self,
        code: str,
        quantity: int,
        price: Optional[float] = None,
        price_data: Optional[PriceData] = None,
    ) -> Tuple[bool, Optional[str], str]:
        self._update_circuit_breaker(code, price_data)
        return True, None, "允许卖出"


# ──────────────────────────────────────────────────────────────
# CircuitBreakerExecutor (原 circuit_breaker.py — 包装执行器)
# ──────────────────────────────────────────────────────────────

def create_circuit_breaker_executor(
    executor: 'TradingExecutor',
    config: Optional[CircuitBreakerConfig] = None,
    price_getter: Optional[Callable[[str], PriceData]] = None,
) -> 'CircuitBreakerExecutor':
    return CircuitBreakerExecutor(executor, config, price_getter)


class CircuitBreakerExecutor:
    """
    熔断器包装的交易执行器 — 在买入卖出前检查熔断器状态
    """

    def __init__(
        self,
        executor: 'TradingExecutor',
        config: Optional[CircuitBreakerConfig] = None,
        price_getter: Optional[Callable[[str], PriceData]] = None,
    ):
        self._executor = executor
        self._mixin = CircuitBreakerMixin(
            circuit_breaker_manager=MarketCircuitBreakerManager(config=config),
            price_getter=price_getter,
        )

    @property
    def circuit_breaker_manager(self) -> MarketCircuitBreakerManager:
        return self._mixin.circuit_breaker_manager

    def set_price_getter(self, price_getter: Callable[[str], PriceData]) -> None:
        self._mixin.set_price_getter(price_getter)

    def buy(
        self,
        code: str,
        quantity: int,
        price: Optional[float] = None,
        price_data: Optional[PriceData] = None,
    ) -> Optional[str]:
        success, _, msg = self._mixin.circuit_breaker_buy(code, quantity, price, price_data)
        if not success:
            return None
        return self._executor.buy(code, quantity, price)

    def sell(
        self,
        code: str,
        quantity: int,
        price: Optional[float] = None,
        price_data: Optional[PriceData] = None,
    ) -> Optional[str]:
        self._mixin._update_circuit_breaker(code, price_data)
        return self._executor.sell(code, quantity, price)

    def can_buy(self, code: str) -> bool:
        return self._mixin.check_buy(code)

    def can_sell(self, code: str) -> bool:
        return self._mixin.check_sell(code)

    def get_circuit_status(self, code: str) -> MarketCircuitStatus:
        return self._mixin.get_circuit_status(code)

    def check_and_update(self, code: str, price_data: Optional[PriceData] = None) -> MarketCircuitStatus:
        return self._mixin._update_circuit_breaker(code, price_data)

    def reset_circuit_breakers(self) -> None:
        self._mixin.circuit_breaker_manager.reset_all()

    # 代理方法
    def set_journal_path(self, path: str) -> None:
        self._executor.set_journal_path(path)

    def get_positions(self) -> Dict[str, int]:
        return self._executor.get_positions()

    def get_cash(self) -> float:
        return self._executor.get_cash()

    def get_journal_stats(self) -> Dict[str, Any]:
        return self._executor.get_journal_stats()

    def rotate_journal_if_needed(self, archive: bool = True) -> Dict[str, Any]:
        return self._executor.rotate_journal_if_needed(archive)


# ──────────────────────────────────────────────────────────────
# DataSourceCircuitBreaker (数据源 API 熔断器，原 akshare_data.py)
# 这里也提供一份，方便统一导入，但 akshare_data.py 中的保持不变
# ──────────────────────────────────────────────────────────────

class DataSourceCircuitBreaker:
    """
    数据源 API 熔断器 — CLOSED/OPEN/HALF_OPEN 模式
    保护数据源 API 免受持续失败请求的影响
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        half_open_max_calls: int = 3,
        name: str = "default",
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self.name = name

        self._state = DataSourceCircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time: Optional[float] = None
        self._half_open_calls = 0
        self._lock = threading.Lock()

    @property
    def failure_count(self) -> int:
        """Public property for failure count."""
        return self._failure_count

    @property
    def success_count(self) -> int:
        """Public property for success count."""
        return self._success_count

    @property
    def state(self) -> DataSourceCircuitState:
        with self._lock:
            if self._state == DataSourceCircuitState.OPEN:
                if self._last_failure_time is not None:
                    if _time_module.time() - self._last_failure_time >= self.recovery_timeout:
                        self._state = DataSourceCircuitState.HALF_OPEN
                        self._half_open_calls = 0
            return self._state

    def can_execute(self) -> bool:
        with self._lock:
            if self._state == DataSourceCircuitState.CLOSED:
                return True
            elif self._state == DataSourceCircuitState.OPEN:
                if self._last_failure_time is not None:
                    if _time_module.time() - self._last_failure_time >= self.recovery_timeout:
                        self._state = DataSourceCircuitState.HALF_OPEN
                        self._half_open_calls = 0
                        return True
                return False
            elif self._state == DataSourceCircuitState.HALF_OPEN:
                return self._half_open_calls < self.half_open_max_calls
            return False

    def record_success(self) -> None:
        with self._lock:
            self._success_count += 1
            if self._state == DataSourceCircuitState.HALF_OPEN:
                self._state = DataSourceCircuitState.CLOSED
                self._failure_count = 0
                self._half_open_calls = 0
            elif self._state == DataSourceCircuitState.CLOSED:
                self._failure_count = 0

    def record_failure(self) -> None:
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = _time_module.time()
            if self._state == DataSourceCircuitState.HALF_OPEN:
                self._state = DataSourceCircuitState.OPEN
                self._half_open_calls = 0
            elif self._state == DataSourceCircuitState.CLOSED:
                if self._failure_count >= self.failure_threshold:
                    self._state = DataSourceCircuitState.OPEN

    def get_stats(self) -> Dict:
        with self._lock:
            return {
                "name": self.name,
                "state": self._state.value,
                "failure_count": self._failure_count,
                "last_failure_time": self._last_failure_time,
                "half_open_calls": self._half_open_calls,
            }

    def reset(self) -> None:
        with self._lock:
            self._state = DataSourceCircuitState.CLOSED
            self._failure_count = 0
            self._last_failure_time = None
            self._half_open_calls = 0


# 数据源熔断器全局注册 (兼容 akshare_data.py)
_data_source_breakers: Dict[str, DataSourceCircuitBreaker] = {}


def _get_data_source_breaker(source_name: str) -> DataSourceCircuitBreaker:
    if source_name not in _data_source_breakers:
        _data_source_breakers[source_name] = DataSourceCircuitBreaker(name=source_name)
    return _data_source_breakers[source_name]


def reset_data_source_breakers() -> None:
    for cb in _data_source_breakers.values():
        cb.reset()


def get_data_source_breaker_status() -> Dict[str, Dict]:
    return {name: cb.get_stats() for name, cb in _data_source_breakers.items()}


# ──────────────────────────────────────────────────────────────
# 便捷函数 (兼容原 market_circuit_breaker.py)
# ──────────────────────────────────────────────────────────────

def get_market_circuit_breaker() -> MarketCircuitBreaker:
    """获取全局市场熔断器实例"""
    return MarketCircuitBreaker.get_instance()


def reset_market_circuit_breaker() -> None:
    """重置全局市场熔断器"""
    breaker = MarketCircuitBreaker.get_instance()
    breaker.reset()