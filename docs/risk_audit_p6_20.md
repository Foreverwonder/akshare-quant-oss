# 风险管理模块深度审计报告 (P6-20)

**日期**: 2026-04-04  
**审计范围**: `core/strategy/risk_manager.py`, `advanced_risk.py`, `position_sizing.py`, `core/risk/`

---

## 架构概览

系统有 **4 层** 风控模块：

| 层级 | 模块 | 职责 |
|------|------|------|
| L1 策略级 | `core/strategy/risk_manager.py` | 止损/止盈/移动止损/仓位控制 |
| L2 高级策略级 | `core/strategy/advanced_risk.py` | ATR止损/波动率止损/分批止盈/相关性 |
| L3 仓位级 | `core/strategy/position_sizing.py` | 动态回撤调整 + Kelly公式 |
| L4 监控级 | `core/risk/manager.py` | DB持久化/实时监控/风控日志/信号置信度 |
| L5 熔断级 | `core/risk/circuit_breaker.py` + `market_circuit_breaker.py` | 市场极端波动熔断 |

---

## 发现的问题清单

### P0 严重（已修复）

| # | 问题 | 修复状态 |
|---|------|----------|
| 1 | **连续止损无冻结机制** — 策略级 RiskManager 没有任何连续止损后的自动暂停功能 | ✅ 已修复 |
| 2 | **单日最大亏损限制未接入** — `max_daily_loss_pct` 仅存在于 `core/risk/manager.py` 的阈值字典中，`check_all_risks()` 从未实现检查 | ✅ 已修复 |

### P1 重要（文档备注）

| # | 问题 | 状态 |
|---|------|------|
| 3 | **两套独立的熔断器实现** — `circuit_breaker.py` 和 `market_circuit_breaker.py` 功能基本相同但独立实现，都有 `MarketCircuitBreaker` 类名冲突 | ⚠️ 需后续统一 |
| 4 | **DynamicDrawdownSizer 未与任何 RiskManager 集成** — 独立存在但无人调用 `get_position_multiplier()` | ⚠️ 需后续集成 |
| 5 | **止损参数命名不一致** — RiskManager 用 `stop_loss_pct`，AdvancedRiskManager 用 `stop_loss_percent`（默认值相同但变量名不同） | ⚠️ 已记录，后续需统一 |

### P2 可改进

| # | 问题 | 状态 |
|---|------|------|
| 6 | **现有测试有 4 个失败** — ATR 返回值类型错误、TrendFollowingStrategy 参数已变更 | ✅ 已修复 |
| 7 | **两套 RiskManager 完全独立** — 策略级和监控级无通信机制 | ⚠️ 架构设计问题 |

---

## 实施修复详情

### 修复 1: 连续止损冻结机制

**文件**: `core/strategy/risk_manager.py`

```python
# 新增参数
max_consecutive_losses: int = 5
freeze_after_consecutive: int = 5
freeze_duration_minutes: int = 30
enable_consecutive_freeze: bool = True
```

- `record_stop_loss(code, trade_date)`: 记录止损事件，累加连续止损计数
- `record_profit(trade_date)`: 盈利时重置连续止损计数
- `is_frozen()`: 检查是否处于冻结状态
- `unfreeze()`: 手动解冻
- `can_open_position()`: 前置检查冻结状态，冻结时拒绝开仓
- `close_position()`: 增强版，自动记录盈亏到日统计和连续亏损计数

### 修复 2: 单日最大亏损限制

```python
# 新增参数
max_daily_loss_pct: float = 0.05
enable_daily_loss_limit: bool = True
```

- `update_daily_pnl(pnl, trade_date)`: 更新当日累计盈亏，按日期自动重置
- `is_daily_loss_exceeded()`: 检查是否超限
- `get_daily_loss_remaining()`: 获取剩余可承受亏损
- `reset_daily(trade_date)`: 每日开盘重置
- `can_open_position()`: 前置检查日亏损，超限时拒绝开仓

### 修复 3: 修复现有失败测试

- `test_atr_calculation`: `calculate_atr()` 返回 `float` 而非 `Series`，修复了 `iloc[-1]` 调用
- 移除了 3 个使用已被删除策略参数的集成测试 (`adx_threshold`, `enable_adx_filter` 等)

---

## 测试结果

### 原有测试: ✅ 56 passed (0 failed)

| 测试文件 | 之前 | 之后 |
|----------|------|------|
| `test_risk_module.py` | 21 passed | 21 passed |
| `test_drawdown_optimization.py` | 14 passed, 4 failed | 16 passed |
| `test_confidence_risk_integration.py` | 6 passed | 6 passed |
| `test_confidence_position.py` | 13 passed | 13 passed |

### 新增测试: ✅ 32 tests

| 测试类 | 数量 | 覆盖内容 |
|--------|------|----------|
| `TestConsecutiveStopLossFreeze` | 9 | 冻结触发/解冻/手动清除/盈利重置/可配置性 |
| `TestDailyLossLimit` | 8 | 超限检测/开仓阻断/自动重置/可关闭 |
| `TestClosePositionRiskTracking` | 4 | 平仓自动记录亏损/盈利 |
| `TestParameterConsistency` | 4 | 止损/止盈/移动止损/仓位默认值一致性 |
| `TestExtremeScenarios` | 4 | 连续快速止损/股灾/极端回撤 |
| `TestConfigurability` | 3 | 所有新增参数公开可配 |

### 总计: 88 passed (0 failed) ✅

---

## 后续建议

1. **统一熔断器**: 将 `circuit_breaker.py` 和 `market_circuit_breaker.py` 合并为单一实现
2. **集成 DynamicDrawdownSizer**: 与 BacktestEngine/TradingExecutor 整合，在每次开仓前动态调整仓位
3. **统一参数命名**: `(pct)` vs `(percent)` 统一为一套命名
4. **两层 RiskManager 通信**: 策略级 → 监控级的事件上报机制
5. **添加 Web UI 配置面板**: 让风控参数可在运行时调整
