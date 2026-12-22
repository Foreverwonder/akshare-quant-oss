# Web UI 深度审计报告

**日期**: 2026-04-04
**审计范围**: web_app.py (Gradio) + 所有后端模块 UI 覆盖率

---

## 1. UI 功能完整性审计

### 1.1 已暴露的功能

| Tab | 功能 | 状态 | 备注 |
|-----|------|------|------|
| 首页 | 总览仪表盘 | ⚠️ 局部 | MOCK数据，非实时 |
| 选股 | 基本面选股 | ✅ 可用 | 实际调用了 FundamentalScorer |
| 持仓 | 持仓+交易 | ⚠️ 局部 | 纯MOCK，不连接真实交易 |
| 信号 | 信号展示 | ❌ 静态 | 硬编码3条信号，无聚合/去重 |
| 回测 | 回测分析 | ❌ 虚假 | 返回硬编码数据，未调用 BacktestEngine |
| 设置 | 基础设置 | ⚠️ 局部 | 仅通知/止损/止盈，无策略/风控参数 |

### 1.2 未暴露的后端功能（UI 缺口）

| 后端模块 | 功能 | 优先级 | 说明 |
|----------|------|--------|------|
| **StrategyRegistry** | 策略注册表查看 | 🔴 P0 | 4个策略已注册，UI完全不可见 |
| **StrategyRegistry** | 策略切换/启用/禁用 | 🔴 P0 | 无法从UI切换策略或查看优先级 |
| **StrategyRegistry** | 市场状态匹配展示 | 🟡 P1 | 无法查看哪个策略适合当前市场 |
| **SignalAggregator** | 信号聚合/去重 | 🔴 P0 | 信号Tab是静态的，无聚合逻辑 |
| **SignalAggregator** | 共振评分展示 | 🟡 P1 | 多策略共振是核心功能 |
| **SignalAggregator** | 冲突检测 | 🟡 P1 | 买卖冲突解决无UI |
| **TapeBridge** | 纸带记录回放 | 🟡 P1 | TapeRecorder有完整回放功能 |
| **TapeBridge** | 纸带摘要统计 | 🟡 P1 | win rate, slippage, held days |
| **DynamicDrawdownSizer** | 仓位管理参数配置 | 🟡 P1 | max_dd, power, min_position 不可配置 |
| **Kelly公式** | 仓位计算器 | 🟢 P2 | 无独立UI入口 |
| **AlertManager** | 价格警报/移动止损 | 🟡 P1 | 完整的警报系统无UI |
| **SignalConfidenceCalculator** | 置信度计算 | 🟡 P1 | 信号增强功能未暴露 |
| **SignalNotifier** | 信号历史查看 | 🟢 P2 | get_statistics/get_signal_history |
| **BacktestEngine** | 真实回测 | 🔴 P0 | 回测返回假数据，未调用引擎 |

### 1.3 功能覆盖率总结

```
后端核心功能总数: ~15个
UI已暴露:         5个 (~33%)
UI完全缺失:       10个 (~67%)
```

---

## 2. 用户体验审计

### 2.1 问题清单

| # | 问题 | 严重度 | 描述 |
|---|------|--------|------|
| UX-1 | 回测返回假数据 | 🔴 Critical | 用户点击"运行回测"得到固定结果，与实际参数无关 |
| UX-2 | 无任何 loading 状态 | 🟡 Medium | 选股等操作无"处理中"提示 |
| UX-3 | 无错误提示 | 🟡 Medium | 所有操作无 try/except，异常会直接崩溃 |
| UX-4 | 信号监控完全静态 | 🟡 Medium | 3条 MOCK_SIGNALS，不刷新不交互 |
| UX-5 | 快捷按钮无功能 | 🟢 Low | 首页"刷新数据"/"扫描信号"/"生成报告" fn=None |
| UX-6 | 买卖确认/执行逻辑不完整 | 🟡 Medium | 确认对话框显示后，实际执行并未真正操作 |
| UX-7 | 设置保存不持久化 | 🟢 Low | 设置仅显示文本，不写入配置文件 |

---

## 3. 代码质量审计

### 3.1 问题清单

| # | 问题 | 类型 | 描述 |
|---|------|------|------|
| CQ-1 | 全局MOCK数据硬编码 | 维护性 | MOCK_POSITIONS/SIGNALS/STOCKS 是模块级常量 |
| CQ-2 | 回测函数完全虚假 | 功能正确性 | `run_backtest` 返回固定数据，无视输入参数 |
| CQ-3 | 重复代码 | DRY | test_web_app_ecc.py 和 test_web_app_funcs.py 有大量重复逻辑 |
| CQ-4 | settings 保存不持久化 | 功能 | save_settings 仅格式化字符串，不保存 |
| CQ-5 | 无类型注解 (部分) | 可维护性 | 多个函数缺少类型提示 |
| CQ-6 | 单文件 450+ 行 | 组织结构 | 应考虑分拆为模块 |
| CQ-7 | 无测试覆盖核心 UI 逻辑 | 测试 | 现有测试是独立函数，不测试实际 web_app.py |

---

## 4. 优化优先级

### 🔴 P0 - 高优先级（本次实施）

1. **修复回测** - 对接真实 BacktestEngine，而非返回假数据
2. **添加策略注册表 UI** - 新建「策略管理」Tab，展示/切换/启用策略
3. **增强信号 Tab** - 接入 SignalAggregator，展示多策略共振
4. **添加错误处理 + 状态提示** - loading 状态 + 友好错误信息
5. **添加测试** - 对 web_app.py 核心函数写 ≥5 个新测试

### 🟡 P1 - 中优先级（后续实施）

6. 纸带测试回放 Tab (TapeBridge)
7. 动态回撤仓位配置 (DynamicDrawdownSizer)
8. 警报管理 UI (AlertManager)
9. 信号历史查看

### 🟢 P2 - 低优先级

10. Kelly 公式仓位计算器
11. 设置持久化
12. 代码分拆

---

## 5. 本次实施的优化

详见 web_app.py 变更及 tests/test_web_app.py
