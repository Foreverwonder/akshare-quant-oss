# 量化系统重构 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将量化交易系统重构为模块化、可维护、可测试的架构

**Architecture:** 
将 monolithic 超大文件拆分为职责分明的模块：
- Core: 策略框架、回测引擎、风控
- Data: 数据获取、缓存、预处理
- Trading: 交易执行、券商对接
- Analysis: 性能分析、报告生成
- UI: Web界面、CLI仪表盘

**Tech Stack:** Python 3.12, akshare, pandas, numpy, Flask

---

## 当前问题诊断

### 超大文件列表
| 文件 | 大小 | 问题 |
|------|------|------|
| phase5_enhancements.py | 65KB | 职责过多，需拆分 |
| strategy_framework.py | 57KB | 策略类+指标计算混杂 |
| phase5_report.py | 53KB | 报告生成与其他混合 |
| signal_notification.py | 37KB | 通知逻辑可独立 |
| enhanced_risk_control.py | 32KB | 风控逻辑可独立 |

### 主要架构问题
1. **耦合严重** - 策略/数据/风控/通知全写在一起
2. **重复代码** - 多处相似的数据获取逻辑
3. **难以测试** - 没有清晰的接口边界
4. **命名混乱** - 函数/变量命名不规范

---

## 重构目标

### 模块化目标
```
quant_system/
├── core/                    # 核心模块
│   ├── __init__.py
│   ├── strategy/           # 策略相关
│   │   ├── base.py         # BaseStrategy基类
│   │   ├── trend.py        # 趋势策略
│   │   ├── macd.py         # MACD策略
│   │   └── selector.py      # 选股策略
│   ├── backtest/           # 回测引擎
│   │   ├── engine.py       # 主引擎
│   │   └── parallel.py     # 并行回测
│   └── risk/               # 风控模块
│       ├── manager.py       # 风控管理器
│       └── metrics.py       # 风险指标
├── data/                   # 数据模块
│   ├── __init__.py
│   ├── akshare_source.py   # AKShare数据源
│   ├── cache.py            # 缓存管理
│   └── fetcher.py          # 统一数据获取
├── trading/                # 交易模块
│   ├── __init__.py
│   ├── executor.py         # 交易执行器
│   ├── broker/             # 券商对接
│   └── journal.py          # 交易日志
├── analysis/               # 分析模块
│   ├── __init__.py
│   ├── performance.py      # 绩效分析
│   └── report.py          # 报告生成
├── ui/                     # UI模块
│   ├── cli/                # CLI界面
│   │   └── dashboard.py    # 仪表盘
│   └── web/                # Web界面
│       └── analysis.html
└── main.py                 # 入口文件
```

### 重构原则
1. **单一职责** - 每个文件/类只做一件事
2. **清晰接口** - 模块间通过固定接口通信
3. **可测试** - 每个模块可独立测试
4. **DRY** - 不重复代码，提取公共函数
5. **YAGNI** - 不添加不必要的功能

---

## 重构阶段

### Phase 1: 基础设施重构
- [ ] 创建新目录结构
- [ ] 创建 `__init__.py` 文件
- [ ] 设置包导出

### Phase 2: Core模块
- [ ] 拆分 `strategy_framework.py` → strategy/base.py, trend.py, macd.py
- [ ] 拆分 `backtests/backtest_engine.py` → backtest/engine.py
- [ ] 拆分风控逻辑 → risk/manager.py, metrics.py

### Phase 3: Data模块
- [ ] 重构 `data/akshare_data.py` → data/fetcher.py, cache.py
- [ ] 统一数据获取接口

### Phase 4: Trading模块
- [ ] 移动 `trading_executor.py` → trading/executor.py
- [ ] 添加券商抽象层

### Phase 5: Analysis模块
- [ ] 拆分 `phase5_report.py` → analysis/report.py
- [ ] 分离绩效分析逻辑

### Phase 6: UI模块
- [ ] 重构 `main.py` → 使用新模块
- [ ] 简化CLI代码

### Phase 7: 集成测试
- [ ] 运行全部测试
- [ ] 验证功能完整性
- [ ] 更新文档

---

## 成功标准
- [ ] 所有测试通过
- [ ] 无功能损失
- [ ] 代码行数减少 30%+
- [ ] 每个模块可独立导入测试

---

## 执行建议
1. 每完成一个Phase，提交一次git
2. 保持主分支可运行状态
3. 如发现问题，立即回滚
4. 使用 ECC 的 tdd-workflow 辅助测试

---

**ECC执行命令：**
```bash
cd akshare-quant-oss
claude --permission-mode bypassPermissions --print "使用 superpowers:subagent-driven-development 工作流执行重构计划..."
```
