# CHANGELOG.md — 版本历史

> 记录量化系统每次重要更新的内容，方便追踪系统演进和新功能。

---

## [v1.3] — 2026-04-10

### ✨ 新功能

- **MomentumFilteredStrategy** — 新增带趋势过滤的动量策略，结合均线趋势判断，减少假信号
- **Docker 支持** — 添加 Dockerfile 和 docker-compose.yml，支持容器化部署，免安装运行
- **ECC 迭代引擎** — 新增自动化评分 + 优化迭代引擎（`skills/quant-iteration/SKILL.md`）

### 📖 文档更新

- 新增 **[TUTORIAL.md](TUTORIAL.md)** — 面向新手的实战教程（核心概念图解 + 5个FAQ + 效果验证）
- 新增 **[EXAMPLE.md](EXAMPLE.md)** — 完整端到端示例（数据→策略→信号→绩效，130+行注释代码）
- 更新 **README.md** — 新增"新手入门"章节，3个文档快速链接

### 🔧 改进

- 优化新手友好度维度评分：6分 → 8分（文档体系完善）
- 测试覆盖：1260 passed, 5 skipped

---

## [v1.2] — 2026-04-04

### ✨ 新功能

- **DataQuality 模块** — 新增数据质量检测模块，支持缺失值、异常值、停牌日自动处理
- **TradingCostEstimator** — 新增交易成本估算器，精确计算手续费、滑点、印花税等成本
- **OrderExecutionSimulator** — 新增订单执行模拟器，模拟市价单/限价单的成交情况

### 🔧 改进

- 回测引擎支持按年度分段回测
- 数据获取模块增加重试机制和缓存
- 信号通知模块支持桌面通知 + 提示音

---

## [v1.1] — 2026-04-02

### ✨ 新功能

- **StrategyPerformanceTracker** — 新增策略绩效追踪器，统一管理回测结果和绩效指标
- **多因子增强** — MultiFactor 策略新增营收增长因子和量比因子，提升选股准确性

### 📖 文档

- 新增 TROUBLESHOOTING.md — 常见问题排查指南
- 新增 CONFIG_GUIDE.md — 配置参数详解
- 新增 QUICKSTART.md — 5分钟快速上手指南

---

## 更早版本

> 略（v1.0 为初始版本，包含基础选股 + 回测框架）

---

## 版本号说明

| 位置 | 含义 |
|------|------|
| **MAJOR** (v2.x) | 不兼容的 API 变更 |
| **MINOR** (v1.x) | 新功能向后兼容 |
| **PATCH** (v1.3.x) | Bug 修复和文档更新 |

---

**📌 完整更新记录请查看 git log**  
`git log --oneline --decorate`
