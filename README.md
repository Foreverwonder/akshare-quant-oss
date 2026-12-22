<p align="center">
  <img src="docs/banner.svg" width="100%" alt="akshare-quant-oss banner"/>
</p>

# akshare-quant-oss（开源版 / Open-Source Edition）

[![Python](https://img.shields.io/badge/python-3.8%2B-blue?style=flat-square&logo=python)](https://www.python.org)
[![License](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)](./LICENSE)
[![AKShare](https://img.shields.io/badge/data-akshare-orange?style=flat-square)](https://github.com/akfamily/akshare)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-SKILL.md-green?style=flat-square)](./SKILL.md)

> 基于 AKShare 的 A 股量化交易系统**开源版（Open-Source Edition）** — 选股 · 回测 · 因子挖掘 · 信号监测 · 模拟盘/实盘对接 · AI Agent Skill（已清理内部日志与本机路径，含 `.env.example`）

<p align="center">
  <img src="docs/preview.svg" width="100%" alt="akshare-quant-oss architecture preview"/>
</p>

---

## 写给普通研究爱好者：先在历史数据里验真伪，再谈直觉

很多人脑子里都有自己的选股想法（比如「均线突破配合放量是不是靠谱？」），但靠人眼翻几百只股票，大脑往往只记得赚的那几次、忘了亏的那十次，手算历史收益更是不可能完成的任务。

这个开源框架就像一台**诚实的「历史检验机」**：用免费公开数据替你把 A 股真实的 **T+1、涨跌停、手续费和极端熔断**全都算进去，先在历史和模拟盘里跑透最坏情况和最大回撤，帮你用事实判断一个想法到底靠不靠谱——而不是靠拍脑袋交学费。**（仅供学习与研究，绝不构成任何投资建议。）**

> **不懂代码怎么用？直接把这句话复制发给你的 AI 助手：**
>
> `请参考 https://github.com/Foreverwonder/akshare-quant-oss 帮我做一次纯模拟/研究模式的历史回测：我想检验【在这里写你的简单选股或买卖规则】在 A 股历史上的收益与最大回撤，记得把手续费和涨跌停限制算进去。`

---

## 为什么和普通「回测 Demo 脚本」不一样？

| 维度 | 普通单文件回测教程 | `akshare-quant-oss`（本仓库的工程实现） |
| :--- | :--- | :--- |
| **A 股真实市场约束** | 只算收盘价理想成交，收益严重虚高 | 内置 **T+1 / 涨跌停校验 (`price_limit_checker.py`)**、**交易成本估算 (`trading_cost_estimator.py`)**、**盘中熔断器 (`market_circuit_breaker.py`)** |
| **过拟合防护** | 全样本网格搜索调出漂亮曲线 | 支持 **Walk-Forward 前向滚动验证**、多策略自适应集成 (`adaptive_ensemble.py`) 与波动率目标化 |
| **回测吞吐与工程完整度** | 慢速逐行 `for` 循环，无测试无容器 | 并行/向量化回测引擎、Dockerfile + CI、`config_validator.py`、结构化风控日志与多账户管理 |
| **AI Agent 可调用性** | 没有标准化入口 | 附带 [`SKILL.md`](SKILL.md)，默认**只走模拟盘/研究模式**，严格禁止未经人工确认触发实盘下单 |
| **开源卫生与安全** | 常见明文 Webhook / 账本记录泄露 | 已剔除所有运行日志与本机路径，通知与券商凭证统一走 `.env`（见 `.env.example`），核心离线测试 **54 passed** |

## 给 AI Agent 的能力说明书（For AI Agents）

- **适用场景**：A 股多因子选股、趋势/均值回归/动量策略回测、交易成本与涨跌停约束校验、前向滚动验证与模拟盘信号监测。
- **推荐调用顺序**：`python setup_check.py` → `python examples/00_minimal_example.py` → `python sim_trading_runner.py --mode select --pool blue_chip --top 10` → `python -m pytest tests/test_backtest_engine.py tests/test_risk_module.py tests/test_data_quality.py -q`。
- **安全红线**：研究与模拟盘优先；任何涉及实盘券商接口的调用均须先经用户显式确认。

---

## 📚 新手入门

| 文档 | 内容 | 适合谁 |
|------|------|--------|
| [🚀 QUICKSTART.md](QUICKSTART.md) | 5分钟从安装到第一次回测 | **第一次使用必看** |
| [🧠 TUTORIAL.md](TUTORIAL.md) | 实战教程 + 核心概念图解 + FAQ | 想深入理解策略原理 |
| [💡 EXAMPLE.md](EXAMPLE.md) | 完整端到端示例（数据→策略→信号→绩效） | 想看完整代码示例 |

---

## 🚀 快速开始

**新手请看 [QUICKSTART.md](QUICKSTART.md) — 5分钟从安装到第一次回测！**  
**最简示例 [examples/00_minimal_example.py](examples/00_minimal_example.py) — 5行代码体验完整流程！**

```bash
pip install akshare pandas numpy
python -m pytest tests/ -q
python examples/00_minimal_example.py          # 最简示例
python sim_trading_runner.py --mode select --pool blue_chip --top 10
```

---

## 系统架构

```
┌─────────────────────────────────────────────────────┐
│                    量化交易系统                        │
├──────────┬──────────┬───────────┬───────────────────┤
│ 📊 选股   │ 📈 回测   │ 🔔 信号    │ 💹 交易            │
│ 趋势/量能  │ 并行/Numba │ MACD/RSI  │ 模拟盘/实盘        │
│ 动量/波动  │ 多因子    │ 多通知渠道  │ 风控/多账户        │
├──────────┴──────────┴───────────┴───────────────────┤
│ 🔄 优化: 遗传算法 / 贝叶斯 / 网格搜索                  │
│ 📋 风控: 止损/止盈/熔断器/涨跌停/持仓限额               │
│ 📊 数据: AKShare 实时 + 缓存 + 重试                    │
└─────────────────────────────────────────────────────┘
```

## 核心模块

### 📊 实时选股

```python
from stock_selectors.enhanced_stock_selector import EnhancedStockSelector

selector = EnhancedStockSelector(weights={
    'trend': 0.4, 'volume': 0.2, 'momentum': 0.3, 'volatility': 0.1
})
scores = selector.select_stocks(codes=['600519', '000858', '600036'])
selector.print_scores(scores)
```

### 📈 策略回测

```python
from backtests.backtest_engine import BacktestEngine
from strategy_framework import TrendFollowingStrategy

engine = BacktestEngine(initial_cash=100000)
strategy = TrendFollowingStrategy(short_period=5, long_period=20)
result = engine.run_backtest(strategy, codes=['600519', '000858'])

print(f"收益率: {result.total_return:.2f}%")
print(f"夏普比率: {result.sharpe_ratio:.2f}")
print(f"最大回撤: {result.max_drawdown:.2f}%")
```

### 🔔 信号通知

```python
from signal_notification import SignalNotifier, NotificationConfig

config = NotificationConfig(
    enable_desktop=True, enable_sound=True,
    enable_feishu=True, feishu_webhook='https://...',
    enable_dingtalk=True, dingtalk_webhook='https://...',
    enable_email=True, email_config={...}
)
notifier = SignalNotifier(config)
notifier.notify(signal)  # 支持桌面/声音/飞书/钉钉/邮件
```

### 💹 资金管理

```python
from live_trading import LiveCapitalManager

manager = LiveCapitalManager(initial_cash=100000)
manager.execute_buy('600519', '贵州茅台', 1800, 100)
positions = manager.get_positions({'600519': 1850})
alerts = manager.check_risk({'600519': 1750})
```

## 高级功能

| 功能 | 说明 | 入口 |
|------|------|------|
| 🔄 参数优化 | 遗传算法/贝叶斯/网格搜索 | [parameter_auto_tuner.py](parameter_auto_tuner.py) |
| ⚡ 自动交易 | 策略信号自动执行 | [auto_trading.py](auto_trading.py) |
| 📋 风控日志 | 交易记录/持仓快照/风险事件 | [risk_control_logger.py](risk_control_logger.py) |
| 👥 多账户 | 统一管理/资金调拨 | [multi_account_manager.py](multi_account_manager.py) |
| 🎯 雪球定投 | 定时定额/估值智能调整 | [dca_investment.py](dca_investment.py) |
| 📊 并行回测 | 多进程/多线程加速 | [parallel_backtest_engine.py](backtests/parallel_backtest_engine.py) |
| 🏛️ 券商对接 | 模拟/真实券商适配器 | [broker_implementations.py](broker_implementations.py) |

## 优质股票池

```python
from stock_pool import StockPool

pool = StockPool()
blue_chips = pool.get_blue_chips()    # 15只蓝筹股
etfs = pool.get_etfs()                # 10只ETF
codes = pool.get_codes('tradeable')   # 34只可交易标的
```

## 模拟盘实操

```bash
# 选股
python sim_trading_runner.py --mode select --pool blue_chip --top 10

# 并行回测
python sim_trading_runner.py --mode backtest --pool blue_chip

# 模拟交易
python sim_trading_runner.py --mode trade --pool tradeable

# 策略优化
python sim_trading_runner.py --mode optimize
```

## 运行测试

```bash
python -m pytest tests/ -v          # 详细输出
python -m pytest tests/ -q          # 精简输出
python -m pytest tests/test_*.py -v # 单个测试文件
```

当前状态: **1260 passed, 5 skipped** ✅

## 项目结构

```
quant_system/
├── 📖 QUICKSTART.md          ← 新手指引！先看这个！
├── 📖 README.md              ← 本文件
├── 📖 TROUBLESHOOTING.md     ← 故障排除
├── 📖 CONFIG_GUIDE.md        ← 配置参数详解
├── 📖 CONTRIBUTING.md        ← 贡献指南
│
├── examples/
│   ├── 00_minimal_example.py ← 最简5行示例！先跑这个
│   ├── 01_basic_usage.py     ← 基础功能演示
│   ├── 02_dca_investment.py  ← 定投策略示例
│   └── 03_strategy_optimization.py
│
├── main.py                   # CLI入口
├── stock_pool.py             # 股票池
├── sim_trading_runner.py    # 模拟盘运行器
├── strategy_framework.py    # 策略框架
│
├── stock_selectors/         # 选股模块
├── backtests/               # 回测引擎
├── signals/                 # 信号监测
├── trading/                 # 交易执行
├── data/                    # 数据管道
├── tests/                   # 测试套件（44个文件）
├── docs/                    # 详细文档
│   ├── API.md
│   ├── LIVE_TRADING_GUIDE.md
│   └── PAPER_TRADING_GUIDE.md
└── debug/                   # 调试脚本
```

## 安装

```bash
pip install akshare pandas numpy    # 核心
pip install pytest                  # 测试
pip install numba                   # 回测加速（可选）
```

## 详细文档

- 🤖 [AI Agent Skill 入口](SKILL.md)
- 📖 [API 参考](docs/API.md)
- 🎮 [模拟盘运行指南](docs/PAPER_TRADING_GUIDE.md)
- 💹 [实盘交易指南](docs/LIVE_TRADING_GUIDE.md)
- 🚀 [5分钟快速开始](QUICKSTART.md)
- ⚠️ [故障排除](TROUBLESHOOTING.md)
- 🤝 [如何贡献](CONTRIBUTING.md)

## 相关开源矩阵（Foreverwonder AI Agent Open-Source Suite）

| 仓库 | 解决的核心痛点 |
| :--- | :--- |
| [`liuyao-dualring-skills`](https://github.com/Foreverwonder/liuyao-dualring-skills) | 多流派六爻与四派合参 Agent 技能套件 ＋ 零依赖交互双环 SVG 看板 |
| [`bili-dl-oss`](https://github.com/Foreverwonder/bili-dl-oss) | Python 净室复刻 B 站视频与字幕下载 CLI ＋ Agent Skill（194 例离线测试） |
| [`ai-finance-digest-skill`](https://github.com/Foreverwonder/ai-finance-digest-skill) | 零 API Key 全球财经与 AI 要闻抓取、双语客观标注与卡片式 HTML 摘要 Skill |
| [`livestream-to-markdown-skill`](https://github.com/Foreverwonder/livestream-to-markdown-skill) | 2–6 小时多人直播/播客转逐人结构化 Markdown Skill ＋ Whisper 漏窗补转工具 |
| [`style-distill-kit`](https://github.com/Foreverwonder/style-distill-kit) | 改稿对照风格蒸馏、L3 零编造槽位、可配置 Linter 与零泄漏 A/B 双盲评测框架 |
| **`akshare-quant-oss`**（本仓库） | AKShare A 股量化选股、回测、风控与模拟盘框架 ＋ Agent Skill |

## English TL;DR

**`akshare-quant-oss`** is a cleaned, privacy-audited open-source edition of an A-Share quantitative trading framework built on AKShare, pandas, and numpy. Unlike toy single-file backtests, it models A-Share execution realism (T+1 & price-limit checks, circuit breakers, transaction-cost estimators), walk-forward validation, vectorized/parallel backtesting, multi-factor selection, adaptive ensembles, risk controls, signal notifications via `.env`, and paper/live interfaces—wrapped with a safety-first `SKILL.md` for AI Agents. Core offline smoke suite verified: `54 passed in 15.33s`.

---

**⚠️ 免责声明：本系统仅供学习与量化研究，不构成任何投资建议。实盘交易请谨慎评估风险。**
