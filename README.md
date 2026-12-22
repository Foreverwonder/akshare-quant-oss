# akshare-quant-oss（开源版 / Open-Source Edition）

[![Python](https://img.shields.io/badge/python-3.8%2B-blue?style=flat-square&logo=python)](https://www.python.org)
[![License](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)](./LICENSE)
[![AKShare](https://img.shields.io/badge/data-akshare-orange?style=flat-square)](https://github.com/akfamily/akshare)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-SKILL.md-green?style=flat-square)](./SKILL.md)

> 基于 AKShare 的 A 股量化交易系统**开源版（Open-Source Edition）** — 选股 · 回测 · 因子挖掘 · 信号监测 · 模拟盘/实盘对接 · AI Agent Skill（已清理内部日志与本机路径，含 `.env.example`）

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

## English TL;DR

**`akshare-quant-oss`** is a cleaned, privacy-audited open-source edition of an A-Share quantitative trading framework built on AKShare, pandas, and numpy. It covers multi-factor stock selection, strategy backtesting, walk-forward validation, risk controls, signal notifications (SMTP/DingTalk/Feishu via `.env`), and paper/live trading interfaces, plus a `SKILL.md` wrapper for AI Agents.

---

**⚠️ 免责声明：本系统仅供学习与量化研究，不构成任何投资建议。实盘交易请谨慎评估风险。**
