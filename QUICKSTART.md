# 🚀 快速开始 — 5分钟上手量化系统

> 面向新手：从安装到第一次回测，5分钟搞定！

## 📋 前置要求

- Python 3.10 或更高版本
- Windows / macOS / Linux 均可

**检查 Python 版本：**
```bash
python --version
# 期望输出: Python 3.10.x 或更高
```

---

## Step 1: 安装依赖（1分钟）

```bash
# 进入项目目录
cd akshare-quant-oss

# 安装核心依赖
pip install akshare pandas numpy

# 可选依赖（按需安装）
pip install pytest numba
```

**验证安装：**
```bash
python -c "import akshare, pandas, numpy; print('✅ 核心依赖 OK')"
```

> 💡 **遇到问题？** 查看 [故障排除 →](TROUBLESHOOTING.md#安装问题)

---

## Step 2: 验证系统（1分钟）

```bash
python -m pytest tests/ -q
# 期望: 900+ passed, 5 skipped
```

全部通过 = ✅ 系统没问题，可以开始实验了！

---

## Step 3: 第一个实验 — 选股 + 回测（3分钟）

打开 Python，复制粘贴运行：

```python
# ① 获取蓝筹股列表
from stock_pool import StockPool
pool = StockPool()
blue_chips = pool.get_blue_chips()
print(f"蓝筹股列表: {blue_chips[:5]}...")

# ② 运行回测
from backtests.backtest_engine import BacktestEngine
from strategy_framework import TrendFollowingStrategy

engine = BacktestEngine(initial_cash=100000)
strategy = TrendFollowingStrategy(short_period=5, long_period=20)
result = engine.run_backtest(strategy, codes=blue_chips[:3])  # 取前3只

# ③ 查看结果
print(f"收益率: {result.total_return:.2f}%")
print(f"夏普比率: {result.sharpe_ratio:.2f}")
print(f"最大回撤: {result.max_drawdown:.2f}%")
```

**🎉 恭喜！你已经完成了第一次量化回测！**

---

## Step 4: 进阶玩法

### 🔔 设置信号通知
```python
from signal_notification import SignalNotifier, NotificationConfig

config = NotificationConfig(
    enable_desktop=True,   # Windows桌面通知
    enable_sound=True,     # 提示音
)
notifier = SignalNotifier(config)
```

### 📊 多策略并行回测
```python
from backtests.parallel_backtest_engine import ParallelBacktestEngine

engine = ParallelBacktestEngine()
result = engine.run_parallel_backtest(
    strategy=TrendFollowingStrategy(5, 20),
    codes=blue_chips[:5],
    show_progress=True
)
```

### 💰 模拟盘实操
```bash
# 命令行一键运行
python sim_trading_runner.py --mode select --pool blue_chip --top 10
python sim_trading_runner.py --mode backtest --pool blue_chip
python sim_trading_runner.py --mode trade --pool tradeable
```

---

## 📚 下一步

| 你想学什么？ | 看这里 |
|------------|--------|
| 📖 完整功能文档 | [README.md](README.md) |
| 📋 API 详细参考 | [docs/API.md](docs/API.md) |
| 🎮 模拟盘指南 | [docs/PAPER_TRADING_GUIDE.md](docs/PAPER_TRADING_GUIDE.md) |
| 💹 实盘交易指南 | [docs/LIVE_TRADING_GUIDE.md](docs/LIVE_TRADING_GUIDE.md) |
| ⚠️ 遇到问题了？ | [故障排除 →](TROUBLESHOOTING.md) |

---

## ❓ 常见问题速查

```
问题: ImportError: No module named 'akshare'
解决: pip install akshare

问题: pytest 找不到
解决: 在 quant_system/ 目录下运行 + pip install pytest

问题: 数据获取失败
解决: 检查网络，或稍后重试（AKShare API有频率限制）

问题: 回测结果异常
解决: 确认数据天数足够（默认365天）
```

更详细的故障排查 → [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
