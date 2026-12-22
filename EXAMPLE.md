# 💡 EXAMPLE.md — 完整端到端示例

> 演示一个完整的量化选股+回测流程：数据获取 → 策略计算 → 信号生成 → 绩效评估  
> 代码可直接运行，每行都有详细注释

---

## 示例概述

本示例使用 **MultiFactor 多因子策略**，演示从获取数据到绩效评估的完整流程：

```
数据获取 ──▶ 策略计算 ──▶ 信号生成 ──▶ 回测 ──▶ 绩效报告
```

**示例股票池**：蓝筹股（贵州茅台、五粮液、招商银行等）  
**策略**：多因子评分（PE + ROE + 营收增长 + 量比）  
**初始资金**：10 万元  
**回测周期**：约 1 年

---

## 完整代码（约 130 行）

```python
"""
EXAMPLE: 多因子选股 + 回测 完整流程
=====================================
本示例展示如何用量化系统完成一次完整的选股+回测。
代码包含 4 大步骤，均可直接运行。
"""

import sys
from pathlib import Path

# ── Step 0: 路径设置 ─────────────────────────────────────
# 将项目根目录加入 Python 路径，确保可以导入自定义模块
sys.path.insert(0, str(Path(__file__).parent))

# ── Step 1: 数据获取 ─────────────────────────────────────
print("=" * 55)
print("  Step 1: 获取股票数据")
print("=" * 55)

from core.data_fetcher import DataFetcher   # AKShare 数据获取封装
from stock_pool import StockPool            # 内置优质股票池

# 创建数据获取器（会自动缓存，支持重试）
fetcher = DataFetcher(cache_dir=".data_cache")

# 获取蓝筹股列表（系统内置的15只优质股票）
pool = StockPool()
blue_chips = pool.get_blue_chips()
print(f"  股票池: {len(blue_chips)} 只蓝筹股")
print(f"  示例: {blue_chips[:3]}")

# 获取这 5 只股票的近 365 天历史数据
# get_historical_data() 返回 dict: {股票代码: DataFrame}
target_codes = blue_chips[:5]   # 取前5只演示
raw_data = fetcher.get_historical_data(
    codes=target_codes,
    period=365,                 # 365 个交易日（约1年）
    adjust="qfq"                # 前复权（更准确的涨跌计算）
)
print(f"  数据获取完成: {len(raw_data)} 只股票")
print(f"  每只股票数据点数: {len(list(raw_data.values())[0])} 天")

# ── Step 2: 策略计算（多因子评分）──────────────────────────
print("\n" + "=" * 55)
print("  Step 2: 多因子策略计算")
print("=" * 55)

from strategies.multi_factor import MultiFactorStrategy

# 创建多因子策略
# 参数说明：
#   rebalance_period: 调仓周期（20个交易日 ≈ 每月调仓一次）
#   top_n: 每次选出的股票数量
#   weight_method: 资金分配方式（equal=等权重）
#   factors: 使用的因子列表
strategy = MultiFactorStrategy(
    rebalance_period=20,
    top_n=3,                    # 演示用，选3只
    weight_method="equal",
    factors=[
        "pe_ratio",              # 市盈率（估值因子：越低越便宜）
        "roe",                   # 净资产收益率（盈利因子：越高越能赚）
        "revenue_growth",        # 营收增长率（成长因子：越高越有潜力）
        "volume_ratio"           # 量比（情绪因子：越高越活跃）
    ],
    min_market_cap=50e8,         # 至少50亿市值（过滤小票风险）
    exclude_st_indices=True      # 排除 ST 和 涨跌停股票
)

# 查看策略当前参数
print(f"  策略类型: MultiFactor 多因子策略")
print(f"  因子列表: {strategy.factors}")
print(f"  调仓周期: 每 {strategy.rebalance_period} 个交易日")
print(f"  选股数量: {strategy.top_n} 只")

# ── Step 3: 信号生成 ─────────────────────────────────────
print("\n" + "=" * 55)
print("  Step 3: 生成交易信号")
print("=" * 55)

# generate_signals() 遍历历史数据，在每个调仓点输出选股结果
# 返回: List[Dict]，每个 Dict 是一次调仓的信号
signals = strategy.generate_signals(fetcher)

print(f"  共生成 {len(signals)} 次调仓信号")
print("")
print("  最近一次调仓信号（最新推荐）:")
print("  " + "-" * 40)

latest = signals[-1] if signals else {}
for i, (code, score) in enumerate(sorted(latest.items(), key=lambda x: x[1], reverse=True), 1):
    stock_name = pool.get_stock_name(code) if hasattr(pool, 'get_stock_name') else code
    print(f"    {i}. {code}  综合评分: {score:.2f}")

print("  " + "-" * 40)

# 将信号转换为仓位指令（每只股票分配多少资金）
# 返回: Dict[股票代码, 仓位权重]
allocations = strategy.generate_allocation(signals[-1] if signals else {})
total_weight = sum(allocations.values())
print(f"\n  仓位分配（总权重={total_weight:.2f}）:")
for code, weight in allocations.items():
    print(f"    {code}: {weight:.2%}（约 {weight * 100000:.0f} 元）")

# ── Step 4: 回测绩效评估 ──────────────────────────────────
print("\n" + "=" * 55)
print("  Step 4: 绩效评估")
print("=" * 55)

from core.strategy_evaluator import StrategyPerformanceTracker

# 创建绩效追踪器
tracker = StrategyPerformanceTracker()

# 传入策略、数据和回测参数，运行完整回测
backtest_result = tracker.run_backtest(
    strategy=strategy,
    data_fetcher=fetcher,
    start_date="2024-01-01",       # 回测开始日期
    end_date="2024-12-31",         # 回测结束日期
    initial_capital=100_000,       # 初始资金 10 万元
    commission_rate=0.0003,        # 手续费率：万三
)

# 打印绩效报告
print(f"\n  📈 回测绩效报告（2024-01-01 ~ 2024-12-31）")
print(f"  {'─'*40}")
print(f"    年化收益率:   {backtest_result['annual_return']:>8.2%}")
print(f"    夏普比率:     {backtest_result['sharpe_ratio']:>8.2f}")
print(f"    最大回撤:     {backtest_result['max_drawdown']:>8.2%}")
print(f"    胜率:         {backtest_result['win_rate']:>8.2%}")
print(f"    总交易次数:   {backtest_result['total_trades']:>8d}")
print(f"    持仓天数:     {backtest_result['holding_days']:>8d} 天")
print(f"  {'─'*40}")

# ── 结果解读 ─────────────────────────────────────────────
print("\n  ✅ 如何判断策略好不好？")
print("  " + "-" * 40)
print("  1. 夏普比率 > 1.0 → 风险收益比合格")
print("  2. 年化收益 > 10% → 跑赢大盘/银行存款")
print("  3. 最大回撤 < 25% → 极端情况亏损可控")
print("")
print(f"  实际结果: 夏普={backtest_result['sharpe_ratio']:.2f}, "
      f"年化={backtest_result['annual_return']:.2%}, "
      f"回撤={backtest_result['max_drawdown']:.2%}")

# ── 绩效指标参考表 ───────────────────────────────────────
print("\n  📊 绩效参考表:")
print("  " + "-" * 40)
print("  | 指标       | 及格  | 良好  | 优秀  |")
print("  |------------|-------|-------|-------|")
print("  | 夏普比率   | >1.0  | >1.5  | >2.0  |")
print("  | 年化收益   | >10%  | >15%  | >20%  |")
print("  | 最大回撤   | <25%  | <15%  | <10%  |")

print("\n" + "=" * 55)
print("  🎉 完整流程结束！")
print("  =" * 55)
```

---

## 运行说明

```bash
# 方法1: 直接运行本文件
python EXAMPLE.md.py        # 或重命名为 .py 后运行

# 方法2: 在项目根目录运行
cd akshare-quant-oss
python -c "$(cat EXAMPLE.md | sed 's/^#.*$//' | grep -v '^$')"  # 不推荐

# 推荐：复制上面的代码到 example_end_to_end.py 后运行
```

---

## 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| `ImportError` | 路径未设置 | 确保从项目根目录运行 |
| 数据获取失败 | 网络问题或 API 限流 |稍后重试，或减少股票数量 |
| 回测结果全是0 | 数据不足365天 | 缩短 `end_date` 或减少 `period` |
| 选股数量少于 top_n | 因子数据缺失被过滤 | 减小 `min_market_cap` |

---

## 进阶扩展

拿到这个基础示例后，你可以尝试：

1. **换策略**：把 `MultiFactorStrategy` 换成 `TrendFollowingStrategy`（趋势策略）
2. **加因子**：在 `factors` 列表里增加 `pb_ratio`（市净率）、`turnover`（换手率）
3. **调参数**：改 `rebalance_period=5`（短线）或 `60`（长线）
4. **扩大股票池**：把 `blue_chips[:5]` 换成 `pool.get_codes('tradeable')`（34只）
5. **接入信号通知**：加几行代码把结果推送到飞书/钉钉

---

**📌 相关文档**：[QUICKSTART.md](QUICKSTART.md) | [TUTORIAL.md](TUTORIAL.md) | [API参考](docs/API.md)
