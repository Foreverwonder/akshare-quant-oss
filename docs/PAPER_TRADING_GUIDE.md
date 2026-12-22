# 模拟盘运行指南

> 量化交易系统 - 模拟盘实操完整指南

## 目录

1. [概述](#概述)
2. [快速开始](#快速开始)
3. [股票池管理](#股票池管理)
4. [选股策略](#选股策略)
5. [并行回测](#并行回测)
6. [模拟交易](#模拟交易)
7. [策略优化](#策略优化)
8. [绩效报告](#绩效报告)
9. [命令行参数](#命令行参数)
10. [示例](#示例)

---

## 概述

模拟盘实操模块提供完整的股票池管理、选股、回测、信号生成、模拟交易功能。

### 核心功能

- **股票池**: 蓝筹股、ETF、行业龙头分类管理
- **选股**: 趋势选股、成交量选股、动量选股
- **回测**: 多股票并行回测，支持Numba加速
- **模拟交易**: 订单管理、持仓追踪、风控集成
- **绩效报告**: 账户概览、持仓明细、交易统计

### 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    SimTradingRunner                          │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────┐  │
│  │  StockPool  │  │StockSelector  │  │ParallelBacktest │  │
│  │  (股票池)   │  │   (选股)     │  │   (并行回测)    │  │
│  └─────────────┘  └──────────────┘  └─────────────────┘  │
│                                                              │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────┐  │
│  │PaperTrader  │  │  Strategies  │  │   RiskManager   │  │
│  │ (模拟交易)  │  │   (策略)     │  │    (风控)       │  │
│  └─────────────┘  └──────────────┘  └─────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## 快速开始

### 1. 选股示例

```python
from sim_trading_runner import SimTradingRunner

runner = SimTradingRunner(initial_cash=100000)

# 趋势选股
candidates = runner.select_stocks(
    method='trend',      # 选股方法
    top_n=10,            # 返回前10只
    stock_type='blue_chip'  # 蓝筹股池
)
```

### 2. 并行回测示例

```python
# 多股票并行回测
result = runner.parallel_backtest_multi_stocks(
    stock_type='blue_chip',
    strategy_name='trend'
)
```

### 3. 运行交易周期

```python
# 执行完整交易周期
result = runner.run_trading_cycle()
```

### 4. 命令行运行

```bash
# 选股
python sim_trading_runner.py --mode select --pool blue_chip --top 10

# 并行回测
python sim_trading_runner.py --mode backtest --pool blue_chip --strategy trend

# 模拟交易
python sim_trading_runner.py --mode trade --pool tradeable

# 策略优化
python sim_trading_runner.py --mode optimize

# 生成报告
python sim_trading_runner.py --mode report
```

---

## 股票池管理

### 股票池分类

| 类型 | 代码 | 描述 |
|------|------|------|
| 蓝筹股 | `blue_chip` | A股核心资产龙头 |
| ETF | `etf` | 指数和行业ETF |
| 指数 | `index` | 主要市场指数 |
| 行业龙头 | `sector` | 各行业优质标的 |
| 可交易 | `tradeable` | 除指数外的可交易标的 |

### 蓝筹股池 (15只)

| 代码 | 名称 | 行业 |
|------|------|------|
| 600519 | 贵州茅台 | 白酒龙头 |
| 000858 | 五粮液 | 白酒老二 |
| 600036 | 招商银行 | 银行龙头 |
| 601318 | 中国平安 | 保险龙头 |
| 600276 | 恒瑞医药 | 医药龙头 |
| 300750 | 宁德时代 | 新能源龙头 |
| 002475 | 立讯精密 | 消费电子 |
| 600900 | 长江电力 | 水电龙头 |
| 601888 | 中国中免 | 免税龙头 |
| 002594 | 比亚迪 | 新能源车龙头 |

### ETF池 (10只)

| 代码 | 名称 | 类型 |
|------|------|------|
| 510300 | 沪深300ETF | 宽基 |
| 510500 | 中证500ETF | 宽基 |
| 159915 | 创业板ETF | 宽基 |
| 510050 | 上证50ETF | 宽基 |
| 588000 | 科创50ETF | 宽基 |
| 512760 | 芯片ETF | 行业 |
| 515980 | 新能源车ETF | 行业 |
| 512170 | 医疗ETF | 行业 |
| 512800 | 银行ETF | 行业 |
| 515050 | 5GETF | 行业 |

### 使用示例

```python
from stock_pool import StockPool

pool = StockPool()

# 获取所有股票代码
codes = pool.get_codes()  # 所有
codes = pool.get_codes('tradeable')  # 可交易

# 获取特定类型
blue_chips = pool.get_blue_chips()
etfs = pool.get_etfs()

# 查询股票信息
info = pool.get_info('600519')
print(info)
# {'code': '600519', 'name': '贵州茅台', 'market': 'SH', 'type': 'blue_chip', ...}
```

---

## 选股策略

### 趋势选股 (trend)

选择均线多头排列的股票：
- MA5 > MA20 > MA60
- 按均线强度排序

```python
candidates = runner.select_stocks(method='trend')
```

### 成交量选股 (volume)

选择近期成交量放大的股票：
- 5日均量 > 20日均量 × 1.5

```python
candidates = runner.select_stocks(method='volume')
```

### 动量选股 (momentum)

选择近期涨幅靠前的股票：
- 20日涨幅 > 0
- 按动量强度排序

```python
candidates = runner.select_stocks(method='momentum')
```

### 选股流程

```
候选股票 → 技术指标计算 → 条件筛选 → 排序 → 输出
```

---

## 并行回测

### 多股票并行回测

使用多进程池并行处理多只股票回测，充分利用多核CPU。

```python
result = runner.parallel_backtest_multi_stocks(
    stock_type='blue_chip',
    strategy_name='trend'
)
```

### 回测指标

| 指标 | 描述 |
|------|------|
| 总收益 | 总收益率 |
| 年化收益 | 年化收益率 |
| 最大回撤 | 历史最大回撤 |
| 夏普比率 | 风险调整收益 |
| 胜率 | 盈利交易占比 |
| 交易次数 | 总交易次数 |
| 执行时间 | 回测耗时 |

### 性能优化

- **多进程并行**: 使用 `ProcessPoolExecutor` 绕过GIL
- **数据获取并行**: 使用 `ThreadPoolExecutor` 并行获取数据
- **Numba加速**: 可选的数值计算加速

---

## 模拟交易

### 交易组件

```
┌─────────────────────────────────────────────────────────────┐
│                      PaperTrader                             │
├─────────────────────────────────────────────────────────────┤
│  Order Management   │  Position Tracking   │  Risk Control   │
│  ───────────────   │  ─────────────────   │  ────────────  │
│  - 下单/成交/撤销  │  - 持仓明细          │  - 止损检查    │
│  - 市价/限价单    │  - 成本计算          │  - 止盈检查    │
│  - 订单状态追踪   │  - 盈亏计算          │  - 仓位限制    │
└─────────────────────────────────────────────────────────────┘
```

### 交易周期

```python
result = runner.run_trading_cycle(codes=['600519', '000858', '601318'])
```

交易周期包含：
1. 获取最新价格
2. 检查止损/止盈信号
3. 生成新的交易信号
4. 执行信号
5. 更新持仓状态

### 风控规则

| 规则 | 限制 |
|------|------|
| 单只仓位 | ≤30% 总资产 |
| 总仓位 | ≤90% 总资产 |
| 止损 | -8% 触发止损 |
| 止盈 | +20% 触发止盈 |
| 移动止损 | 从峰值回撤12% |

---

## 策略优化

### 参数扫描

```python
best_params = runner.optimize_strategy(codes=['600519', '000858', ...])
```

### 趋势策略参数

| 参数 | 默认值 | 扫描范围 |
|------|--------|----------|
| fast_period | 5 | 5, 10, 15 |
| slow_period | 20 | 20, 30, 60 |

### 可用策略

| 策略 | 类名 | 描述 |
|------|------|------|
| trend | TrendFollowingStrategy | 均线趋势策略 |
| macd | MACDStrategy | MACD策略 |
| momentum | MomentumStrategy | 动量策略 |
| bollinger | BollingerBandsStrategy | 布林带策略 |
| multi | MultiFactorStrategy | 多因子策略 |

### 策略切换

```python
runner.set_strategy('macd')  # 切换到MACD策略
runner.set_strategy('trend')  # 切换到趋势策略
```

---

## 绩效报告

### 报告内容

```python
report = runner.generate_report()
```

报告包含：
- **账户概览**: 初始资金、当前现金、持仓市值、总资产、盈亏
- **持仓明细**: 每只股票的持仓数量、成本、当前价、盈亏
- **交易统计**: 成交次数、胜率统计
- **策略信息**: 当前策略、持仓限制

### 保存状态

```python
runner.save_state('trading_state.json')
```

---

## 命令行参数

### 模式选择 (`--mode`)

| 模式 | 描述 |
|------|------|
| `select` | 选股模式 |
| `backtest` | 并行回测模式 |
| `trade` | 模拟交易模式 |
| `optimize` | 策略优化模式 |
| `report` | 报告生成模式 |

### 通用参数

| 参数 | 简写 | 默认值 | 描述 |
|------|------|--------|------|
| `--cash` | `-c` | 100000 | 初始资金 |
| `--strategy` | `-s` | trend | 交易策略 |
| `--pool` | `-p` | blue_chip | 股票池类型 |
| `--top` | `-t` | 10 | 选股数量 |
| `--days` | `-d` | 365 | 回测天数 |
| `--save` | | None | 状态保存路径 |

### 策略选项

- `trend` - 均线趋势策略
- `macd` - MACD策略
- `momentum` - 动量策略
- `bollinger` - 布林带策略
- `multi` - 多因子策略

### 股票池选项

- `blue_chip` - 蓝筹股
- `etf` - ETF
- `tradeable` - 可交易标的(蓝筹+ETF+行业龙头)
- `all` - 所有股票

---

## 示例

### 示例1: 完整选股-回测-交易流程

```python
from sim_trading_runner import SimTradingRunner

# 1. 创建运行器
runner = SimTradingRunner(initial_cash=100000)
runner.set_strategy('trend')

# 2. 趋势选股
print("=== 选股 ===")
candidates = runner.select_stocks(
    method='trend',
    top_n=10,
    stock_type='blue_chip'
)

# 3. 并行回测
print("\n=== 回测 ===")
codes = [c['code'] for c in candidates]
result = runner.backtest_stocks(codes)

# 4. 模拟交易
print("\n=== 交易 ===")
runner.run_trading_cycle(codes)

# 5. 生成报告
print("\n=== 报告 ===")
runner.generate_report()
```

### 示例2: 批量回测所有蓝筹股

```python
runner = SimTradingRunner(initial_cash=100000)
runner.parallel_backtest_multi_stocks(
    stock_type='blue_chip',
    strategy_name='trend'
)
```

### 示例3: 策略优化

```python
runner = SimTradingRunner(initial_cash=100000)
best = runner.optimize_strategy()

# 使用最优参数创建策略
from strategy_framework import TrendFollowingStrategy
best_strategy = TrendFollowingStrategy(
    best['fast_period'],
    best['slow_period']
)
```

### 示例4: 命令行完整流程

```bash
# 1. 选股
python sim_trading_runner.py --mode select --pool blue_chip --top 10

# 2. 回测
python sim_trading_runner.py --mode backtest --pool blue_chip --strategy trend

# 3. 模拟交易
python sim_trading_runner.py --mode trade --pool tradeable --cash 100000

# 4. 策略优化
python sim_trading_runner.py --mode optimize

# 5. 查看报告
python sim_trading_runner.py --mode report
```

---

## 文件结构

```
quant_system/
├── stock_pool.py              # 股票池管理
├── sim_trading_runner.py      # 模拟盘运行器
├── paper_trading.py          # 模拟交易核心
├── selectors/
│   └── stock_selector.py     # 选股模块
├── backtests/
│   ├── backtest_engine.py    # 回测引擎
│   └── parallel_backtest_engine.py  # 并行回测
├── strategy_framework.py      # 策略框架
└── docs/
    └── PAPER_TRADING_GUIDE.md  # 本文档
```

---

## 注意事项

1. **数据限制**: 模拟交易使用AKShare免费数据，可能存在延迟
2. **风控第一**: 始终遵守风控规则，不要超过仓位限制
3. **回测偏差**: 历史回测不代表未来收益
4. **策略适配**: 不同市场环境需要不同策略
5. **持续优化**: 定期优化策略参数以适应市场变化
