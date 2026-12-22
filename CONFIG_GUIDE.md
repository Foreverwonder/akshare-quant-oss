# 量化系统配置指南

> config.yaml 各配置项详解 | 默认值 | 取值范围

---

## 配置结构总览

```yaml
# 数据源配置
data:
  source: akshare          # 数据源: akshare / tushare / ricequant
  cache_dir: ./cache       # 缓存目录
  retry_times: 3           # 重试次数
  timeout: 30              # 超时秒数

# 选股配置
stock_selection:
  pool: blue_chip          # 股票池: blue_chip / etf / tradeable / custom
  top_n: 10                # 选取数量
  min_volume: 10000000    # 最低日成交量(元)

# 回测配置
backtest:
  initial_cash: 100000    # 初始资金(元)
  commission: 0.0003      # 佣金费率(默认万三)
  stamp_tax: 0.001        # 印花税(卖出时收取)
  slippage: 0.0001        # 滑点(成交价上浮)

# 风控配置
risk_control:
  max_position_pct: 0.2   # 单只最大持仓比例
  max_total_position: 0.8 # 总持仓上限比例
  stop_loss: 0.07         # 止损线(7%)
  stop_profit: 0.15        # 止盈线(15%)
  drawdown_limit: 0.15    # 回撤上限

# 策略配置
strategy:
  name: TrendFollowing     # 策略名称
  short_period: 5          # 短期均线周期
  long_period: 20          # 长期均线周期
  volume_factor: 0.3       # 量能权重(0~1)

# 通知配置
notification:
  enable_feishu: true     # 飞书通知
  enable_dingtalk: false   # 钉钉通知
  enable_email: false      # 邮件通知
  enable_desktop: true     # 桌面通知

# 交易时段 (北京时间)
trading_hours:
  morning_start: "09:30"   # 早盘开始
  morning_end: "11:30"    # 早盘结束
  afternoon_start: "13:00" # 午盘开始
  afternoon_end: "15:00"   # 午盘结束
```

---

## 详细参数说明

### data 数据源

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `source` | str | `akshare` | 数据源，当前支持 AKShare（免费） |
| `cache_dir` | str | `./cache` | K线数据本地缓存路径 |
| `retry_times` | int | `3` | 网络请求失败重试次数 |
| `timeout` | int | `30` | 单次请求超时（秒） |

### stock_selection 选股

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `pool` | str | `blue_chip` | 候选股票池名称 |
| `top_n` | int | `10` | 每次选股数量 |
| `min_volume` | float | `10000000` | 最低日成交额（元），低于此值股票不纳入 |

### backtest 回测

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `initial_cash` | float | `100000` | 回测初始资金（元） |
| `commission` | float | `0.0003` | 券商佣金（万分之三，买卖均收） |
| `stamp_tax` | float | `0.001` | 印花税（千分之一，卖出时收） |
| `slippage` | float | `0.0001` | 滑点（成交价的万分之一） |

> **注意**：实际佣金请以券商开户协议为准，印花税为国家强制征收。

### risk_control 风控

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_position_pct` | float | `0.2` | 单只股票最大持仓占总资金比例 |
| `max_total_position` | float | `0.8` | 所有持仓合计上限（留20%现金） |
| `stop_loss` | float | `0.07` | 个股止损线（跌7%自动平仓） |
| `stop_profit` | float | `0.15` | 个股止盈线（涨15%自动平仓） |
| `drawdown_limit` | float | `0.15` | 账户最大回撤上限（达限停止交易） |

### strategy 策略参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `name` | str | `TrendFollowing` | 策略名称标识 |
| `short_period` | int | `5` | 短期均线周期（天） |
| `long_period` | int | `20` | 长期均线周期（天），须 > short_period |
| `volume_factor` | float | `0.3` | 量能因子权重（0=不看量，1=只看量） |

### notification 通知

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enable_feishu` | bool | `true` | 是否启用飞书 WebHook 推送 |
| `enable_dingtalk` | bool | `false` | 是否启用钉钉推送 |
| `enable_email` | bool | `false` | 是否启用邮件推送 |
| `enable_desktop` | bool | `true` | 是否启用系统桌面通知 |

---

## 配置示例

### 保守型配置（低风险）

```yaml
backtest:
  initial_cash: 50000
  commission: 0.0003
  stop_loss: 0.05
  stop_profit: 0.10
  max_position_pct: 0.1
  max_total_position: 0.5
```

### 激进型配置（高风险）

```yaml
backtest:
  initial_cash: 200000
  commission: 0.0002
  stop_loss: 0.10
  stop_profit: 0.25
  max_position_pct: 0.3
  max_total_position: 0.9
```

---

## 常见问题

**Q: 没有 config.yaml 怎么跑？**  
A: 系统有硬编码的默认值，不需要配置文件即可运行。配置文件仅用于自定义参数。

**Q: 如何验证配置是否正确？**  
A: 运行 `python config_validator.py`，会自动检查配置合理性。

**Q: 实盘和模拟盘配置一样吗？**  
A: 实盘需额外配置券商账户信息（参考 `docs/LIVE_TRADING_GUIDE.md`）。
