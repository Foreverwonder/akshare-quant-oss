# 量化交易系统示例代码

本目录包含量化交易系统的使用示例。

## 示例文件

| 文件 | 描述 |
|------|------|
| `01_basic_usage.py` | 基础功能演示：资金管理、信号通知、自动交易、风控日志 |
| `02_dca_investment.py` | 雪球定投策略：固定金额、估值调整、组合定投 |
| `03_strategy_optimization.py` | 策略参数优化：网格搜索、随机搜索、贝叶斯优化、步行forward验证 |

## 运行示例

```bash
# 设置UTF-8编码（Windows环境）
set PYTHONIOENCODING=utf-8

# 运行示例
python examples/01_basic_usage.py
python examples/02_dca_investment.py
python examples/03_strategy_optimization.py
```

## 依赖

所有示例依赖系统已安装的包：
- numpy
- pandas
- requests
- akshare
