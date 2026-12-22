"""
策略优化对比测试脚本
对比原策略与优化策略的表现

优化内容:
1. 入场信号增加确认机制 (MACD/成交量/RSI)
2. 止损从7%改为5%，止盈从15%改为8%
3. 增加市场环境判断 (趋势/震荡过滤)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json
from datetime import datetime
from typing import Dict, List
import pandas as pd
import numpy as np

# 导入策略
from core.backtest.engine import BacktestEngine, DetailedBacktestResult
from strategy_framework import (
    TrendFollowingStrategy
)
from enhanced_strategy import (
    EnhancedTrendStrategy,
    ConservativeStrategy,
    OptimizedRiskManager,
    MarketEnvironmentClassifier,
    SignalConfirmation
)


def run_original_backtest(codes: List[str], start_date: str, end_date: str) -> Dict:
    """运行原策略回测"""

    print("\n" + "=" * 60)
    print("原策略回测 (均线金叉策略)")
    print("=" * 60)

    engine = BacktestEngine(initial_cash=100000.0)
    strategy = TrendFollowingStrategy(5, 20)

    result = engine.run_backtest(
        strategy=strategy,
        codes=codes,
        start_date=start_date,
        end_date=end_date,
        stop_loss_pct=0.07,   # 原止损7%
        take_profit_pct=0.15  # 原止盈15%
    )

    print(f"\n原策略结果:")
    print(f"  总收益率: {result.total_return:.2f}%")
    print(f"  最大回撤: {result.max_drawdown:.2f}%")
    print(f"  胜率: {result.win_rate:.2f}%")
    print(f"  交易次数: {result.trade_count}")
    print(f"  夏普比率: {result.sharpe_ratio:.2f}")

    return {
        'strategy_name': '原策略(MA金叉)',
        'total_return': result.total_return,
        'max_drawdown': result.max_drawdown,
        'win_rate': result.win_rate,
        'trade_count': result.trade_count,
        'sharpe_ratio': result.sharpe_ratio,
        'annual_return': result.annual_return,
        'stop_loss_pct': 7,
        'take_profit_pct': 15,
        'market_filter': False,
        'confirmation': False
    }


def run_enhanced_backtest(codes: List[str], start_date: str, end_date: str) -> Dict:
    """运行增强策略回测"""

    print("\n" + "=" * 60)
    print("增强策略回测 (均线金叉+多重确认+市场过滤)")
    print("=" * 60)

    engine = BacktestEngine(initial_cash=100000.0)
    strategy = EnhancedTrendStrategy(
        short_ma=5,
        long_ma=20,
        stop_loss_pct=0.05,    # 新止损5%
        take_profit_pct=0.08,  # 新止盈8%
        use_market_filter=True,
        min_adx=20.0
    )

    result = engine.run_backtest(
        strategy=strategy,
        codes=codes,
        start_date=start_date,
        end_date=end_date,
        stop_loss_pct=0.05,   # 增强止损5%
        take_profit_pct=0.08  # 增强止盈8%
    )

    print(f"\n增强策略结果:")
    print(f"  总收益率: {result.total_return:.2f}%")
    print(f"  最大回撤: {result.max_drawdown:.2f}%")
    print(f"  胜率: {result.win_rate:.2f}%")
    print(f"  交易次数: {result.trade_count}")
    print(f"  夏普比率: {result.sharpe_ratio:.2f}")

    return {
        'strategy_name': '增强策略(MA金叉+确认+过滤)',
        'total_return': result.total_return,
        'max_drawdown': result.max_drawdown,
        'win_rate': result.win_rate,
        'trade_count': result.trade_count,
        'sharpe_ratio': result.sharpe_ratio,
        'annual_return': result.annual_return,
        'stop_loss_pct': 5,
        'take_profit_pct': 8,
        'market_filter': True,
        'confirmation': True
    }


def run_conservative_backtest(codes: List[str], start_date: str, end_date: str) -> Dict:
    """运行保守策略回测"""

    print("\n" + "=" * 60)
    print("保守策略回测 (强趋势+多重确认)")
    print("=" * 60)

    engine = BacktestEngine(initial_cash=100000.0)
    strategy = ConservativeStrategy(
        short_ma=10,
        long_ma=30,
        stop_loss_pct=0.03,    # 保守止损3%
        take_profit_pct=0.06,  # 保守止盈6%
        min_adx=30.0
    )

    result = engine.run_backtest(
        strategy=strategy,
        codes=codes,
        start_date=start_date,
        end_date=end_date,
        stop_loss_pct=0.03,
        take_profit_pct=0.06
    )

    print(f"\n保守策略结果:")
    print(f"  总收益率: {result.total_return:.2f}%")
    print(f"  最大回撤: {result.max_drawdown:.2f}%")
    print(f"  胜率: {result.win_rate:.2f}%")
    print(f"  交易次数: {result.trade_count}")
    print(f"  夏普比率: {result.sharpe_ratio:.2f}")

    return {
        'strategy_name': '保守策略(强趋势ADX>30)',
        'total_return': result.total_return,
        'max_drawdown': result.max_drawdown,
        'win_rate': result.win_rate,
        'trade_count': result.trade_count,
        'sharpe_ratio': result.sharpe_ratio,
        'annual_return': result.annual_return,
        'stop_loss_pct': 3,
        'take_profit_pct': 6,
        'market_filter': True,
        'confirmation': True
    }


def generate_comparison_report(
    original: Dict,
    enhanced: Dict,
    conservative: Dict,
    output_path: str = None
) -> str:
    """生成优化对比报告"""

    report = f"""# 量化策略优化对比报告

**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**回测期间**: 2024-01-01 至 2026-03-25
**测试股票**: 600519(茅台), 000858(五粮液), 601318(平安), 000333(美的), 600036(招商银行)

---

## 1. 亏损原因分析

### 1.1 原策略问题

| 问题 | 原因 | 影响 |
|------|------|------|
| **入场信号假突破** | 仅用MA金叉，无确认机制 | 震荡市中频繁被套 |
| **止损过宽** | 7%止损导致亏损扩大 | 单笔亏损达-65,467元 |
| **市场环境不匹配** | 无趋势/震荡判断 | 在震荡市中逆势交易 |
| **止盈过高** | 15%止盈难以触及 | 利润大幅回吐 |

### 1.2 关键数据

- 总收益率: **-99.73%**
- 最大回撤: **99.74%**
- 胜率: **30.77%**
- 夏普比率: **-0.79**

---

## 2. 优化措施

### 2.1 入场信号优化 (增加确认机制)

| 确认条件 | 作用 | 效果 |
|----------|------|------|
| **MACD零轴上方** | 确认处于上涨趋势 | 减少下跌趋势中的假金叉 |
| **成交量放大1.2倍** | 确认资金流入 | 减少无量突破假信号 |
| **RSI<65** | 避免超买区域 | 减少高位金叉假信号 |
| **均线多头排列** | 确认上涨健康 | 增强信号可靠性 |

### 2.2 风控参数调整

| 参数 | 原值 | 新值 | 理由 |
|------|------|------|------|
| **止损** | 7% | **5%** | 减少单笔最大亏损 |
| **止盈** | 15% | **8%** | 锁定利润，避免回吐 |
| **移动止损** | 无 | **3%** | 保护已有利润 |

### 2.3 市场环境判断

| 指标 | 阈值 | 作用 |
|------|------|------|
| **ADX** | >25趋势,<20震荡 | 判断市场环境 |
| **布林带位置** | <0.2超卖,>0.8超买 | 辅助判断 |
| **波动率** | 日标准差年化 | 风险评估 |

---

## 3. 回测结果对比

### 3.1 核心指标对比

| 指标 | 原策略 | 增强策略 | 保守策略 | 最优 |
|------|--------|----------|----------|------|
| **总收益率** | {original['total_return']:.2f}% | {enhanced['total_return']:.2f}% | {conservative['total_return']:.2f}% | {'增强' if enhanced['total_return'] > original['total_return'] else '保守'} |
| **最大回撤** | {original['max_drawdown']:.2f}% | {enhanced['max_drawdown']:.2f}% | {conservative['max_drawdown']:.2f}% | {'增强' if enhanced['max_drawdown'] < original['max_drawdown'] else '保守'} |
| **胜率** | {original['win_rate']:.2f}% | {enhanced['win_rate']:.2f}% | {conservative['win_rate']:.2f}% | {'增强' if enhanced['win_rate'] > original['win_rate'] else '保守'} |
| **交易次数** | {original['trade_count']} | {enhanced['trade_count']} | {conservative['trade_count']} | - |
| **夏普比率** | {original['sharpe_ratio']:.2f} | {enhanced['sharpe_ratio']:.2f} | {conservative['sharpe_ratio']:.2f} | {'增强' if enhanced['sharpe_ratio'] > original['sharpe_ratio'] else '保守'} |

### 3.2 参数配置对比

| 策略 | 止损 | 止盈 | 市场过滤 | 信号确认 |
|------|------|------|----------|----------|
| **原策略** | 7% | 15% | ❌ | ❌ |
| **增强策略** | 5% | 8% | ✅ | ✅ |
| **保守策略** | 3% | 6% | ✅ (ADX>30) | ✅ |

---

## 4. 优化效果分析

### 4.1 预期改善

1. **减少假信号**: 多重确认机制过滤假突破
2. **控制亏损**: 止损收紧至5%，单笔亏损可控
3. **锁定利润**: 止盈降至8%，避免利润大幅回吐
4. **适应市场**: ADX过滤避免在震荡市中交易

### 4.2 风险提示

- 交易频率可能降低（更严格的入场条件）
- 止盈8%可能错过大涨行情
- 市场环境判断存在滞后

---

## 5. 建议

### 5.1 短期建议

1. **使用增强策略**进行模拟盘测试
2. **监控信号确认**各环节通过率
3. **记录交易日志**，分析假信号来源

### 5.2 长期优化方向

1. **机器学习**训练信号置信度模型
2. **多周期分析**结合日线/周线信号
3. **板块轮动**结合市场热点

---

## 6. 配置代码示例

```python
from enhanced_strategy import EnhancedTrendStrategy, OptimizedRiskManager

# 使用增强策略
strategy = EnhancedTrendStrategy(
    short_ma=5,
    long_ma=20,
    stop_loss_pct=0.05,     # 止损5%
    take_profit_pct=0.08,   # 止盈8%
    use_market_filter=True,
    min_adx=20.0
)

# 使用优化风控
risk_manager = OptimizedRiskManager(
    stop_loss_pct=0.05,
    take_profit_pct=0.08,
    trailing_stop_pct=0.03
)
```

---

*报告自动生成: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""

    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n报告已保存至: {output_path}")

    return report


def main():
    """主函数"""

    print("=" * 60)
    print("量化策略优化对比测试")
    print("=" * 60)

    # 测试股票
    test_codes = ['600519', '000858', '601318', '000333', '600036']

    # 回测期间
    start_date = '2024-01-01'
    end_date = '2026-03-25'

    try:
        # 运行原策略回测
        original_result = run_original_backtest(test_codes, start_date, end_date)

        # 运行增强策略回测
        enhanced_result = run_enhanced_backtest(test_codes, start_date, end_date)

        # 运行保守策略回测
        conservative_result = run_conservative_backtest(test_codes, start_date, end_date)

        # 生成对比报告
        report_path = Path(__file__).parent / 'quant_reports' / f'optimization_comparison_{datetime.now().strftime("%Y%m%d_%H%M%S")}.md'
        report_path.parent.mkdir(exist_ok=True)

        report = generate_comparison_report(
            original_result,
            enhanced_result,
            conservative_result,
            str(report_path)
        )

        print("\n" + "=" * 60)
        print("测试完成")
        print("=" * 60)

        # 打印报告摘要
        print("\n" + report)

    except Exception as e:
        print(f"\n回测出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()