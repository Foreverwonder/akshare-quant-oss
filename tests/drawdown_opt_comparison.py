# -*- coding: utf-8 -*-
"""
回撤优化对比测试
比较不同回撤优化方案的效果

方案:
1. 基线: 增强版策略 (ADX+量+RSI) - 27.98%回撤
2. 方案A: 动态仓位控制 (回撤时降仓)
3. 方案B: 更严格止损 (5%止损 + 3%移动止损)
4. 方案C: 方案A + B 组合
5. 方案D: 更高ADX阈值 (30) + 动态仓位
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from strategy_framework import (
    TrendFollowingStrategy, RiskManager, DynamicDrawdownSizer,
)
from core.backtest.engine import BacktestEngine

CODES = ["600519", "000001", "300750", "000002", "601318"]
START = "20240601"
END = "20260325"

def run_config(name, strategy, risk_manager=None, drawdown_sizer=None):
    """运行单个配置"""
    engine = BacktestEngine(
        initial_cash=100000.0,
        enable_limit_filter=True,
        risk_manager=risk_manager,
        drawdown_sizer=drawdown_sizer,
    )
    result = engine.run_backtest(strategy, CODES, START, END)
    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"{'='*70}")
    print(f"  策略: {result.strategy_name}")
    print(f"  总收益率: {result.total_return:+.2f}%")
    print(f"  年化收益: {result.annual_return:+.2f}%")
    print(f"  最大回撤: {result.max_drawdown:.2f}%")
    print(f"  夏普比率: {result.sharpe_ratio:.2f}")
    print(f"  Sortino:  {result.sortino_ratio:.2f}")
    print(f"  Calmar:   {result.calmar_ratio:.2f}")
    print(f"  波动率:   {result.volatility:.2f}%")
    print(f"  胜率:     {result.win_rate:.2f}")
    print(f"  交易次数: {result.trade_count}")

    # 打印交易明细
    if result.trades:
        print(f"\n  交易明细:")
        for t in result.trades:
            notes_str = f" ({t.notes})" if hasattr(t, 'notes') and t.notes else ""
            print(f"    {t.date} | {t.action:4s} | {t.code} | {t.price:>8.2f} | {t.shares:>6d} shares | PnL: {t.pnl:+8.2f}{notes_str}")

    # 回撤曲线
    if result.portfolio_values:
        values = [v['value'] for v in result.portfolio_values]
        peak = values[0]
        max_dd = 0.0
        max_dd_date = ""
        for v in result.portfolio_values:
            peak = max(peak, v['value'])
            dd = (peak - v['value']) / peak if peak > 0 else 0
            if dd > max_dd:
                max_dd = dd
                max_dd_date = v['date']
        print(f"\n  Max-DD date: {max_dd_date} ({max_dd*100:.2f}%)")
        start_val = values[0]
        end_val = values[-1]
        print(f"  Value: {start_val:,.0f} -> {end_val:,.0f}")

    return result


print("=" * 70)
print("  量化策略回撤优化对比测试")
print(f"  回测区间: {START} ~ {END}")
print(f"  股票池: {', '.join(CODES)}")
print("=" * 70)

results = {}

# ============================================================
# 方案0: 基线 (增强版策略, 无风险管理器 = 用引擎内置RiskManager)
# ============================================================
print("\n\n>>> 方案0: 基线 - 增强版策略 (ADX+量+RSI) + 7%止损 + 5%移动止损")
baseline_strategy = TrendFollowingStrategy(
    short_ma=5, long_ma=20,
    adx_threshold=25.0,
    enable_adx_filter=True,
    enable_volume_filter=True,
    enable_rsi_filter=True,
)
baseline_risk = RiskManager(
    stop_loss_pct=0.07,
    take_profit_pct=0.15,
    trailing_stop_pct=0.05,
    max_position_pct=0.20,
)
results['baseline'] = run_config("基线", baseline_strategy, risk_manager=baseline_risk)

# ============================================================
# 方案A: 动态仓位控制 (回撤时降仓)
# ============================================================
print("\n\n>>> 方案A: 动态仓位控制 (max_dd=20%, power=1.5)")
sizer_a = DynamicDrawdownSizer(max_allowed_dd=0.20, power=1.5, min_position_pct=0.25)
strategy_a = TrendFollowingStrategy(
    short_ma=5, long_ma=20,
    adx_threshold=25.0,
    enable_adx_filter=True,
    enable_volume_filter=True,
    enable_rsi_filter=True,
)
risk_a = RiskManager(
    stop_loss_pct=0.07,
    take_profit_pct=0.15,
    trailing_stop_pct=0.05,
    max_position_pct=0.20,
    drawdown_sizer=sizer_a,
)
results['dynamic_position'] = run_config(
    "方案A: 动态仓位控制", strategy_a, risk_manager=risk_a, drawdown_sizer=sizer_a
)

# ============================================================
# 方案B: 更严格止损 (5%止损 + 3%移动止损)
# ============================================================
print("\n\n>>> 方案B: 更严格止损 (5%止损 + 3%移动止损)")
strategy_b = TrendFollowingStrategy(
    enable_adx_filter=True, enable_volume_filter=True, enable_rsi_filter=True,
)
risk_b = RiskManager(
    stop_loss_pct=0.05,       # 5%止损 (更紧)
    take_profit_pct=0.12,     # 12%止盈
    trailing_stop_pct=0.03,   # 3%移动止损 (更紧)
    max_position_pct=0.20,
)
results['tighter_stop'] = run_config(
    "方案B: 更严格止损", strategy_b, risk_manager=risk_b
)

# ============================================================
# 方案C: 动态仓位 + 更严格止损 (A + B)
# ============================================================
print("\n\n>>> 方案C: 动态仓位 + 严格止损")
sizer_c = DynamicDrawdownSizer(max_allowed_dd=0.15, power=1.5, min_position_pct=0.20)
strategy_c = TrendFollowingStrategy(
    enable_adx_filter=True, enable_volume_filter=True, enable_rsi_filter=True,
)
risk_c = RiskManager(
    stop_loss_pct=0.05,
    take_profit_pct=0.12,
    trailing_stop_pct=0.03,
    max_position_pct=0.20,
    drawdown_sizer=sizer_c,
)
results['combined'] = run_config(
    "方案C: 动态仓位 + 严格止损", strategy_c,
    risk_manager=risk_c, drawdown_sizer=sizer_c
)

# ============================================================
# 方案D: 更高ADX阈值 (30) + 动态仓位
# ============================================================
print("\n\n>>> 方案D: 更高ADX阈值 (30) + 动态仓位")
sizer_d = DynamicDrawdownSizer(max_allowed_dd=0.18, power=2.0, min_position_pct=0.20)
strategy_d = TrendFollowingStrategy(
    short_ma=5, long_ma=20,
    adx_threshold=30.0,       # 更高阈值, 只做强趋势
    enable_adx_filter=True,
    enable_volume_filter=True,
    enable_rsi_filter=True,
)
risk_d = RiskManager(
    stop_loss_pct=0.05,
    take_profit_pct=0.15,
    trailing_stop_pct=0.04,
    max_position_pct=0.20,
    drawdown_sizer=sizer_d,
)
results['high_adx'] = run_config(
    "方案D: 高ADX + 动态仓位", strategy_d,
    risk_manager=risk_d, drawdown_sizer=sizer_d
)

# ============================================================
# 方案E: 较宽松的动态仓位 (max_dd=25%, 更温和的衰减)
# ============================================================
print("\n\n>>> 方案E: 温和动态仓位 (max_dd=25%, power=1.0)")
sizer_e = DynamicDrawdownSizer(max_allowed_dd=0.25, power=1.0, min_position_pct=0.30)
strategy_e = TrendFollowingStrategy(
    enable_adx_filter=True, enable_volume_filter=True, enable_rsi_filter=True,
)
risk_e = RiskManager(
    stop_loss_pct=0.06,
    take_profit_pct=0.15,
    trailing_stop_pct=0.04,
    max_position_pct=0.20,
    drawdown_sizer=sizer_e,
)
results['gentle_dd'] = run_config(
    "方案E: 温和动态仓位", strategy_e,
    risk_manager=risk_e, drawdown_sizer=sizer_e
)

# ============================================================
# 方案F: 最优组合 (基于前面结果微调)
# ============================================================
print("\n\n>>> 方案F: 最优组合")
sizer_f = DynamicDrawdownSizer(max_allowed_dd=0.18, power=1.5, min_position_pct=0.25)
strategy_f = TrendFollowingStrategy(
    short_ma=5, long_ma=20,
    adx_threshold=28.0,       # 适中ADX阈值
    enable_adx_filter=True,
    enable_volume_filter=True,
    enable_rsi_filter=True,
)
risk_f = RiskManager(
    stop_loss_pct=0.05,
    take_profit_pct=0.15,
    trailing_stop_pct=0.035,
    max_position_pct=0.20,
    drawdown_sizer=sizer_f,
)
results['optimal'] = run_config(
    "方案F: 最优组合", strategy_f,
    risk_manager=risk_f, drawdown_sizer=sizer_f
)

# ============================================================
# 汇总对比
# ============================================================
print("\n\n" + "=" * 80)
print("  汇总对比")
print("=" * 80)
print(f"{'方案':<24} {'收益率%':>10} {'回撤%':>10} {'夏普':>8} {'Sortino':>10} {'Calmar':>8} {'交易数':>8}")
print("-" * 80)

for name, result in results.items():
    print(f"{name:<24} {result.total_return:>10.2f} {result.max_drawdown:>10.2f} "
          f"{result.sharpe_ratio:>8.2f} {result.sortino_ratio:>10.2f} "
          f"{result.calmar_ratio:>8.2f} {result.trade_count:>8d}")

print("-" * 80)
print(f"{'基线':<24} {results['baseline'].total_return:>10.2f} {results['baseline'].max_drawdown:>10.2f} "
      f"{results['baseline'].sharpe_ratio:>8.2f} {results['baseline'].sortino_ratio:>10.2f} "
      f"{results['baseline'].calmar_ratio:>8.2f} {results['baseline'].trade_count:>8d}")

# 找出最优方案 (回撤 ≤ 20% 时夏普最高)
valid = [(n, r) for n, r in results.items() if n != 'baseline' and r.max_drawdown <= 20.0]
if valid:
    best = max(valid, key=lambda x: x[1].sharpe_ratio)
    print(f"\n[OK] 最优方案: {best[0]}, 回撤={best[1].max_drawdown:.2f}%, 夏普={best[1].sharpe_ratio:.2f}")
    baseline_dd = results['baseline'].max_drawdown
    improvement = (baseline_dd - best[1].max_drawdown) / baseline_dd * 100
    print(f"     回撤改善: {improvement:.1f}%")
    sharpe_diff = best[1].sharpe_ratio - results['baseline'].sharpe_ratio
    print(f"     夏普变化: {sharpe_diff:+.2f}")
else:
    # 如果都没有达到20%, 选回撤最低的
    best_dd = min([(n, r) for n, r in results.items() if n != 'baseline'],
                  key=lambda x: x[1].max_drawdown)
    print(f"\n[WARN] 没有方案达到20%回撤目标")
    print(f"     最低回撤方案: {best_dd[0]}, 回撤={best_dd[1].max_drawdown:.2f}%")
    baseline_dd = results['baseline'].max_drawdown
    improvement = (baseline_dd - best_dd[1].max_drawdown) / baseline_dd * 100
    print(f"     回撤改善: {improvement:.1f}%")

print(f"\n[目标] 最大回撤 ≤ 20%, 夏普 >= {results['baseline'].sharpe_ratio:.2f}")
