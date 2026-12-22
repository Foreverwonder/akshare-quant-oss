"""
对比旧版趋势策略 vs 增强版趋势策略的回测表现
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.backtest.engine import BacktestEngine
from strategy_framework import TrendFollowingStrategy

# 回测参数一致
CODES = ["600519", "000001", "300750", "000002", "601318"]
START = "20240601"
END = "20260325"

print("=" * 80)
print("策略胜率对比验证：旧版 vs 增强版")
print("=" * 80)

# === 旧版策略 (no filters) ===
print("\n--- 旧版策略 (仅均线交叉) ---")
old_strategy = TrendFollowingStrategy(
    short_ma=5, long_ma=20,
    enable_adx_filter=False,
    enable_volume_filter=False,
    enable_rsi_filter=False
)
old_engine = BacktestEngine(initial_cash=100000.0, enable_limit_filter=False)
old_result = old_engine.run_backtest(old_strategy, CODES, START, END)

print(f"  策略: {old_result.strategy_name}")
print(f"  总收益: {old_result.total_return:.2%}")
print(f"  最大回撤: {old_result.max_drawdown:.2%}")
print(f"  夏普比率: {old_result.sharpe_ratio:.2f}")
print(f"  交易次数: {old_result.trade_count}")
win_rate_old = old_result.win_rate

# === 增强版策略 (全过滤开启) ===
print("\n--- 增强版策略 (ADX + 成交量 + RSI) ---")
new_strategy = TrendFollowingStrategy(
    short_ma=5, long_ma=20,
    adx_threshold=25.0,
    enable_adx_filter=True,
    enable_volume_filter=True,
    enable_rsi_filter=True
)
new_engine = BacktestEngine(initial_cash=100000.0, enable_limit_filter=True)
new_result = new_engine.run_backtest(new_strategy, CODES, START, END)

print(f"  策略: {new_strategy.name}")
print(f"  总收益: {new_result.total_return:.2%}")
print(f"  最大回撤: {new_result.max_drawdown:.2%}")
print(f"  夏普比率: {new_result.sharpe_ratio:.2f}")
print(f"  交易次数: {new_result.trade_count}")
win_rate_new = new_result.win_rate


# === 对比 ===
print("\n" + "=" * 80)
print("对比分析")
print("=" * 80)
print(f"{'指标':<20} {'旧版':>12} {'增强版':>12} {'变化':>12}")
print("-" * 60)
print(f"{'胜率':<20} {win_rate_old:>11.2%} {win_rate_new:>11.2%} {(win_rate_new - win_rate_old):>+11.2%}")
print(f"{'总收益':<18} {old_result.total_return:>11.2%} {new_result.total_return:>11.2%} {(new_result.total_return - old_result.total_return):>+11.2%}")
print(f"{'最大回撤':<18} {old_result.max_drawdown:>11.2%} {new_result.max_drawdown:>11.2%} {(new_result.max_drawdown - old_result.max_drawdown):>+11.2%}")
print(f"{'夏普比率':<18} {old_result.sharpe_ratio:>11.2f} {new_result.sharpe_ratio:>11.2f} {(new_result.sharpe_ratio - old_result.sharpe_ratio):>+11.2f}")
print(f"{'交易次数':<18} {old_result.trade_count:>11d} {new_result.trade_count:>11d} {(new_result.trade_count - old_result.trade_count):>+11d}")
print("=" * 80)

if win_rate_new > win_rate_old:
    improvement = win_rate_new - win_rate_old
    print(f"[OK] 增强版胜率提升: {(improvement):.2%}")
else:
    delta = win_rate_old - win_rate_new
    print(f"[NOTE] 胜率差异: {delta:.2%}")

if new_result.max_drawdown < old_result.max_drawdown:
    print(f"[OK] 增强版回撤改善: {(old_result.max_drawdown - new_result.max_drawdown):.2%}")
