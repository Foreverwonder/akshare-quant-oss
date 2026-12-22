# 最简示例 - 5行代码选股+回测
# 演示: 如何用最少的代码完成一次完整的选股和回测

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from stock_selectors.enhanced_stock_selector import EnhancedStockSelector
from backtests.backtest_engine import BacktestEngine
from strategy_framework import TrendFollowingStrategy

# ── 1. 选股 (20行内完成) ─────────────────────────────────
selector = EnhancedStockSelector(weights={
    'trend': 0.4, 'volume': 0.2,
    'momentum': 0.3, 'volatility': 0.1
})
# 演示用示例股票池
scores = selector.select_stocks(codes=['600519', '000858', '600036', '601318', '000001'])
selector.print_scores(scores)

# ── 2. 回测 (10行内完成) ──────────────────────────────────
engine = BacktestEngine(initial_cash=100_000)
strategy = TrendFollowingStrategy(short_period=5, long_period=20)
top_codes = [code for code, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]]
result = engine.run_backtest(strategy, codes=top_codes)

# ── 3. 输出结果 ───────────────────────────────────────────
print(f"\n{'='*40}")
print(f"  总收益率:  {result.total_return:>8.2f}%")
print(f"  夏普比率:  {result.sharpe_ratio:>8.2f}")
print(f"  最大回撤:  {result.max_drawdown:>8.2f}%")
print(f"  交易次数:  {result.total_trades:>8d}")
print(f"{'='*40}")

# ── 想要实盘信号？加这3行 ─────────────────────────────────
# from signal_notification import SignalNotifier, NotificationConfig
# config = NotificationConfig(enable_desktop=True, enable_feishu=True, feishu_webhook='你的飞书webhook')
# notifier = SignalNotifier(config); notifier.notify_from_result(result)
