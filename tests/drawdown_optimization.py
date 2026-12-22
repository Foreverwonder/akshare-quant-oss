# -*- coding: utf-8 -*-
# Drawdown optimization: stop-loss / take-profit / trailing-stop grid search
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.backtest.engine import BacktestEngine
from strategy_framework import TrendFollowingStrategy, RiskManager

CODES = ["600519", "000001", "300750", "000002", "601318"]
START = "20240601"
END = "20260325"

configs = [
    {"sl": 0.05, "tp": 0.10, "ts": 0.03},
    {"sl": 0.07, "tp": 0.15, "ts": 0.05},
    {"sl": 0.08, "tp": 0.20, "ts": 0.05},
    {"sl": 0.10, "tp": 0.15, "ts": 0.05},
    {"sl": 0.10, "tp": 0.20, "ts": 0.07},
    {"sl": 0.12, "tp": 0.25, "ts": 0.08},
    {"sl": 0.00, "tp": 0.00, "ts": 0.00},  # baseline: no risk management
]

print("=" * 80)
print("Drawdown Optimization: Stop-Loss / Take-Profit / Trailing-Stop Grid Search")
print("=" * 80)

results = []

for cfg in configs:
    strategy = TrendFollowingStrategy(
        enable_adx_filter=True,
        enable_volume_filter=True,
        enable_rsi_filter=True
    )
    
    if cfg["sl"] > 0:
        risk_mgr = RiskManager(
            stop_loss_pct=cfg["sl"],
            take_profit_pct=cfg["tp"],
            trailing_stop_pct=cfg["ts"],
            max_position_pct=0.20,
            max_total_position_pct=0.80,
            risk_per_trade_pct=0.02,
        )
        strategy.risk_manager = risk_mgr
    
    engine = BacktestEngine(initial_cash=100000.0, enable_limit_filter=True)
    
    try:
        result = engine.run_backtest(strategy, CODES, START, END)
        results.append({
            "config": cfg,
            "total_return": result.total_return,
            "max_drawdown": result.max_drawdown,
            "sharpe_ratio": result.sharpe_ratio,
            "trade_count": result.trade_count,
            "win_rate": result.win_rate,
            "volatility": result.volatility,
        })
        print(f"  SL={cfg['sl']:.0%} TP={cfg['tp']:.0%} "
              f"Trail={cfg['ts']:.0%} | "
              f"Return:{result.total_return:>+7.2%} DD:{result.max_drawdown:6.2%} "
              f"Sharpe:{result.sharpe_ratio:5.2f} Trades:{result.trade_count:3d} "
              f"WR:{result.win_rate:5.2%}")
    except Exception as e:
        print(f"  SL={cfg['sl']:.0%} TP={cfg['tp']:.0%} "
              f"Trail={cfg['ts']:.0%} | ERROR: {e}")

results.sort(key=lambda r: r["sharpe_ratio"], reverse=True)

print("\n" + "=" * 80)
print("Ranked by Sharpe (best to worst)")
print("=" * 80)

for i, r in enumerate(results, 1):
    cfg = r["config"]
    label = "Baseline" if cfg["sl"] == 0 else f"SL={cfg['sl']:.0%} TP={cfg['tp']:.0%} Trail={cfg['ts']:.0%}"
    print(f"{i:2d}. {label:<38} Sharpe:{r['sharpe_ratio']:5.2f} "
          f"Return:{r['total_return']:>7.2%} DD:{r['max_drawdown']:6.2%} "
          f"WR:{r['win_rate']:5.2%}")

print("=" * 80)

best = results[0]
best_cfg = best["config"]
label = "Baseline" if best_cfg["sl"] == 0 else f"SL={best_cfg['sl']:.0%} TP={best_cfg['tp']:.0%} Trail={best_cfg['ts']:.0%}"
print(f"\nBest config: {label}")
print(f"  Sharpe:{best['sharpe_ratio']:.2f} Return:{best['total_return']:.2%} "
      f"DD:{best['max_drawdown']:.2%} WR:{best['win_rate']:.2%}")
