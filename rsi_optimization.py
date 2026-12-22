#!/usr/bin/env python
"""RSI Parameter Optimization Script"""
import sys
sys.path.insert(0, '.')

from backtests.backtest_engine import BacktestEngine
from strategy_framework import MomentumStrategy

engine = BacktestEngine(initial_cash=100000)
results = {}

for period in [7, 9, 14, 21]:
    strategy = MomentumStrategy(rsi_period=period)
    try:
        result = engine.run_backtest(strategy, ['600519', '000858', '601318'], end_date='20260325')
        results[period] = {
            'return': result.total_return,
            'sharpe': getattr(result, 'sharpe_ratio', 0),
            'trades': result.trade_count,
            'drawdown': getattr(result, 'max_drawdown', 0)
        }
        print(f'RSI Period {period}: Return={results[period]["return"]:.2f}%, Sharpe={results[period]["sharpe"]:.2f}, Trades={results[period]["trades"]}, DD={results[period]["drawdown"]:.2f}%')
    except Exception as e:
        results[period] = {'error': str(e)}
        print(f'RSI Period {period}: ERROR - {e}')

# Find best period by Sharpe ratio
valid_results = {k: v for k, v in results.items() if 'error' not in v}
if valid_results:
    best_period = max(valid_results.keys(), key=lambda p: valid_results[p]['sharpe'])
    print(f'\nBest RSI Period: {best_period} (Sharpe: {valid_results[best_period]["sharpe"]:.2f})')
