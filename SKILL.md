---
name: akshare-quant-oss
description: Open-source A-Share quantitative trading, stock selection, factor mining, backtesting, and paper-trading Agent Skill powered by AKShare, pandas, and numpy.
---

# akshare-quant-oss

Use this skill when the user wants to run A-Share stock screening, strategy backtesting, walk-forward validation, factor mining, risk control checks, or simulated paper trading via AKShare.

## Key Commands

```bash
# 1. Verify environment
python setup_check.py

# 2. Run minimal offline example
python examples/00_minimal_example.py

# 3. Stock selection (paper mode)
python sim_trading_runner.py --mode select --pool blue_chip --top 10

# 4. Run test suite
python -m pytest tests/ -q
```

## Safety & Disclaimer

- Research, backtesting, and paper trading **only** by default. Do NOT execute live broker orders without explicit user confirmation and real-account review.
- Educational and research tool only; **not financial or investment advice**.
