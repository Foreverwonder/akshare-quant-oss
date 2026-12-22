"""
Example Strategy Plugins
=======================
Demonstrates the @strategy_plugin decorator.
Reference implementations for plugin authors.
"""

from typing import List

import pandas as pd

from core.strategy.base import BaseStrategy
from core.strategy.plugins import strategy_plugin


@strategy_plugin(
    name="ExampleBreakoutStrategy",
    author="ECC",
    version="1.0.0",
    tags=["breakout", "volume", "example"],
    description=(
        "An example breakout strategy that buys when price breaks above "
        "a rolling high threshold with above-average volume."
    ),
)
class ExampleBreakoutStrategy(BaseStrategy):
    """Simple breakout strategy for demonstration.

    Signal logic:
    - BUY: close > rolling_high AND volume > rolling_avg_volume * 1.2
    - SELL: close < rolling_low
    - HOLD: otherwise
    """

    def __init__(self):
        super().__init__()
        self.window = 20
        self.volume_threshold = 1.2

    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        if df is None or len(df) < self.window + 1:
            return ["HOLD"]

        closes = df["close"].values
        volumes = df["volume"].values if "volume" in df.columns else None

        recent_closes = closes[: -1]
        current_close = closes[-1]

        rolling_high = max(recent_closes[-self.window :])
        rolling_low = min(recent_closes[-self.window :])

        if volumes is not None:
            recent_volumes = volumes[: -1]
            avg_volume = recent_volumes[-self.window :].mean()
            current_volume = volumes[-1]

            if (
                current_close > rolling_high
                and current_volume > avg_volume * self.volume_threshold
            ):
                return ["BUY"]
            elif current_close < rolling_low:
                return ["SELL"]
        else:
            if current_close > rolling_high:
                return ["BUY"]
            elif current_close < rolling_low:
                return ["SELL"]

        return ["HOLD"]


@strategy_plugin(
    name="ExampleRSIStrategy",
    author="ECC",
    version="1.0.0",
    tags=["mean-reversion", "rsi", "example"],
    description=(
        "An example mean-reversion strategy using RSI. "
        "Buys oversold conditions and sells overbought conditions."
    ),
)
class ExampleRSIStrategy(BaseStrategy):
    """RSI-based mean-reversion strategy for demonstration.

    Signal logic:
    - BUY: RSI < oversold_threshold (default 30)
    - SELL: RSI > overbought_threshold (default 70)
    - HOLD: otherwise
    """

    def __init__(self):
        super().__init__()
        self.oversold = 30.0
        self.overbought = 70.0

    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        if df is None or "close" not in df.columns or len(df) < 15:
            return ["HOLD"]

        # Compute a simple RSI
        deltas = df["close"].diff().values
        gains = [max(d, 0) for d in deltas]
        losses = [-min(d, 0) for d in deltas]

        avg_gain = sum(gains[-14:]) / 14 if len(gains) >= 14 else sum(gains) / max(len(gains), 1)
        avg_loss = sum(losses[-14:]) / 14 if len(losses) >= 14 else sum(losses) / max(len(losses), 1)

        if avg_loss == 0:
            rsi = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi = 100.0 - (100.0 / (1.0 + rs))

        if rsi < self.oversold:
            return ["BUY"]
        elif rsi > self.overbought:
            return ["SELL"]
        else:
            return ["HOLD"]
