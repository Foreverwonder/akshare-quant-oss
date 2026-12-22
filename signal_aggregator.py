"""
Signal Aggregator
=================
Signal aggregation, deduplication, conflict resolution, and priority management.

Resolves the problem of multiple strategies generating conflicting or
redundant signals for the same stock.

Features:
- Signal deduplication (same code + type + strategy within time window)
- Signal aggregation (multiple strategies → same signal → merged with resonance boost)
- Conflict detection & resolution (BUY vs SELL for same stock)
- Priority sorting (Critical stop-loss > High conviction > Medium > Low)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Dict, Optional, Tuple

from signal_notification import TradingSignal


# ---------------------------------------------------------------------------
# Priority levels (lower value = higher urgency)
# ---------------------------------------------------------------------------

class SignalPriority(IntEnum):
    CRITICAL = 1   # Stop-loss, circuit breaker
    HIGH = 2       # Take-profit, high-confidence signals
    MEDIUM = 3     # Normal signals
    LOW = 4        # Informational / weak signals


# ---------------------------------------------------------------------------
# Signal grouping
# ---------------------------------------------------------------------------

@dataclass
class SignalGroup:
    """
    A group of individual signals that converge on the same stock + direction.

    When 3 different strategies all emit BUY for the same stock, we get:
    - strategy_count: 3
    - avg_strength: average of all individual strengths
    - resonance_score: bonus factor (1.0 + extra per additional strategy)
    """
    strategy_count: int = 0
    strategies: List[str] = field(default_factory=list)
    avg_strength: float = 0.0
    avg_confidence: float = 0.0
    resonance_score: float = 1.0

    @classmethod
    def from_signals(cls, signals: List[TradingSignal]) -> 'SignalGroup':
        if not signals:
            return cls()

        strategies = [s.strategy for s in signals]
        avg_strength = sum(s.strength for s in signals) / len(signals)

        confidences = [s.confidence for s in signals if s.confidence is not None]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.5

        # Resonance: each additional agreeing strategy adds 0.2 to the score
        resonance_score = 1.0 + (len(signals) - 1) * 0.2

        return cls(
            strategy_count=len(signals),
            strategies=strategies,
            avg_strength=avg_strength,
            avg_confidence=avg_confidence,
            resonance_score=resonance_score,
        )


# ---------------------------------------------------------------------------
# Aggregated output signal wrapper
# ---------------------------------------------------------------------------

@dataclass
class AggregatedSignal:
    """A processed signal with priority and optional group info."""
    signal: TradingSignal
    priority: SignalPriority = SignalPriority.MEDIUM
    group: Optional[SignalGroup] = None

    def sort_key(self) -> Tuple[int, float]:
        """Sort: highest priority first (lowest IntEnum value), then strength."""
        return (self.priority.value, -self.signal.strength)


# ---------------------------------------------------------------------------
# Processing result
# ---------------------------------------------------------------------------

@dataclass
class AggregationResult:
    """Result of processing a batch of signals."""
    signals: List[AggregatedSignal] = field(default_factory=list)
    has_conflicts: bool = False
    conflicts: List[Dict] = field(default_factory=list)
    dedup_count: int = 0
    aggregation_count: int = 0


# ---------------------------------------------------------------------------
# Main aggregator
# ---------------------------------------------------------------------------

class SignalAggregator:
    """
    Aggregate, deduplicate, and prioritize trading signals.

    Usage:
        agg = SignalAggregator(dedup_window=300)
        result = agg.process(signals)
        for agg_sig in result.signals:
            notifier.notify(agg_sig.signal)
    """

    # Keywords that indicate CRITICAL priority
    _CRITICAL_KEYWORDS = [
        '止损', 'stop_loss', '移动止损', 'trailing_stop',
        '熔断', 'circuit_breaker', '清仓', '强制平仓',
    ]
    # Keywords that indicate HIGH priority
    _HIGH_KEYWORDS = [
        '止盈', 'take_profit', '突破', 'breakout', '重大',
    ]

    def __init__(
        self,
        dedup_window: int = 300,
        enable_aggregation: bool = True,
        enable_conflict_resolution: bool = True,
    ):
        self.dedup_window = dedup_window
        self.enable_aggregation = enable_aggregation
        self.enable_conflict_resolution = enable_conflict_resolution
        self._recent_signals: Dict[str, float] = {}  # key → timestamp

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, signals: List[TradingSignal]) -> AggregationResult:
        """
        Process a batch of raw signals through:
        1. Deduplication
        2. Aggregation (same stock + same direction → merged)
        3. Conflict resolution (same stock + different direction → resolved)
        4. Priority assignment & sorting

        Returns AggregationResult with processed signals.
        """
        result = AggregationResult()

        if not signals:
            return result

        # Step 1: Deduplicate
        unique_signals = self._deduplicate(signals)
        result.dedup_count = len(signals) - len(unique_signals)

        # Step 2: Group by (code)
        grouped = self._group_by_stock(unique_signals)

        # Step 3: Process each stock
        for code, (buys, sells) in grouped.items():
            # Step 3a: Aggregate same-direction signals
            agg_buys: List[AggregatedSignal] = []
            agg_sells: List[AggregatedSignal] = []

            if self.enable_aggregation and len(buys) > 1:
                agg_buys.append(self._aggregate_group(buys))
                result.aggregation_count += 1
            elif buys:
                for sig in buys:
                    agg_buys.append(self._make_aggregated(sig))

            if self.enable_aggregation and len(sells) > 1:
                agg_sells.append(self._aggregate_group(sells))
                result.aggregation_count += 1
            elif sells:
                for sig in sells:
                    agg_sells.append(self._make_aggregated(sig))

            # Step 3b: Conflict resolution
            if self.enable_conflict_resolution and agg_buys and agg_sells:
                buy_sigs = [a.signal for a in agg_buys]
                sell_sigs = [a.signal for a in agg_sells]
                conflict_info, winner = self._resolve_conflict(buy_sigs, sell_sigs, code)
                result.conflicts.append(conflict_info)
                result.has_conflicts = True
                # Find the corresponding AggregatedSignal for the winner
                all_agg = agg_buys + agg_sells
                winner_agg = next((a for a in all_agg if a.signal is winner),
                                  self._make_aggregated(winner))
                result.signals.append(winner_agg)
            else:
                # No conflict — add all remaining
                for agg in agg_buys + agg_sells:
                    result.signals.append(agg)

        # Step 4: Sort by priority
        result.signals.sort(key=lambda s: s.sort_key())

        return result

    # ------------------------------------------------------------------
    # Priority detection
    # ------------------------------------------------------------------

    @classmethod
    def detect_priority(cls, signal: TradingSignal) -> SignalPriority:
        """
        Detect signal priority based on strategy, reason, and confidence.

        Rules:
        - Stop-loss / circuit breaker → CRITICAL
        - Take-profit / breakout / confidence ≥ 0.8 → HIGH
        - Normal strategy signal → MEDIUM
        - Low-confidence / informational → LOW
        """
        reason_lower = (signal.reason or '').lower()
        strategy_lower = (signal.strategy or '').lower()

        text = f'{reason_lower} {strategy_lower}'

        # CRITICAL: stop-loss, circuit breaker
        for kw in cls._CRITICAL_KEYWORDS:
            if kw in text:
                return SignalPriority.CRITICAL

        # HIGH: take-profit, high confidence
        for kw in cls._HIGH_KEYWORDS:
            if kw in text:
                return SignalPriority.HIGH

        if signal.confidence is not None and signal.confidence >= 0.8:
            return SignalPriority.HIGH

        # LOW: very weak signal
        if signal.strength < 50:
            return SignalPriority.LOW

        # Default
        return SignalPriority.MEDIUM

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    def _dedup_key(self, signal: TradingSignal) -> str:
        return f"{signal.code}_{signal.signal_type}_{signal.strategy}"

    def _deduplicate(self, signals: List[TradingSignal]) -> List[TradingSignal]:
        """Remove duplicate signals within the dedup window."""
        now = time.time()
        unique = []

        # Clean expired entries
        expired = [k for k, t in self._recent_signals.items()
                   if now - t > self.dedup_window]
        for k in expired:
            del self._recent_signals[k]

        for sig in signals:
            key = self._dedup_key(sig)
            if key not in self._recent_signals:
                self._recent_signals[key] = now
                unique.append(sig)

        return unique

    def _group_by_stock(
        self, signals: List[TradingSignal]
    ) -> Dict[str, Tuple[List[TradingSignal], List[TradingSignal]]]:
        """
        Group signals by stock code into (buys, sells) tuples.
        BUY includes any BUY signal; SELL includes any SELL/WARNING signal.
        """
        groups: Dict[str, Tuple[List[TradingSignal], List[TradingSignal]]] = {}

        for sig in signals:
            if sig.code not in groups:
                groups[sig.code] = ([], [])

            buys, sells = groups[sig.code]
            if sig.signal_type == 'BUY':
                buys.append(sig)
            else:
                sells.append(sig)

        return groups

    def _aggregate_group(self, signals: List[TradingSignal]) -> AggregatedSignal:
        """
        Aggregate multiple signals for the same stock + same direction.

        Creates a merged signal with:
        - Average strength
        - Combined reason text
        - Group metadata (strategy_count, resonance_score)
        """
        if len(signals) == 1:
            return self._make_aggregated(signals[0])

        group = SignalGroup.from_signals(signals)

        # Use the highest-confidence signal as the representative
        best = max(signals, key=lambda s: (s.confidence or 0, s.strength))

        # Create aggregated signal
        aggregated = TradingSignal(
            code=best.code,
            name=best.name,
            signal_type=best.signal_type,
            price=best.price,
            strength=group.avg_strength,
            reason=f"[多策略共振] 共{group.strategy_count}个策略确认: {'; '.join(s.reason for s in signals[:3])}",
            strategy=f"Aggregated({group.strategy_count} strategies)",
            confidence=group.avg_confidence,
            target_price=best.target_price,
            stop_loss=best.stop_loss,
            position_size=best.position_size,
            risk_level=best.risk_level,
            timestamp=best.timestamp,
        )

        return AggregatedSignal(
            signal=aggregated,
            priority=self.detect_priority(aggregated),
            group=group,
        )

    def _resolve_conflict(
        self,
        buys: List[TradingSignal],
        sells: List[TradingSignal],
        code: str,
    ) -> Tuple[Dict, TradingSignal]:
        """
        Resolve conflicting BUY vs SELL for the same stock.

        Resolution rules:
        1. CRITICAL priority always wins (stop-loss > everything)
        2. Higher confidence wins (if same priority)
        3. Higher strength wins (as tiebreaker)
        """
        best_buy = max(buys, key=lambda s: (s.confidence or 0, s.strength))
        best_sell = max(sells, key=lambda s: (s.confidence or 0, s.strength))

        buy_priority = self.detect_priority(best_buy)
        sell_priority = self.detect_priority(best_sell)

        conflict_info = {
            'code': code,
            'buy_strength': best_buy.strength,
            'sell_strength': best_sell.strength,
            'buy_confidence': best_buy.confidence,
            'sell_confidence': best_sell.confidence,
            'buy_strategies': [s.strategy for s in buys],
            'sell_strategies': [s.strategy for s in sells],
            'buy_priority': buy_priority.name,
            'sell_priority': sell_priority.name,
        }

        # Resolution: priority first, then confidence, then strength
        if sell_priority < buy_priority:
            winner = best_sell
        elif buy_priority < sell_priority:
            winner = best_buy
        elif (best_sell.confidence or 0) > (best_buy.confidence or 0):
            winner = best_sell
        elif (best_buy.confidence or 0) > (best_sell.confidence or 0):
            winner = best_buy
        elif best_sell.strength >= best_buy.strength:
            winner = best_sell
        else:
            winner = best_buy

        conflict_info['winner'] = winner.signal_type
        conflict_info['resolved_by'] = (
            'priority' if sell_priority != buy_priority
            else 'confidence' if (best_sell.confidence or 0) != (best_buy.confidence or 0)
            else 'strength'
        )

        return conflict_info, winner

    def _make_aggregated(self, signal: TradingSignal) -> AggregatedSignal:
        """Wrap a single signal with priority detection."""
        return AggregatedSignal(
            signal=signal,
            priority=self.detect_priority(signal),
        )
