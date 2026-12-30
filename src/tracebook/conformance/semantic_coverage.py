"""Candidate-independent semantic coverage for generated campaigns."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple

from ..core.order import OrderSide
from ..events import MarketEvent
from .classification import is_partial_fill_priority_probe, is_queue_priority_probe
from .model import ConformanceConfig, Observation
from .reference import ReferenceEngineAdapter


@dataclass(frozen=True)
class SemanticCoverage:
    """Evidence that a campaign exercised a declared capability profile."""

    expected_capabilities: Tuple[str, ...]
    evidence: Mapping[str, int]
    operations: Mapping[str, int]
    order_types: Mapping[str, int]
    applied_order_types: Mapping[str, int]
    outcomes: Mapping[str, int]
    rejection_reasons: Mapping[str, int]
    symbols: Tuple[str, ...]
    compared_events: int
    trade_events: int
    trades: int
    partial_fill_events: int
    queue_priority_probes: int

    @property
    def covered_capabilities(self) -> Tuple[str, ...]:
        return tuple(name for name in self.expected_capabilities if self.evidence.get(name, 0) > 0)

    @property
    def uncovered_capabilities(self) -> Tuple[str, ...]:
        return tuple(name for name in self.expected_capabilities if self.evidence.get(name, 0) == 0)

    def to_dict(self) -> dict:
        expected_count = len(self.expected_capabilities)
        covered_count = len(self.covered_capabilities)
        return {
            "schema_version": 1,
            "basis": "reference observations for candidate-compared events",
            "expected_capabilities": list(self.expected_capabilities),
            "covered_capabilities": list(self.covered_capabilities),
            "uncovered_capabilities": list(self.uncovered_capabilities),
            "covered_count": covered_count,
            "expected_count": expected_count,
            "coverage_ratio": covered_count / expected_count if expected_count else 1.0,
            "evidence": dict(sorted(self.evidence.items())),
            "operations": dict(sorted(self.operations.items())),
            "order_types": dict(sorted(self.order_types.items())),
            "applied_order_types": dict(sorted(self.applied_order_types.items())),
            "outcomes": dict(sorted(self.outcomes.items())),
            "rejection_reasons": dict(sorted(self.rejection_reasons.items())),
            "symbols": list(self.symbols),
            "compared_events": self.compared_events,
            "trade_events": self.trade_events,
            "trades": self.trades,
            "partial_fill_events": self.partial_fill_events,
            "queue_priority_probes": self.queue_priority_probes,
        }


def _fills_maker(observation: Observation, order_id: int) -> bool:
    return any(
        order_id in (trade.buy_order_id, trade.sell_order_id) for trade in observation.trades
    )


def _priority_maker(
    reference: ReferenceEngineAdapter,
    events: Sequence[MarketEvent],
    index: int,
    last_rejection: int,
    previous: Observation | None,
) -> int | None:
    """Identify a live two-maker FIFO test just before its deciding taker."""
    if reference.config.matching_algorithm != "fifo":
        return None
    if index - last_rejection >= 5 and is_queue_priority_probe(events, index):
        first, second = events[index - 5 : index - 3]
        expected = second.order_id  # Replacement moves the first maker to the back.
    elif index - last_rejection >= 4 and is_partial_fill_priority_probe(events, index):
        first, second = events[index - 4 : index - 2]
        expected = first.order_id
        if previous is None or expected is None or not _fills_maker(previous, expected):
            return None
    else:
        return None

    # A syntactically matching sequence can include a non-resting IOC or
    # makers already consumed by liquidity preceding the probe.
    if first.order_id is None or second.order_id is None:
        return None
    for book in reference.snapshot().books:
        if book.symbol == first.symbol:
            queue = book.bids if first.side == OrderSide.BUY else book.asks
            prices = {order.order_id: order.price for order in queue}
            if first.order_id in prices and prices[first.order_id] == prices.get(second.order_id):
                return expected
    return None


def measure_semantic_coverage(
    traces: Sequence[Sequence[MarketEvent]],
    config: ConformanceConfig,
    expected_capabilities: Sequence[str],
) -> SemanticCoverage:
    """Measure semantic evidence without consulting candidate behavior."""
    operations: Counter[str] = Counter()
    applied_operations: Counter[str] = Counter()
    order_types: Counter[str] = Counter()
    applied_order_types: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()
    applied_symbols: set[str] = set()
    paired_symbols: set[str] = set()
    trade_events = 0
    trade_count = 0
    partial_fill_events = 0
    queue_priority_probes = 0

    for events in traces:
        trace_symbols: set[str] = set()
        reference = ReferenceEngineAdapter(config)
        last_rejection = 0
        previous: Observation | None = None
        try:
            for index, event in enumerate(events, 1):
                operations[event.op] += 1
                if event.op == "new":
                    order_types[event.order_type.name] += 1
                maker = _priority_maker(reference, events, index, last_rejection, previous)
                observation = reference.apply(event, index)
                previous = observation
                outcomes[observation.outcome.status] += 1
                if observation.outcome.status == "applied":
                    if maker is not None and _fills_maker(observation, maker):
                        queue_priority_probes += 1
                    applied_operations[event.op] += 1
                    trace_symbols.add(event.symbol)
                    if event.op == "new":
                        applied_order_types[event.order_type.name] += 1
                else:
                    last_rejection = index
                    if observation.outcome.reason is not None:
                        rejection_reasons[observation.outcome.reason] += 1
                if observation.trades:
                    trade_events += 1
                    trade_count += len(observation.trades)
                    state = reference.snapshot()
                    active_ids = {
                        (book.symbol, order.order_id)
                        for book in state.books
                        for order in book.bids + book.asks
                    }
                    traded_ids = {
                        (trade.symbol, order_id)
                        for trade in observation.trades
                        for order_id in (trade.buy_order_id, trade.sell_order_id)
                    }
                    if active_ids & traded_ids:
                        partial_fill_events += 1
            # A fresh candidate handles each trace. Two single-symbol runs
            # cannot demonstrate that one instance handled both books.
            applied_symbols.update(trace_symbols)
            if len(trace_symbols) >= 2:
                paired_symbols.update(trace_symbols)
        finally:
            reference.close()

    evidence = {
        "limit-orders": applied_order_types["LIMIT"],
        "fifo-price-time-priority": queue_priority_probes,
        "partial-fills": partial_fill_events,
        "cancellation": applied_operations["cancel"],
        "reduction": applied_operations["reduce"],
        "replacement": applied_operations["replace"],
        "book-clear": applied_operations["clear"],
        "duplicate-active-order-id": rejection_reasons["DUPLICATE_ORDER_ID"],
        "inactive-lifecycle-request": rejection_reasons["ORDER_NOT_ACTIVE"],
        "multiple-symbols": len(paired_symbols),
        "market-orders": applied_order_types["MARKET"],
        "immediate-or-cancel": applied_order_types["IOC"],
        "fill-or-kill": applied_order_types["FOK"],
    }
    return SemanticCoverage(
        expected_capabilities=tuple(expected_capabilities),
        evidence=evidence,
        operations=operations,
        order_types=order_types,
        applied_order_types=applied_order_types,
        outcomes=outcomes,
        rejection_reasons=rejection_reasons,
        symbols=tuple(sorted(applied_symbols)),
        compared_events=sum(len(events) for events in traces),
        trade_events=trade_events,
        trades=trade_count,
        partial_fill_events=partial_fill_events,
        queue_priority_probes=queue_priority_probes,
    )
