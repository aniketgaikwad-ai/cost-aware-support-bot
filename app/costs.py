"""Token estimation and per-message cost accounting."""

from __future__ import annotations

import math
from dataclasses import dataclass


def estimate_tokens(text: str) -> int:
    """Rough GPT-style estimate (~4 chars/token). Used only when the
    provider does not return real usage; entries record which was used."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


@dataclass
class CostEntry:
    route: str  # cache | small | large | handoff
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    usage_source: str  # provider | estimated | none

    @classmethod
    def compute(
        cls,
        *,
        route: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        input_price_per_1k: float,
        output_price_per_1k: float,
        usage_source: str,
    ) -> "CostEntry":
        cost = (input_tokens / 1000.0) * input_price_per_1k + (
            output_tokens / 1000.0
        ) * output_price_per_1k
        return cls(
            route=route,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=round(cost, 8),
            usage_source=usage_source,
        )

    def hypothetical_cost(self, input_price_per_1k: float, output_price_per_1k: float) -> float:
        """What this message would have cost on the large tier."""
        return round(
            (self.input_tokens / 1000.0) * input_price_per_1k
            + (self.output_tokens / 1000.0) * output_price_per_1k,
            8,
        )


def summarize(entries: list[CostEntry], large_in: float, large_out: float) -> dict:
    """Aggregate logged entries, including routing-vs-always-large comparison
    computed from the same logged token counts (not invented numbers)."""
    total = round(sum(e.cost_usd for e in entries), 8)
    hypothetical = round(
        sum(e.hypothetical_cost(large_in, large_out) for e in entries), 8
    )
    by_route: dict[str, dict] = {}
    for e in entries:
        bucket = by_route.setdefault(
            e.route, {"messages": 0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
        )
        bucket["messages"] += 1
        bucket["cost_usd"] = round(bucket["cost_usd"] + e.cost_usd, 8)
        bucket["input_tokens"] += e.input_tokens
        bucket["output_tokens"] += e.output_tokens
    savings = round(hypothetical - total, 8)
    return {
        "messages": len(entries),
        "total_cost_usd": total,
        "avg_cost_per_message_usd": round(total / len(entries), 8) if entries else 0.0,
        "by_route": by_route,
        "comparison": {
            "always_large_model_cost_usd": hypothetical,
            "with_routing_cost_usd": total,
            "estimated_savings_usd": savings,
            "estimated_savings_pct": round(100 * savings / hypothetical, 2)
            if hypothetical > 0
            else 0.0,
            "note": "Computed from logged token counts and configured prices; "
            "token counts are provider-reported where available, otherwise estimated.",
        },
    }
