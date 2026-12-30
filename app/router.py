"""Cost-aware routing: cache -> small model -> large model -> human.

The router is deliberately transparent (heuristics + retrieval confidence)
so every decision can be explained and logged, instead of hiding routing
inside another opaque model call that would itself cost money.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Cases a bot should not try to resolve alone.
SENSITIVE_PATTERNS = [
    r"\bchargeback\b",
    r"\bfraud\b",
    r"\blegal\b|\blawyer\b|\bsue\b",
    r"\brefund\b.*\b(denied|refused|twice|again)\b",
    r"\b(talk|speak|connect).{0,20}\b(human|agent|person|someone real)\b",
    r"\bhuman agent\b",
    r"\bdata (breach|leak)\b",
    r"\baccount\b.{0,15}\b(hacked|compromised|stolen)\b",
]

# Words that usually mean the question needs reasoning, not a lookup.
COMPLEXITY_SIGNALS = {
    "why": 0.12,
    "compare": 0.15,
    "difference": 0.12,
    "troubleshoot": 0.18,
    "error": 0.12,
    "integrate": 0.15,
    "integration": 0.15,
    "api": 0.10,
    "webhook": 0.15,
    "migrate": 0.15,
    "migration": 0.15,
    "step by step": 0.15,
    "not working": 0.15,
    "fails": 0.12,
    "failed": 0.12,
    "permission": 0.10,
    "sso": 0.15,
    "saml": 0.15,
}


@dataclass
class RouteDecision:
    route: str  # cache | small | large | handoff
    reason: str
    complexity: float
    confidence: float  # retrieval confidence (top similarity), 0..1


def complexity_score(message: str) -> float:
    text = message.lower()
    words = text.split()
    score = 0.0
    score += min(len(words) / 60.0, 0.35)  # longer questions trend complex
    score += min(text.count("?") - 1, 2) * 0.10 if "?" in text else 0.0
    if re.search(r"\band\b.{0,40}\b(also|then|after)\b", text):
        score += 0.10  # multi-part request
    for signal, weight in COMPLEXITY_SIGNALS.items():
        if signal in text:
            score += weight
    if re.search(r"\b\d{3,}\b", text):  # error codes, ids, amounts
        score += 0.08
    return round(min(score, 1.0), 3)


def is_sensitive(message: str) -> bool:
    text = message.lower()
    return any(re.search(p, text) for p in SENSITIVE_PATTERNS)


def decide(
    message: str,
    *,
    top_similarity: float,
    faq_similarity: float,
    min_similarity: float,
    faq_cache_similarity: float,
    complexity_threshold: float,
    low_confidence: float,
) -> RouteDecision:
    complexity = complexity_score(message)
    confidence = round(max(0.0, min(1.0, top_similarity)), 3)

    if is_sensitive(message):
        return RouteDecision(
            "handoff", "Sensitive case detected; a human should handle this.",
            complexity, confidence,
        )
    if faq_similarity >= faq_cache_similarity:
        return RouteDecision(
            "cache",
            f"Matched a known FAQ (similarity {faq_similarity:.2f}); "
            "answered from the knowledge base with no model call.",
            complexity, confidence,
        )
    if top_similarity < min_similarity:
        return RouteDecision(
            "handoff",
            "Knowledge base does not cover this question "
            f"(best match {top_similarity:.2f}); escalating instead of guessing.",
            complexity, confidence,
        )
    if complexity >= complexity_threshold:
        return RouteDecision(
            "large",
            f"Complex question (complexity {complexity:.2f}); routed to the large model.",
            complexity, confidence,
        )
    if top_similarity < low_confidence:
        return RouteDecision(
            "large",
            f"Retrieval confidence is low ({top_similarity:.2f}); "
            "using the large model for a safer grounded answer.",
            complexity, confidence,
        )
    return RouteDecision(
        "small",
        f"Simple question (complexity {complexity:.2f}) with confident retrieval "
        f"({top_similarity:.2f}); routed to the small model.",
        complexity, confidence,
    )
