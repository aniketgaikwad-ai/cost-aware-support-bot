"""Chat orchestration: retrieve -> route -> answer/escalate -> log cost."""

from __future__ import annotations

from .config import Settings
from .costs import CostEntry, estimate_tokens
from .kb import KnowledgeBase
from .llm import LlmClient
from .router import decide
from .schemas import ChatResponse, CostInfo, Source
from .store import Message, Store

HANDOFF_ANSWER = (
    "I'm connecting you with a human support agent who can help with this. "
    "Your conversation history has been shared with them, so you won't need "
    "to repeat yourself."
)


class LlmNotConfigured(Exception):
    def __init__(self, tier: str, route_reason: str, sources: list[Source]):
        super().__init__(f"The {tier} LLM tier is not configured")
        self.tier = tier
        self.route_reason = route_reason
        self.sources = sources


class SupportService:
    def __init__(
        self,
        settings: Settings,
        kb: KnowledgeBase,
        store: Store,
        small_llm: LlmClient | None,
        large_llm: LlmClient | None,
    ) -> None:
        self.settings = settings
        self.kb = kb
        self.store = store
        self.clients = {"small": small_llm, "large": large_llm}
        self.tiers = {"small": settings.small, "large": settings.large}

    def chat(self, message: str, session_id: str | None = None) -> ChatResponse:
        self.kb.ensure_loaded(self.settings.kb_dir)
        session_id = self.store.ensure_session(session_id)
        history = [
            {"role": m.role, "content": m.content}
            for m in self.store.history(session_id)
        ]
        self.store.add_message(session_id, Message(role="user", content=message))

        hits = self.kb.search(message, top_k=self.settings.retrieval_top_k)
        top_similarity = hits[0].score if hits else 0.0
        faq, faq_similarity = self.kb.best_faq(message)
        decision = decide(
            message,
            top_similarity=top_similarity,
            faq_similarity=faq_similarity,
            min_similarity=self.settings.min_similarity,
            faq_cache_similarity=self.settings.faq_cache_similarity,
            complexity_threshold=self.settings.complexity_threshold,
            low_confidence=self.settings.low_confidence,
        )
        sources = [
            Source(
                source=h.chunk.source,
                heading=h.chunk.heading,
                snippet=h.chunk.text[:300],
                score=round(h.score, 3),
            )
            for h in hits
            if h.score >= self.settings.min_similarity
        ]

        if decision.route == "cache" and faq is not None:
            answer = faq.answer
            entry = CostEntry.compute(
                route="cache",
                model="faq-cache",
                # Record token estimates so the always-large comparison
                # can price what this message would have cost.
                input_tokens=estimate_tokens(message),
                output_tokens=estimate_tokens(answer),
                input_price_per_1k=0.0,
                output_price_per_1k=0.0,
                usage_source="estimated",
            )
            return self._finish(
                session_id, answer, decision, "faq-cache", sources, entry
            )

        if decision.route == "handoff":
            self.store.add_message(
                session_id,
                Message(role="assistant", content=HANDOFF_ANSWER, route="handoff"),
            )
            handoff = self.store.create_handoff(session_id, decision.reason)
            entry = CostEntry.compute(
                route="handoff",
                model="none",
                input_tokens=estimate_tokens(message),
                output_tokens=estimate_tokens(HANDOFF_ANSWER),
                input_price_per_1k=0.0,
                output_price_per_1k=0.0,
                usage_source="estimated",
            )
            self.store.add_cost(session_id, entry)
            return ChatResponse(
                session_id=session_id,
                answer=HANDOFF_ANSWER,
                route="handoff",
                model="none",
                route_reason=decision.reason,
                complexity=decision.complexity,
                confidence=decision.confidence,
                sources=sources,
                cost=CostInfo(**entry.__dict__),
                handoff_id=handoff.id,
            )

        tier = self.tiers[decision.route]
        client = self.clients[decision.route]
        if client is None:
            # Honest failure: no fake answer when the routed tier has no model.
            raise LlmNotConfigured(decision.route, decision.reason, sources)

        context = "\n\n".join(
            f"[{h.chunk.source}] {h.chunk.text}"
            for h in hits
            if h.score >= self.settings.min_similarity
        )
        result = client.answer(message, context, history)
        entry = CostEntry.compute(
            route=decision.route,
            model=client.model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            input_price_per_1k=tier.input_price_per_1k,
            output_price_per_1k=tier.output_price_per_1k,
            usage_source=result.usage_source,
        )
        return self._finish(
            session_id, result.text, decision, client.model, sources, entry
        )

    def _finish(self, session_id, answer, decision, model, sources, entry) -> ChatResponse:
        self.store.add_message(
            session_id,
            Message(role="assistant", content=answer, route=decision.route, model=model),
        )
        self.store.add_cost(session_id, entry)
        return ChatResponse(
            session_id=session_id,
            answer=answer,
            route=decision.route,
            model=model,
            route_reason=decision.reason,
            complexity=decision.complexity,
            confidence=decision.confidence,
            sources=sources,
            cost=CostInfo(**entry.__dict__),
        )
