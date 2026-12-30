"""FastAPI app: cost-aware customer support chatbot."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from .config import Settings
from .costs import summarize
from .embeddings import Embedder, build_embedder
from .kb import KnowledgeBase
from .llm import LlmClient, build_tier_client
from .schemas import ChatRequest, ChatResponse, ResolveRequest
from .service import LlmNotConfigured, SupportService
from .store import Store


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    small_llm: LlmClient | None = None,
    large_llm: LlmClient | None = None,
    load_kb: bool = True,
) -> FastAPI:
    settings = settings or Settings()
    embedder = embedder or build_embedder(
        settings.embedding_backend, settings.embedding_model
    )
    kb = KnowledgeBase(embedder, settings.chunk_size, settings.chunk_overlap)
    if load_kb and embedder.__class__.__name__ == "HashingEmbedder":
        # Cheap embedder: index now. Heavy models load lazily on first use
        # so importing/starting the app never blocks on a model download.
        kb.load_dir(settings.kb_dir)
    store = Store()
    if small_llm is None:
        small_llm = build_tier_client(
            settings.small, settings.temperature, settings.ollama_base_url
        )
    if large_llm is None:
        large_llm = build_tier_client(
            settings.large, settings.temperature, settings.ollama_base_url
        )
    service = SupportService(settings, kb, store, small_llm, large_llm)

    app = FastAPI(
        title="Cost-Aware Support Bot",
        description=(
            "Customer support chatbot that routes simple questions to a "
            "small model (or FAQ cache), complex ones to a large LLM, and "
            "sensitive/uncovered cases to a human — with per-message cost tracking."
        ),
        version="0.1.0",
    )
    app.state.settings = settings
    app.state.kb = kb
    app.state.store = store
    app.state.service = service

    @app.get("/health")
    def health() -> dict:
        kb.ensure_loaded(settings.kb_dir)
        return {
            "status": "ok",
            "kb_documents": kb.documents,
            "kb_chunks": len(kb.chunks),
            "kb_faqs": len(kb.faqs),
            "small_llm_configured": small_llm is not None,
            "small_llm_model": settings.small.model or None,
            "large_llm_configured": large_llm is not None,
            "large_llm_model": settings.large.model or None,
            "embedding_backend": settings.embedding_backend,
        }

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest):
        try:
            return service.chat(request.message, request.session_id)
        except LlmNotConfigured as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "detail": (
                        f"This question routed to the {exc.tier} model tier, "
                        "which is not configured. Set "
                        f"{exc.tier.upper()}_LLM_PROVIDER and "
                        f"{exc.tier.upper()}_LLM_MODEL in .env. "
                        "FAQ-cache and human-handoff routes work without a model."
                    ),
                    "route": exc.tier,
                    "route_reason": exc.route_reason,
                    "sources": [s.model_dump() for s in exc.sources],
                },
            )

    @app.get("/sessions/{session_id}/history")
    def history(session_id: str) -> dict:
        messages = store.history(session_id)
        if not messages:
            raise HTTPException(status_code=404, detail="Session not found")
        return {
            "session_id": session_id,
            "messages": [asdict(m) for m in messages],
        }

    @app.get("/sessions/{session_id}/cost")
    def session_cost(session_id: str) -> dict:
        entries = store.costs(session_id)
        return {
            "session_id": session_id,
            **summarize(
                entries,
                settings.large.input_price_per_1k,
                settings.large.output_price_per_1k,
            ),
        }

    @app.get("/cost/summary")
    def cost_summary() -> dict:
        return summarize(
            store.costs(),
            settings.large.input_price_per_1k,
            settings.large.output_price_per_1k,
        )

    @app.get("/handoffs")
    def handoffs(status: str | None = Query(default=None)) -> dict:
        return {"handoffs": [asdict(h) for h in store.list_handoffs(status)]}

    @app.get("/handoffs/{handoff_id}")
    def handoff(handoff_id: str) -> dict:
        item = store.handoffs.get(handoff_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Handoff not found")
        return asdict(item)

    @app.post("/handoffs/{handoff_id}/resolve")
    def resolve(handoff_id: str, request: ResolveRequest) -> dict:
        item = store.resolve_handoff(handoff_id, request.resolution_note)
        if item is None:
            raise HTTPException(status_code=404, detail="Handoff not found")
        return asdict(item)

    @app.get("/kb/documents")
    def kb_documents() -> dict:
        kb.ensure_loaded(settings.kb_dir)
        return {
            "documents": kb.documents,
            "chunks": len(kb.chunks),
            "faqs": [f.question for f in kb.faqs],
        }

    @app.post("/kb/reindex")
    def kb_reindex() -> dict:
        kb.load_dir(settings.kb_dir)
        return {"documents": kb.documents, "chunks": len(kb.chunks), "faqs": len(kb.faqs)}

    return app


app = create_app()
