# Cost-Aware Support Bot

A customer support chatbot that **routes every question to the cheapest
option that can answer it well** — FAQ cache for known questions, a small
model for simple ones, a large LLM for complex ones, and a human agent for
sensitive or uncovered cases — with **per-message cost tracking** so you can
see exactly what routing saves.

Built with **FastAPI, LangChain, RAG over a help-center knowledge base, and
Hugging Face embeddings**. The included help center is sample data for
*NovaDesk*, a fictional product invented for this demo.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat&logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Why cost-aware routing?

Most support questions are simple and repetitive, but sending every one of
them to a large LLM pays large-model prices for small-model work. This bot
classifies each question first and only spends where it matters:

| Route | When | Cost |
|---|---|---|
| 🟢 **FAQ cache** | Question matches a known FAQ (high similarity) | $0 — no model call |
| 🔵 **Small model** | Simple question, confident retrieval | Small-tier price |
| 🟣 **Large model** | Complex question, or low retrieval confidence | Large-tier price |
| 🟠 **Human handoff** | Sensitive case (chargeback, hacked account, legal…) or the knowledge base doesn't cover it | No model call; agent gets full history |

Every answer includes the route taken and *why*, so routing decisions are
auditable instead of a black box.

## Features

- **Transparent router** — complexity heuristics (length, multi-part
  questions, troubleshooting/API signals, error codes) plus retrieval
  confidence; no extra model call just to decide routing.
- **Grounded RAG answers** — responses are generated only from help-center
  excerpts, returned with cited sources and similarity scores.
- **Honest escalation** — uncovered or sensitive questions create a handoff
  record with the full conversation history instead of a guessed answer.
- **Per-message cost accounting** — model, input/output tokens
  (provider-reported where available, estimated otherwise and labeled as
  such), and USD cost at configurable per-1k-token prices.
- **Routing vs always-large comparison** — computed from the same logged
  token counts, so the savings estimate is traceable, not invented.
- **Bring your own models** — each tier independently supports any
  OpenAI-compatible endpoint or a local Ollama model via LangChain. With no
  model configured, FAQ-cache and handoff routes still work, and model
  routes return a clear `503` instead of a fake answer.
- **Streamlit demo UI** — chat with route/model/cost badges and sources, a
  handoff queue you can resolve, and a cost dashboard.
- **Tested offline** — 20 tests cover routing, cost math, handoff creation,
  grounding/escalation, and the no-LLM path, using fake LLMs and a
  dependency-free hashing embedder.

## Architecture

```mermaid
flowchart LR
    subgraph Client
        UI[Streamlit UI]
        API_CLIENT[API client / curl]
    end

    subgraph Backend["FastAPI backend (app/)"]
        CHAT["POST /chat"]
        RETRIEVE[Retrieve help-center<br/>chunks + FAQ match]
        ROUTER{Router<br/>complexity + confidence}
        CACHE[FAQ cache answer]
        SMALL[Small LLM tier]
        LARGE[Large LLM tier]
        HANDOFF[Human handoff<br/>+ full history]
        COST[Cost log<br/>tokens · model · USD]
    end

    KB[(Help-center KB<br/>sample_data/)]
    EMBED[Embeddings<br/>sentence-transformers]

    UI --> CHAT
    API_CLIENT --> CHAT
    CHAT --> RETRIEVE
    KB --> RETRIEVE
    EMBED --> RETRIEVE
    RETRIEVE --> ROUTER
    ROUTER -->|known FAQ| CACHE
    ROUTER -->|simple + confident| SMALL
    ROUTER -->|complex / low confidence| LARGE
    ROUTER -->|sensitive / uncovered| HANDOFF
    CACHE --> COST
    SMALL --> COST
    LARGE --> COST
    HANDOFF --> COST
```

## Routing design

1. **Sensitive first.** Patterns for chargebacks, fraud, legal threats,
   hacked accounts, data breaches, or an explicit request for a human go
   straight to handoff — even if the knowledge base has a matching article.
2. **FAQ cache.** If the question is very similar to a known FAQ
   (`FAQ_CACHE_SIMILARITY`, default 0.82), the stored answer is returned
   with no model call.
3. **Coverage check.** If the best knowledge-base match is below
   `MIN_SIMILARITY` (default 0.25), the bot escalates rather than guessing.
4. **Complexity + confidence.** A transparent complexity score (question
   length, multi-part phrasing, signals like *troubleshoot*, *webhook*,
   *error*, numeric codes) and the retrieval confidence decide between the
   small and large tiers.

All thresholds are environment variables, so routing can be tuned per
deployment without code changes.

## Cost tracking

Each assistant message logs route, model, input/output tokens, and cost at
the tier's configured prices (`*_INPUT_PRICE_PER_1K` /
`*_OUTPUT_PRICE_PER_1K`). `GET /cost/summary` aggregates the log and
re-prices the *same logged tokens* at large-tier prices to estimate what
always using the large model would have cost:

```json
{
  "messages": 3,
  "total_cost_usd": 0.0012,
  "by_route": { "cache": {"messages": 1, "cost_usd": 0.0}, "small": {"messages": 1}, "large": {"messages": 1} },
  "comparison": {
    "always_large_model_cost_usd": 0.0041,
    "with_routing_cost_usd": 0.0012,
    "estimated_savings_pct": 70.7
  }
}
```

*(Illustrative shape only — actual numbers come from your logged traffic and
configured prices. Token counts are provider-reported when the provider
returns usage, otherwise estimated at ~4 chars/token and labeled
`usage_source: "estimated"`.)*

## Quick start

### Docker

```bash
cp .env.example .env   # configure model tiers if you have them
docker compose up --build
# API: http://localhost:8000/docs   UI: http://localhost:8501
```

### Local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000
streamlit run ui/app.py   # in a second terminal
```

With no models configured you can still try the FAQ-cache and handoff
routes. To enable model answers, set a tier in `.env`, for example
OpenAI-compatible (`SMALL_LLM_PROVIDER=openai`, `SMALL_LLM_MODEL=gpt-4o-mini`,
`SMALL_LLM_API_KEY=...`) or local Ollama (`SMALL_LLM_PROVIDER=ollama`,
`SMALL_LLM_MODEL=llama3.2:3b`). First run with the default embedder
downloads the ~90 MB `all-MiniLM-L6-v2` model; set
`EMBEDDING_BACKEND=hashing` for a dependency-free offline demo with weaker
retrieval.

## API examples

```bash
# FAQ-cache route (free, works with no model configured)
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message": "How do I reset my password?"}'

# Sensitive case -> human handoff with full history
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message": "I need to talk to a human agent about a chargeback"}'

curl localhost:8000/handoffs?status=open
curl -X POST localhost:8000/handoffs/<id>/resolve \
  -H 'Content-Type: application/json' -d '{"resolution_note": "Handled"}'

curl localhost:8000/cost/summary
curl localhost:8000/sessions/<session_id>/history
curl localhost:8000/health
```

Example response (abridged):

```json
{
  "session_id": "9ca0c130bc5d",
  "answer": "Go to the sign-in page and choose \"Forgot password\"… [getting-started.md]",
  "route": "cache",
  "model": "faq-cache",
  "route_reason": "Matched a known FAQ (similarity 1.00); answered from the knowledge base with no model call.",
  "complexity": 0.1,
  "confidence": 0.39,
  "sources": [{"source": "faqs.json", "score": 0.39, "snippet": "Q: How do I reset my password?…"}],
  "cost": {"route": "cache", "model": "faq-cache", "input_tokens": 7, "output_tokens": 55, "cost_usd": 0.0, "usage_source": "estimated"},
  "handoff_id": null
}
```

## Example conversations

- **"How do I reset my password?"** → 🟢 FAQ cache, $0.
- **"How long does the free trial last?"** → 🔵 small model, grounded in
  `getting-started.md`, with sources.
- **"Why do my webhook deliveries fail with a signature error after rotating
  the secret, and how do I troubleshoot step by step?"** → 🟣 large model.
- **"I need to talk to a human agent about a chargeback"** → 🟠 handoff
  created; visible in the UI's Handoff queue with full history.
- **"What is the weather on Mars?"** → 🟠 escalated — not covered by the
  knowledge base, so the bot doesn't guess.

## Project structure

```
app/
  main.py       FastAPI routes (chat, handoffs, costs, KB, health)
  service.py    Chat orchestration: retrieve -> route -> answer -> log cost
  router.py     Transparent complexity/confidence routing + sensitive cases
  kb.py         Help-center loading, chunking, retrieval, FAQ matching
  embeddings.py sentence-transformers embedder + hashing fallback
  llm.py        Small/large LLM tiers via LangChain (OpenAI-compatible/Ollama)
  costs.py      Token estimation, per-message cost, savings comparison
  store.py      Sessions, history, handoffs, cost entries (in-memory)
  config.py     Environment-driven settings and tier prices
  schemas.py    API request/response models
ui/app.py       Streamlit demo (chat, handoff queue, cost dashboard)
sample_data/    Fictional NovaDesk help center + FAQs (sample data)
tests/          Router, cost, and API tests with fake LLMs
```

## Design decisions

- **Heuristic router, not an LLM router** — routing with a model call would
  add cost and latency to every message and make decisions harder to audit.
- **Escalate over guessing** — low retrieval coverage and sensitive topics
  go to a human with full context; a wrong confident answer is worse than
  a handoff.
- **Honest no-model behavior** — unconfigured tiers return `503` with the
  route reason and retrieved sources, never a fabricated answer.
- **In-memory store** — keeps the demo dependency-free; the `Store`
  interface is small enough to back with SQLite/Postgres later.

## Roadmap

- Persistent storage (SQLite/Postgres) for sessions, handoffs, and costs
- Admin UI to edit FAQs and watch cache hit rate
- Per-route quality feedback (thumbs up/down) to tune thresholds
- Streaming responses and multi-language support
- ChromaDB-backed KB for larger help centers

## Author

**Aniket Gaikwad** — Generative AI Developer (Python, LangChain, RAG, LLMs, FastAPI)

- GitHub: [github.com/aniket6001](https://github.com/aniket6001)
- LinkedIn: [linkedin.com/in/aniket-web](https://www.linkedin.com/in/aniket-web/)

## License

MIT — see [LICENSE](LICENSE).
