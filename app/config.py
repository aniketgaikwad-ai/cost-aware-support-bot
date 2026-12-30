"""Environment-driven settings. No secrets live in code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional at runtime; tests set env vars directly
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


def _i(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


@dataclass
class TierConfig:
    """One LLM tier (small or large)."""

    name: str  # "small" | "large"
    provider: str = "none"  # none | openai | ollama
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    # USD per 1,000 tokens. Defaults are placeholders for local/demo use;
    # set real provider prices in .env for meaningful cost reports.
    input_price_per_1k: float = 0.0
    output_price_per_1k: float = 0.0

    @property
    def configured(self) -> bool:
        return self.provider in {"openai", "ollama"} and bool(self.model)

    @classmethod
    def from_env(cls, prefix: str, name: str, in_price: float, out_price: float) -> "TierConfig":
        return cls(
            name=name,
            provider=(os.getenv(f"{prefix}_PROVIDER", "none") or "none").lower(),
            model=os.getenv(f"{prefix}_MODEL", ""),
            api_key=os.getenv(f"{prefix}_API_KEY", ""),
            base_url=os.getenv(f"{prefix}_BASE_URL", ""),
            input_price_per_1k=_f(f"{prefix}_INPUT_PRICE_PER_1K", in_price),
            output_price_per_1k=_f(f"{prefix}_OUTPUT_PRICE_PER_1K", out_price),
        )


@dataclass
class Settings:
    # Embeddings: sentence-transformers (local HF model) or hashing
    # (deterministic, dependency-free; useful for tests/offline demos,
    # noticeably weaker retrieval).
    embedding_backend: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_BACKEND", "sentence-transformers")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    kb_dir: Path = field(
        default_factory=lambda: Path(os.getenv("KB_DIR", str(ROOT / "sample_data")))
    )
    chunk_size: int = field(default_factory=lambda: _i("CHUNK_SIZE", 700))
    chunk_overlap: int = field(default_factory=lambda: _i("CHUNK_OVERLAP", 100))
    retrieval_top_k: int = field(default_factory=lambda: _i("RETRIEVAL_TOP_K", 4))
    # Below this top similarity, the bot escalates instead of guessing.
    min_similarity: float = field(default_factory=lambda: _f("MIN_SIMILARITY", 0.25))
    # At/above this FAQ-question similarity, answer from the FAQ cache (free).
    faq_cache_similarity: float = field(
        default_factory=lambda: _f("FAQ_CACHE_SIMILARITY", 0.82)
    )
    # Router: complexity score at/above this goes to the large tier.
    complexity_threshold: float = field(
        default_factory=lambda: _f("COMPLEXITY_THRESHOLD", 0.45)
    )
    # Retrieval confidence below this (but above min) also goes large.
    low_confidence: float = field(default_factory=lambda: _f("LOW_CONFIDENCE", 0.45))
    temperature: float = field(default_factory=lambda: _f("LLM_TEMPERATURE", 0.0))
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    small: TierConfig = field(
        default_factory=lambda: TierConfig.from_env("SMALL_LLM", "small", 0.00015, 0.0006)
    )
    large: TierConfig = field(
        default_factory=lambda: TierConfig.from_env("LARGE_LLM", "large", 0.0025, 0.01)
    )
