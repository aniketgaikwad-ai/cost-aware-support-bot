import pytest
from fastapi.testclient import TestClient

from app.config import Settings, TierConfig
from app.embeddings import HashingEmbedder
from app.llm import LlmResult
from app.main import create_app


class FakeLlm:
    """Deterministic stand-in: echoes that it used the context, fixed usage."""

    def __init__(self, model: str):
        self.model = model
        self.calls = 0

    def answer(self, question, context, history):
        self.calls += 1
        return LlmResult(
            text=f"[{self.model}] Based on the help center: {context[:80]}...",
            input_tokens=100,
            output_tokens=50,
            usage_source="provider",
        )


def make_settings(**overrides) -> Settings:
    settings = Settings(
        embedding_backend="hashing",
        min_similarity=0.10,
        low_confidence=0.20,
        faq_cache_similarity=0.80,
        small=TierConfig(
            name="small", provider="openai", model="fake-small",
            input_price_per_1k=0.001, output_price_per_1k=0.002,
        ),
        large=TierConfig(
            name="large", provider="openai", model="fake-large",
            input_price_per_1k=0.01, output_price_per_1k=0.02,
        ),
    )
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings


@pytest.fixture
def small_llm():
    return FakeLlm("fake-small")


@pytest.fixture
def large_llm():
    return FakeLlm("fake-large")


@pytest.fixture
def client(small_llm, large_llm):
    app = create_app(
        settings=make_settings(),
        embedder=HashingEmbedder(),
        small_llm=small_llm,
        large_llm=large_llm,
    )
    return TestClient(app)
