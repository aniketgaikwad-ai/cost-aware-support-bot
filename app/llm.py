"""LLM tiers via LangChain: any OpenAI-compatible endpoint, or Ollama."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .config import TierConfig
from .costs import estimate_tokens

SYSTEM_PROMPT = """You are a customer support assistant. Answer ONLY using the \
help-center excerpts provided. If the excerpts do not contain the answer, say \
you don't know and suggest contacting a human agent. Never invent prices, \
policies, or steps. Cite sources like [source-name]. Keep answers concise \
and friendly."""


@dataclass
class LlmResult:
    text: str
    input_tokens: int
    output_tokens: int
    usage_source: str  # provider | estimated


class LlmClient(Protocol):
    model: str

    def answer(self, question: str, context: str, history: list[dict]) -> LlmResult: ...


class LangChainLlm:
    def __init__(self, tier: TierConfig, temperature: float, ollama_base_url: str):
        self.tier = tier
        self.model = tier.model
        self.temperature = temperature
        self.ollama_base_url = ollama_base_url
        self._chat = None

    def _load(self):
        if self._chat is None:
            if self.tier.provider == "openai":
                from langchain_openai import ChatOpenAI

                kwargs = {
                    "model": self.tier.model,
                    "temperature": self.temperature,
                    "api_key": self.tier.api_key or "not-needed",
                }
                if self.tier.base_url:
                    kwargs["base_url"] = self.tier.base_url
                self._chat = ChatOpenAI(**kwargs)
            elif self.tier.provider == "ollama":
                from langchain_ollama import ChatOllama

                self._chat = ChatOllama(
                    model=self.tier.model,
                    temperature=self.temperature,
                    base_url=self.tier.base_url or self.ollama_base_url,
                )
            else:  # pragma: no cover - guarded by TierConfig.configured
                raise RuntimeError(f"LLM tier '{self.tier.name}' is not configured")
        return self._chat

    def answer(self, question: str, context: str, history: list[dict]) -> LlmResult:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for turn in history[-6:]:
            if turn["role"] == "user":
                messages.append(HumanMessage(content=turn["content"]))
            elif turn["role"] == "assistant":
                messages.append(AIMessage(content=turn["content"]))
        prompt = f"Help-center excerpts:\n{context}\n\nCustomer question: {question}"
        messages.append(HumanMessage(content=prompt))

        response = self._load().invoke(messages)
        text = response.content if isinstance(response.content, str) else str(response.content)
        usage = getattr(response, "usage_metadata", None) or {}
        if usage.get("input_tokens") or usage.get("output_tokens"):
            return LlmResult(
                text=text,
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
                usage_source="provider",
            )
        return LlmResult(
            text=text,
            input_tokens=estimate_tokens(SYSTEM_PROMPT + prompt),
            output_tokens=estimate_tokens(text),
            usage_source="estimated",
        )


def build_tier_client(
    tier: TierConfig, temperature: float, ollama_base_url: str
) -> LangChainLlm | None:
    if not tier.configured:
        return None
    return LangChainLlm(tier, temperature, ollama_base_url)
