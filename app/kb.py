"""Help-center knowledge base: load, chunk, index, retrieve."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .embeddings import Embedder, cosine


@dataclass
class Chunk:
    text: str
    source: str
    heading: str = ""
    vector: list[float] = field(default_factory=list)


@dataclass
class Faq:
    question: str
    answer: str
    source: str = "faqs.json"
    vector: list[float] = field(default_factory=list)


@dataclass
class Hit:
    chunk: Chunk
    score: float


def chunk_text(text: str, size: int = 700, overlap: int = 100) -> list[str]:
    """Split on paragraph boundaries, packing paragraphs up to `size` chars."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > size:  # very long paragraph: hard-split with overlap
            if current:
                chunks.append(current)
                current = ""
            step = max(1, size - overlap)
            for i in range(0, len(para), step):
                chunks.append(para[i : i + size])
            continue
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= size:
            current = candidate
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{para}" if tail else para
    if current:
        chunks.append(current)
    return chunks


class KnowledgeBase:
    def __init__(self, embedder: Embedder, chunk_size: int = 700, chunk_overlap: int = 100):
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks: list[Chunk] = []
        self.faqs: list[Faq] = []
        self.documents: list[str] = []
        self.loaded = False

    def ensure_loaded(self, kb_dir: Path) -> None:
        """Load on first use so importing the app never downloads a model."""
        if not self.loaded:
            self.load_dir(kb_dir)

    def load_dir(self, kb_dir: Path) -> None:
        """Index every .md/.txt under kb_dir plus faqs.json if present."""
        self.chunks, self.faqs, self.documents = [], [], []
        kb_dir = Path(kb_dir)
        for path in sorted(kb_dir.rglob("*")):
            if path.suffix.lower() in {".md", ".txt"} and path.is_file():
                rel = str(path.relative_to(kb_dir))
                self.documents.append(rel)
                heading = ""
                for piece in chunk_text(
                    path.read_text(encoding="utf-8"), self.chunk_size, self.chunk_overlap
                ):
                    for line in piece.splitlines():
                        if line.startswith("#"):
                            heading = line.lstrip("# ").strip()
                    self.chunks.append(Chunk(text=piece, source=rel, heading=heading))
            elif path.name == "faqs.json" and path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                for item in data.get("faqs", []):
                    self.faqs.append(
                        Faq(question=item["question"], answer=item["answer"])
                    )
                    # FAQs are also retrievable knowledge.
                    self.chunks.append(
                        Chunk(
                            text=f"Q: {item['question']}\nA: {item['answer']}",
                            source="faqs.json",
                            heading=item["question"],
                        )
                    )
        if self.chunks:
            vectors = self.embedder.embed([c.text for c in self.chunks])
            for chunk, vec in zip(self.chunks, vectors):
                chunk.vector = vec
        if self.faqs:
            vectors = self.embedder.embed([f.question for f in self.faqs])
            for faq, vec in zip(self.faqs, vectors):
                faq.vector = vec
        self.loaded = True

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        if not self.chunks:
            return []
        qvec = self.embedder.embed([query])[0]
        hits = [Hit(chunk=c, score=cosine(qvec, c.vector)) for c in self.chunks]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def best_faq(self, query: str) -> tuple[Faq | None, float]:
        if not self.faqs:
            return None, 0.0
        qvec = self.embedder.embed([query])[0]
        best, best_score = None, 0.0
        for faq in self.faqs:
            score = cosine(qvec, faq.vector)
            if score > best_score:
                best, best_score = faq, score
        return best, best_score
