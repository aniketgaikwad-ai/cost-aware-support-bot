"""In-memory store for sessions, messages, handoffs, and cost entries.

Deliberately simple for a portfolio/demo service; the interface is small
enough to swap for SQLite/Postgres later (see README roadmap).
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .costs import CostEntry


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Message:
    role: str  # user | assistant | system
    content: str
    route: str = ""
    model: str = ""
    created_at: str = field(default_factory=_now)


@dataclass
class Handoff:
    id: str
    session_id: str
    reason: str
    status: str = "open"  # open | resolved
    history: list[dict] = field(default_factory=list)
    created_at: str = field(default_factory=_now)
    resolved_at: str = ""
    resolution_note: str = ""


class Store:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.sessions: dict[str, list[Message]] = {}
        self.session_costs: dict[str, list[CostEntry]] = {}
        self.handoffs: dict[str, Handoff] = {}

    def new_session(self) -> str:
        session_id = uuid.uuid4().hex[:12]
        with self._lock:
            self.sessions[session_id] = []
            self.session_costs[session_id] = []
        return session_id

    def ensure_session(self, session_id: str | None) -> str:
        if session_id and session_id in self.sessions:
            return session_id
        if session_id:
            with self._lock:
                self.sessions.setdefault(session_id, [])
                self.session_costs.setdefault(session_id, [])
            return session_id
        return self.new_session()

    def add_message(self, session_id: str, message: Message) -> None:
        with self._lock:
            self.sessions.setdefault(session_id, []).append(message)

    def history(self, session_id: str) -> list[Message]:
        return list(self.sessions.get(session_id, []))

    def add_cost(self, session_id: str, entry: CostEntry) -> None:
        with self._lock:
            self.session_costs.setdefault(session_id, []).append(entry)

    def costs(self, session_id: str | None = None) -> list[CostEntry]:
        if session_id is not None:
            return list(self.session_costs.get(session_id, []))
        return [e for entries in self.session_costs.values() for e in entries]

    def create_handoff(self, session_id: str, reason: str) -> Handoff:
        history = [
            {"role": m.role, "content": m.content, "route": m.route, "model": m.model}
            for m in self.history(session_id)
        ]
        handoff = Handoff(
            id=uuid.uuid4().hex[:12], session_id=session_id, reason=reason, history=history
        )
        with self._lock:
            self.handoffs[handoff.id] = handoff
        return handoff

    def list_handoffs(self, status: str | None = None) -> list[Handoff]:
        items = list(self.handoffs.values())
        if status:
            items = [h for h in items if h.status == status]
        return sorted(items, key=lambda h: h.created_at)

    def resolve_handoff(self, handoff_id: str, note: str = "") -> Handoff | None:
        with self._lock:
            handoff = self.handoffs.get(handoff_id)
            if handoff is None:
                return None
            handoff.status = "resolved"
            handoff.resolved_at = _now()
            handoff.resolution_note = note
            return handoff
