from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from rag.api.app import app
from rag.application.rag_service import RAGService
from rag.application.run_store import RunStore
from rag.generation.answer_service import (
    DEFAULT_SYSTEM_PROMPT,
    INSUFFICIENT_EVIDENCE_ANSWER,
)


class FakeEmbedding:
    dimension = 3

    def embed_text(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class FakeQdrant:
    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return [
            {
                "score": 0.41,
                "payload": {
                    "chunk_id": "chk_unrelated",
                    "source": "session_management.md",
                    "source_path": "data/raw/technical/session_management.md",
                    "content_type": "technical",
                    "domain": "technical",
                    "doc_role": "reference",
                    "document_id": "doc_session",
                    "section_id": "sec_refresh",
                    "text": "Refresh flow uses POST /auth/refresh.",
                },
            }
        ][:limit]


class StubAnswerService:
    def __init__(self, answer: str) -> None:
        self._answer = answer

    def answer(
        self,
        query: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> str:
        return self._answer


def _rag_service(answer: str) -> RAGService:
    return RAGService(
        embedding_service=FakeEmbedding(),  # type: ignore[arg-type]
        qdrant_store=FakeQdrant(),  # type: ignore[arg-type]
        answer_service=StubAnswerService(answer),  # type: ignore[arg-type]
    )


def test_system_prompt_requires_exact_insufficient_evidence_sentence() -> None:
    assert INSUFFICIENT_EVIDENCE_ANSWER in DEFAULT_SYSTEM_PROMPT
    assert "reply with exactly this sentence and nothing else" in DEFAULT_SYSTEM_PROMPT


def test_canned_refusal_is_insufficient_evidence_when_chunks_are_present() -> None:
    result = _rag_service(INSUFFICIENT_EVIDENCE_ANSWER).answer(
        "What is the office Wi-Fi password?"
    )

    assert result["retrieved_chunks"]
    assert result["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
    assert result["status"] == "insufficient_evidence"
    assert result["citations"] == []


def test_cited_answer_stays_answered_when_chunks_are_present() -> None:
    result = _rag_service("Refresh tokens are rotated by the refresh flow. [1]").answer(
        "How do refresh tokens work?"
    )

    assert result["retrieved_chunks"]
    assert result["status"] == "answered"
    assert result["citations"][0]["passage"] == 1


def test_ask_marks_canned_refusal_insufficient_evidence_with_retrieved_chunks(
    monkeypatch,
    tmp_path: Path,
) -> None:
    service = _rag_service(INSUFFICIENT_EVIDENCE_ANSWER)
    monkeypatch.setattr("rag.api.app.get_rag_service", lambda: service)
    monkeypatch.setattr(
        "rag.api.app.get_run_store",
        lambda: RunStore(runs_dir=tmp_path),
    )
    client = TestClient(app)

    response = client.post(
        "/ask",
        json={"query": "What is the office Wi-Fi password?"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "insufficient_evidence"
    assert payload["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
    assert payload["retrieved_chunks"]
    assert payload["citations"] == []
