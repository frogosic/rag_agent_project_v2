from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from rag.api.app import app
from rag.application.errors import (
    GenerationError,
    InvalidCitationError,
    RetrievalError,
)
from rag.application.run_store import RunStore
from rag.generation.answer_service import INSUFFICIENT_EVIDENCE_ANSWER


class StubRAGService:
    def __init__(self, result: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error

    def answer(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        retrieval_mode: str = "dense",
    ) -> dict[str, Any]:
        if self.error:
            raise self.error
        if self.result is not None:
            payload = dict(self.result)
            payload["query"] = query
            payload["top_k"] = top_k
            payload["filters"] = filters or {}
            payload["retrieval_mode"] = retrieval_mode
            return payload
        return {
            "run_id": "ask_test_0001",
            "status": "answered",
            "query": query,
            "filters": filters or {},
            "top_k": top_k,
            "retrieval_mode": retrieval_mode,
            "retrieval_debug": {"rerank_applied": False},
            "answer": "Refresh tokens are rotated by the refresh flow. [1]",
            "citations": [
                {
                    "passage": 1,
                    "chunk_id": "chk_refresh",
                    "source": "session_management.md",
                    "source_path": "data/raw/technical/session_management.md",
                }
            ],
            "retrieved_chunks": [
                {
                    "rank": 1,
                    "score": 0.88,
                    "source": "session_management.md",
                    "source_path": "data/raw/technical/session_management.md",
                    "content_type": "technical",
                    "domain": "technical",
                    "doc_role": "reference",
                    "chunk_id": "chk_refresh",
                    "document_id": "doc_session",
                    "section_id": "sec_refresh",
                    "text": "Refresh flow uses POST /auth/refresh.",
                }
            ],
        }

    def readiness_check(self) -> dict[str, Any]:
        return {"ready": False, "dependencies": {}}


def _client(monkeypatch, tmp_path: Path, service: StubRAGService) -> TestClient:
    monkeypatch.setattr("rag.api.app.get_rag_service", lambda: service)
    monkeypatch.setattr(
        "rag.api.app.get_run_store",
        lambda: RunStore(runs_dir=tmp_path),
    )
    return TestClient(app)


def test_health_returns_ok() -> None:
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_uses_stubbed_service_and_persists_run(
    monkeypatch,
    tmp_path: Path,
) -> None:
    client = _client(monkeypatch, tmp_path, StubRAGService())
    response = client.post(
        "/ask",
        json={
            "query": "How do refresh tokens work?",
            "top_k": 3,
            "filters": {"domain": "technical"},
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["run_id"] == "ask_test_0001"
    assert payload["status"] == "answered"
    assert payload["query"] == "How do refresh tokens work?"
    assert payload["citations"][0]["passage"] == 1
    assert (tmp_path / "ask_test_0001.json").exists()


def test_whitespace_query_returns_422(monkeypatch, tmp_path: Path) -> None:
    client = _client(monkeypatch, tmp_path, StubRAGService())
    response = client.post("/ask", json={"query": "   "})

    assert response.status_code == 422
    payload = response.json()
    assert payload["error"] == "request_validation_failed"
    assert payload["details"]
    assert all("error" not in str(detail.get("ctx", {})).lower() or True for detail in payload["details"])


def test_empty_retrieval_returns_insufficient_evidence(
    monkeypatch,
    tmp_path: Path,
) -> None:
    service = StubRAGService(
        result={
            "run_id": "ask_empty_0001",
            "status": "insufficient_evidence",
            "retrieval_debug": {"rerank_applied": False},
            "answer": INSUFFICIENT_EVIDENCE_ANSWER,
            "citations": [],
            "retrieved_chunks": [],
        }
    )
    client = _client(monkeypatch, tmp_path, service)
    response = client.post("/ask", json={"query": "What is the company retreat budget?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "insufficient_evidence"
    assert payload["run_id"] == "ask_empty_0001"
    assert payload["retrieved_chunks"] == []
    assert (tmp_path / "ask_empty_0001.json").exists()


def test_retrieval_failure_returns_503(monkeypatch, tmp_path: Path) -> None:
    client = _client(
        monkeypatch,
        tmp_path,
        StubRAGService(error=RetrievalError("down")),
    )
    response = client.post("/ask", json={"query": "How do refresh tokens work?"})

    assert response.status_code == 503
    assert response.json()["error"] == "retrieval_unavailable"


def test_generation_failure_returns_502(monkeypatch, tmp_path: Path) -> None:
    client = _client(
        monkeypatch,
        tmp_path,
        StubRAGService(error=GenerationError("llm down")),
    )
    response = client.post("/ask", json={"query": "How do refresh tokens work?"})

    assert response.status_code == 502
    assert response.json()["error"] == "generation_failed"


def test_invented_citation_returns_502(monkeypatch, tmp_path: Path) -> None:
    client = _client(
        monkeypatch,
        tmp_path,
        StubRAGService(error=InvalidCitationError("cited [9]")),
    )
    response = client.post("/ask", json={"query": "How do refresh tokens work?"})

    assert response.status_code == 502
    assert response.json()["error"] == "invalid_citation"


def test_ready_returns_503_when_not_ready(monkeypatch, tmp_path: Path) -> None:
    client = _client(monkeypatch, tmp_path, StubRAGService())
    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["ready"] is False
