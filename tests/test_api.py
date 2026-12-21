from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from rag.api.app import app
from rag.application.run_store import RunStore


class StubRAGService:
    def answer(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        retrieval_mode: str = "dense",
    ) -> dict[str, Any]:
        return {
            "run_id": "ask_test_0001",
            "query": query,
            "filters": filters or {},
            "top_k": top_k,
            "retrieval_mode": retrieval_mode,
            "retrieval_debug": {"rerank_applied": False},
            "answer": "Refresh tokens are rotated by the refresh flow.",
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


def test_health_returns_ok() -> None:
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_uses_stubbed_service_and_persists_run(
    monkeypatch,
    tmp_path: Path,
) -> None:
    run_store = RunStore(runs_dir=tmp_path)
    monkeypatch.setattr("rag.api.app.get_rag_service", lambda: StubRAGService())
    monkeypatch.setattr("rag.api.app.get_run_store", lambda: run_store)

    client = TestClient(app)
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
    assert payload["query"] == "How do refresh tokens work?"
    assert payload["top_k"] == 3
    assert payload["filters"] == {"domain": "technical"}
    assert payload["retrieval_mode"] == "dense"
    assert payload["retrieved_chunks"][0]["chunk_id"] == "chk_refresh"
    assert (tmp_path / "ask_test_0001.json").exists()
