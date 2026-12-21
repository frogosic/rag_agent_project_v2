from pathlib import Path
from typing import Any

from rag.retrieval.retriever import RetrieveRequest, Retriever


class FakeEmbedding:
    dimension = 3

    def embed_text(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class FakeQdrant:
    def __init__(self) -> None:
        self.last_filters: dict[str, Any] | None = None
        self.last_limit: int | None = None

    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        self.last_filters = filters
        self.last_limit = limit
        return [
            {
                "score": 0.9,
                "payload": {"chunk_id": "shared", "text": "dense hit"},
            }
        ][:limit]

    def read_build_id(self) -> str:
        return "build"

    def list_indexed_chunk_ids(self) -> list[str]:
        return ["shared"]


class FakeLexical:
    db_path = Path("fake-lexical.sqlite")

    def __init__(self) -> None:
        self.last_filters: dict[str, Any] | None = None

    def search(
        self,
        query: str,
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        self.last_filters = filters
        return [
            {
                "score": 1.2,
                "retrieval_mode": "lexical_sqlite",
                "payload": {"chunk_id": "shared", "text": "lexical hit"},
            }
        ][:limit]

    def read_build_id(self) -> str:
        return "build"

    def list_indexed_chunk_ids(self) -> list[str]:
        return ["shared"]


class RecordingReranker:
    def __init__(self) -> None:
        self.calls = 0
        self.last_query: str | None = None

    def rerank(
        self,
        *,
        query: str,
        candidates: list[dict[str, Any]],
        limit: int,
    ) -> list[dict[str, Any]]:
        self.calls += 1
        self.last_query = query
        return candidates[:limit]


def test_lexical_retrieve_does_not_require_embeddings() -> None:
    retriever = Retriever(
        embedding_service=None,
        qdrant_store=None,
        lexical_store=FakeLexical(),
    )

    hits, diagnostics = retriever.retrieve(
        RetrieveRequest(query="SUP-1108", top_k=5, mode="lexical")
    )

    assert hits[0]["payload"]["chunk_id"] == "shared"
    assert diagnostics["rerank_applied"] is False
    assert retriever._embedding_service is None


def test_rerank_bypass_does_not_call_reranker() -> None:
    reranker = RecordingReranker()
    retriever = Retriever(
        embedding_service=FakeEmbedding(),
        qdrant_store=FakeQdrant(),
        lexical_store=FakeLexical(),
        reranker=reranker,
    )

    hits, diagnostics = retriever.retrieve(
        RetrieveRequest(
            query="POST /auth/refresh",
            top_k=5,
            mode="hybrid_rrf_rerank",
            branch_depth=15,
            fused_depth=15,
        )
    )

    assert diagnostics["rerank_applied"] is False
    assert diagnostics["rerank_bypass_reason"] == "exact_lookup_query"
    assert reranker.calls == 0
    assert reranker.last_query is None
    assert hits


def test_exact_ticket_id_filters_to_that_ticket_source() -> None:
    qdrant = FakeQdrant()
    retriever = Retriever(
        embedding_service=FakeEmbedding(),
        qdrant_store=qdrant,
        lexical_store=FakeLexical(),
    )

    retriever.retrieve(RetrieveRequest(query="SUP-1156", top_k=5, mode="dense"))

    assert qdrant.last_filters == {"source": "SUP-1156.txt"}
    assert qdrant.last_limit == 20


def test_exact_ticket_id_does_not_override_explicit_source_filter() -> None:
    qdrant = FakeQdrant()
    retriever = Retriever(
        embedding_service=FakeEmbedding(),
        qdrant_store=qdrant,
        lexical_store=FakeLexical(),
    )

    retriever.retrieve(
        RetrieveRequest(
            query="SUP-1156",
            top_k=5,
            mode="dense",
            filters={"source": "SUP-1108.txt"},
        )
    )

    assert qdrant.last_filters == {"source": "SUP-1108.txt"}


def test_ordinary_query_does_not_add_ticket_source_filter() -> None:
    qdrant = FakeQdrant()
    retriever = Retriever(
        embedding_service=FakeEmbedding(),
        qdrant_store=qdrant,
        lexical_store=FakeLexical(),
    )

    retriever.retrieve(
        RetrieveRequest(query="How do refresh tokens work?", top_k=5, mode="dense")
    )

    assert qdrant.last_filters == {}
    assert qdrant.last_limit == 5
