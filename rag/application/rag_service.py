import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from rag.application.ask_request import (
    normalize_filters,
    normalize_query,
    normalize_retrieval_mode,
    normalize_top_k,
)
from rag.application.errors import (
    GenerationError,
    InvalidCitationError,
    RetrievalError,
)
from rag.application.logging_policy import summarize_query
from rag.generation.answer_service import INSUFFICIENT_EVIDENCE_ANSWER, AnswerService
from rag.generation.citations import validate_citations
from rag.indexing.build_manifest import IndexMismatchError, assert_index_builds_match
from rag.indexing.embedding_service import EmbeddingService
from rag.stores.qdrant_store import QdrantStore
from rag.retrieval.hybrid_retriever import HybridRetriever
from rag.retrieval.modes import DEFAULT_RETRIEVAL_MODE, RetrievalMode
from rag.retrieval.retriever import RetrieveRequest, Retriever

logger = logging.getLogger(__name__)


class RAGService:
    """Application-level service for retrieval-augmented answering."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        qdrant_store: QdrantStore | None = None,
        answer_service: AnswerService | None = None,
        hybrid_retriever: HybridRetriever | None = None,
        collection_name: str = "rag_chunks",
        vector_name: str = "dense",
        qdrant_url: str = "http://localhost:6333",
    ) -> None:
        self.embedding_service: EmbeddingService = (
            embedding_service or EmbeddingService()
        )

        probe_vector: list[float] = self.embedding_service.embed_text("dimension probe")

        self.qdrant_store: QdrantStore = qdrant_store or QdrantStore(
            url=qdrant_url,
            collection_name=collection_name,
            vector_name=vector_name,
            vector_size=len(probe_vector),
        )

        self.answer_service: AnswerService = answer_service or AnswerService()

        self.hybrid_retriever: HybridRetriever = hybrid_retriever or HybridRetriever(
            embedding_service=self.embedding_service,
            qdrant_store=self.qdrant_store,
        )
        self.retriever = Retriever(
            embedding_service=self.embedding_service,
            qdrant_store=self.qdrant_store,
            hybrid_retriever=self.hybrid_retriever,
        )

    def _retrieve(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any],
        retrieval_mode: RetrievalMode,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Retrieve chunks using the selected retrieval mode."""
        return self.retriever.retrieve(
            RetrieveRequest(
                query=query,
                top_k=top_k,
                filters=filters,
                mode=retrieval_mode,
            )
        )

    def answer(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        retrieval_mode: RetrievalMode = DEFAULT_RETRIEVAL_MODE,
    ) -> dict[str, Any]:
        """Retrieve relevant chunks and generate a grounded answer."""
        query = normalize_query(query)
        top_k = normalize_top_k(top_k)
        filters = normalize_filters(filters)
        retrieval_mode = normalize_retrieval_mode(retrieval_mode)  # type: ignore[assignment]

        run_id = self._make_run_id()

        logger.info("Running RAG query: %s", summarize_query(query))
        logger.info("top_k: %s", top_k)
        logger.info("filters: %s", filters)
        logger.info("retrieval_mode: %s", retrieval_mode)

        try:
            retrieved_chunks, retrieval_debug = self._retrieve(
                query=query,
                top_k=top_k,
                filters=filters,
                retrieval_mode=retrieval_mode,
            )
        except Exception as exc:
            raise RetrievalError("Failed to retrieve chunks.") from exc

        formatted_chunks = self._format_retrieved_chunks(retrieved_chunks)

        if not retrieved_chunks:
            return {
                "run_id": run_id,
                "status": "insufficient_evidence",
                "query": query,
                "filters": filters,
                "top_k": top_k,
                "retrieval_mode": retrieval_mode,
                "retrieval_debug": retrieval_debug,
                "answer": INSUFFICIENT_EVIDENCE_ANSWER,
                "citations": [],
                "retrieved_chunks": [],
            }

        try:
            answer: str = self.answer_service.answer(
                query=query,
                retrieved_chunks=retrieved_chunks,
            )
            citations = validate_citations(answer, retrieved_chunks)
        except InvalidCitationError:
            raise
        except Exception as exc:
            raise GenerationError("Failed to generate grounded answer.") from exc

        status = (
            "insufficient_evidence"
            if answer.strip() == INSUFFICIENT_EVIDENCE_ANSWER
            else "answered"
        )

        return {
            "run_id": run_id,
            "status": status,
            "query": query,
            "filters": filters,
            "top_k": top_k,
            "retrieval_mode": retrieval_mode,
            "retrieval_debug": retrieval_debug,
            "answer": answer,
            "citations": citations,
            "retrieved_chunks": formatted_chunks,
        }

    def readiness_check(self) -> dict[str, Any]:
        """Check whether required RAG dependencies are available."""
        try:
            qdrant_status: dict[str, Any] = self.qdrant_store.readiness_check()
        except Exception as exc:
            raise RetrievalError("Qdrant readiness check failed.") from exc

        lexical_store = self.retriever.lexical_store
        lexical_ready = lexical_store.db_path.exists()
        lexical_build_id = lexical_store.read_build_id() if lexical_ready else None
        qdrant_build_id = None
        builds_match = False
        mismatch_reason = None

        try:
            qdrant_build_id = self.qdrant_store.read_build_id()
            assert_index_builds_match(
                qdrant_build_id=qdrant_build_id,
                lexical_build_id=lexical_build_id,
                qdrant_chunk_ids=self.qdrant_store.list_indexed_chunk_ids(),
                lexical_chunk_ids=lexical_store.list_indexed_chunk_ids(),
            )
            builds_match = True
        except IndexMismatchError as exc:
            mismatch_reason = str(exc)
        except Exception as exc:
            mismatch_reason = str(exc)

        ready = bool(
            qdrant_status["ready"]
            and lexical_ready
            and builds_match
        )

        return {
            "ready": ready,
            "dependencies": {
                "qdrant": qdrant_status,
                "lexical": {
                    "path": str(lexical_store.db_path),
                    "exists": lexical_ready,
                    "build_id": lexical_build_id,
                    "ready": lexical_ready and lexical_build_id is not None,
                },
                "builds": {
                    "qdrant_build_id": qdrant_build_id,
                    "lexical_build_id": lexical_build_id,
                    "match": builds_match,
                    "reason": mismatch_reason,
                },
            },
        }

    @staticmethod
    def _make_run_id() -> str:
        """Create a traceable run ID for one RAG request."""
        timestamp: str = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suffix: str = uuid.uuid4().hex[:8]
        return f"ask_{timestamp}_{suffix}"

    @staticmethod
    def _format_retrieved_chunks(
        retrieved_chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Convert retrieved Qdrant results into a stable response shape."""
        formatted_chunks: list[dict[str, Any]] = []

        for index, result in enumerate(retrieved_chunks, start=1):
            payload: dict[str, Any] = result.get("payload") or {}

            formatted_chunks.append(
                {
                    "rank": index,
                    "score": result.get("score"),
                    "source": payload.get("source"),
                    "source_path": payload.get("source_path"),
                    "content_type": payload.get("content_type"),
                    "domain": payload.get("domain"),
                    "doc_role": payload.get("doc_role"),
                    "chunk_id": payload.get("chunk_id"),
                    "document_id": payload.get("document_id"),
                    "section_id": payload.get("section_id"),
                    "text": payload.get("text"),
                }
            )

        return formatted_chunks
