from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.indexing.embedding_service import EmbeddingService
from rag.retrieval.hybrid_retriever import HybridRetriever
from rag.retrieval.modes import DEFAULT_RETRIEVAL_MODE
from rag.retrieval.query_classifier import is_exact_lookup_query
from rag.retrieval.reranker import CrossEncoderReranker
from rag.retrieval.reranker_config import DEFAULT_RERANKER_MODEL_NAME
from rag.retrieval.reranked_hybrid_retriever import RerankedHybridRetriever
from rag.stores.qdrant_store import QdrantStore
from rag.stores.sqlite_lexical_store import SQLiteLexicalStore


DEFAULT_BRANCH_DEPTH = 15
DEFAULT_FUSED_DEPTH = 15


@dataclass(frozen=True)
class RetrieveRequest:
    query: str
    top_k: int = 5
    filters: dict[str, Any] = field(default_factory=dict)
    mode: str = DEFAULT_RETRIEVAL_MODE
    branch_depth: int = DEFAULT_BRANCH_DEPTH
    fused_depth: int = DEFAULT_FUSED_DEPTH


class Retriever:
    """Shared retrieval entry point for the API, CLI, and evaluator."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        qdrant_store: QdrantStore | None = None,
        lexical_store: SQLiteLexicalStore | None = None,
        hybrid_retriever: HybridRetriever | None = None,
        reranker: CrossEncoderReranker | None = None,
        collection_name: str = "rag_chunks",
        vector_name: str = "dense",
        qdrant_url: str = "http://localhost:6333",
        lexical_db_path: Path = Path("data/indexes/lexical.sqlite"),
    ) -> None:
        self._embedding_service = embedding_service
        self._qdrant_store = qdrant_store
        self._lexical_store = lexical_store or SQLiteLexicalStore(db_path=lexical_db_path)
        self._hybrid_retriever = hybrid_retriever
        self._reranker = reranker
        self.collection_name = collection_name
        self.vector_name = vector_name
        self.qdrant_url = qdrant_url

    @property
    def embedding_service(self) -> EmbeddingService:
        if self._embedding_service is None:
            self._embedding_service = EmbeddingService()
        return self._embedding_service

    @property
    def qdrant_store(self) -> QdrantStore:
        if self._qdrant_store is None:
            self._qdrant_store = QdrantStore(
                url=self.qdrant_url,
                collection_name=self.collection_name,
                vector_name=self.vector_name,
                vector_size=self.embedding_service.dimension,
            )
        return self._qdrant_store

    @property
    def lexical_store(self) -> SQLiteLexicalStore:
        return self._lexical_store

    @property
    def hybrid_retriever(self) -> HybridRetriever:
        if self._hybrid_retriever is None:
            self._hybrid_retriever = HybridRetriever(
                embedding_service=self.embedding_service,
                qdrant_store=self.qdrant_store,
                lexical_store=self.lexical_store,
            )
        return self._hybrid_retriever

    def retrieve(
        self,
        request: RetrieveRequest,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if request.mode == "lexical":
            hits = self.lexical_store.search(
                query=request.query,
                limit=request.top_k,
                filters=request.filters,
            )
            return hits, {
                "rerank_applied": False,
                "branch_depth": request.top_k,
                "fused_depth": request.top_k,
                "final_k": request.top_k,
            }

        if request.mode == "dense":
            query_vector = self.embedding_service.embed_text(request.query)
            results = self.qdrant_store.search(
                query_vector=query_vector,
                limit=request.top_k,
                filters=request.filters,
            )
            hits = [{**result, "retrieval_mode": "dense"} for result in results]
            return hits, {
                "rerank_applied": False,
                "branch_depth": request.top_k,
                "fused_depth": request.top_k,
                "final_k": request.top_k,
            }

        if request.mode == "hybrid_rrf":
            hits = self.hybrid_retriever.search(
                query=request.query,
                limit=request.fused_depth,
                filters=request.filters,
                candidate_limit=request.branch_depth,
            )
            return hits[: request.top_k], {
                "rerank_applied": False,
                "branch_depth": request.branch_depth,
                "fused_depth": request.fused_depth,
                "final_k": request.top_k,
            }

        if request.mode == "hybrid_rrf_rerank":
            fused_hits = self.hybrid_retriever.search(
                query=request.query,
                limit=request.fused_depth,
                filters=request.filters,
                candidate_limit=request.branch_depth,
            )
            diagnostics = {
                "branch_depth": request.branch_depth,
                "fused_depth": request.fused_depth,
                "final_k": request.top_k,
                "candidate_limit": request.fused_depth,
            }

            if is_exact_lookup_query(request.query):
                diagnostics.update(
                    {
                        "rerank_applied": False,
                        "rerank_bypass_reason": "exact_lookup_query",
                    }
                )
                return fused_hits[: request.top_k], diagnostics

            reranked = self._get_reranker().rerank(
                query=request.query,
                candidates=fused_hits,
                limit=request.top_k,
            )
            diagnostics.update(
                {
                    "rerank_applied": True,
                    "rerank_bypass_reason": None,
                }
            )
            return reranked, diagnostics

        raise ValueError(f"Unsupported retrieval mode: {request.mode}")

    def _get_reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(
                model_name=DEFAULT_RERANKER_MODEL_NAME,
            )
        return self._reranker
