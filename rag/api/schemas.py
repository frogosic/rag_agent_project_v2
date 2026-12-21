from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from rag.retrieval.modes import DEFAULT_RETRIEVAL_MODE, RetrievalMode


AskStatus = Literal["answered", "insufficient_evidence"]


class AskRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
        description="User question to answer using retrieved context.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of chunks to retrieve.",
    )
    filters: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional metadata filters applied during retrieval.",
    )
    retrieval_mode: RetrievalMode = Field(
        default=DEFAULT_RETRIEVAL_MODE,
        description="Retrieval mode used to select context chunks.",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("Query must not be blank.")

        return normalized


class RetrievedChunkResponse(BaseModel):
    rank: int
    score: float | None = None
    source: str | None = None
    source_path: str | None = None
    content_type: str | None = None
    domain: str | None = None
    doc_role: str | None = None
    chunk_id: str | None = None
    document_id: str | None = None
    section_id: str | None = None
    text: str | None = None


class CitationResponse(BaseModel):
    passage: int
    chunk_id: str | None = None
    source: str | None = None
    source_path: str | None = None


class AskResponse(BaseModel):
    run_id: str
    status: AskStatus
    query: str
    filters: dict[str, Any]
    top_k: int
    retrieval_mode: RetrievalMode
    retrieval_debug: dict[str, Any] = Field(default_factory=dict)
    answer: str
    citations: list[CitationResponse] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunkResponse]
