from pathlib import Path
from typing import Any, Protocol


class EmbeddingClient(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed_text(self, text: str) -> list[float]: ...


class VectorStore(Protocol):
    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]: ...

    def read_build_id(self) -> str | None: ...

    def list_indexed_chunk_ids(self) -> list[str]: ...


class LexicalStore(Protocol):
    @property
    def db_path(self) -> Path: ...

    def search(
        self,
        query: str,
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]: ...

    def read_build_id(self) -> str | None: ...

    def list_indexed_chunk_ids(self) -> list[str]: ...
