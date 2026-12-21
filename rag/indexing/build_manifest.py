import hashlib
import json
from pathlib import Path
from typing import Any

from rag.ingestion.ids import CHUNKING_VERSION


DEFAULT_MANIFEST_PATH = Path("data/indexes/build_manifest.json")


class IndexMismatchError(RuntimeError):
    """Raised when Qdrant and SQLite do not describe the same corpus build."""


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def compute_build_id(
    chunks: list[dict[str, Any]],
    config_text: str,
    embedding_model: str,
) -> str:
    """Create a build ID from corpus chunks, config, chunking version, and model."""
    chunk_fingerprint = [
        {
            "id": chunk.get("id") or chunk.get("chunk_id"),
            "revision": (chunk.get("metadata") or {}).get("content_revision"),
            "text_hash": _sha256_text(chunk.get("text") or ""),
        }
        for chunk in chunks
    ]
    payload = {
        "chunking_version": CHUNKING_VERSION,
        "embedding_model": embedding_model,
        "config_sha256": _sha256_text(config_text),
        "chunks": sorted(chunk_fingerprint, key=lambda item: str(item["id"])),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def write_build_manifest(
    path: Path,
    build_id: str,
    chunk_ids: list[str],
    embedding_model: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "build_id": build_id,
        "chunking_version": CHUNKING_VERSION,
        "embedding_model": embedding_model,
        "chunk_count": len(chunk_ids),
        "chunk_ids": sorted(chunk_ids),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_chunks_jsonl(path: Path) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def assert_index_builds_match(
    qdrant_build_id: str | None,
    lexical_build_id: str | None,
    qdrant_chunk_ids: list[str] | None = None,
    lexical_chunk_ids: list[str] | None = None,
) -> None:
    """Block search when the two stores do not describe the same build."""
    if not qdrant_build_id or not lexical_build_id:
        raise IndexMismatchError(
            "Index build metadata is missing. Rebuild both indexes together."
        )

    if qdrant_build_id != lexical_build_id:
        raise IndexMismatchError(
            "Qdrant and SQLite build IDs do not match: "
            f"qdrant={qdrant_build_id} sqlite={lexical_build_id}. "
            "Rebuild both indexes together."
        )

    if qdrant_chunk_ids is not None and lexical_chunk_ids is not None:
        if sorted(qdrant_chunk_ids) != sorted(lexical_chunk_ids):
            raise IndexMismatchError(
                "Qdrant and SQLite chunk IDs do not match. "
                "Rebuild both indexes together."
            )
