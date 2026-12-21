from pathlib import Path

import pytest

from rag.indexing.build_manifest import (
    IndexMismatchError,
    assert_index_builds_match,
    compute_build_id,
)
from rag.stores.sqlite_lexical_store import SQLiteLexicalStore
from tests.test_sqlite_lexical_store import _write_chunks


def test_compute_build_id_is_stable() -> None:
    chunks = [
        {
            "id": "chk_a",
            "text": "alpha",
            "metadata": {"content_revision": "rev-a"},
        }
    ]

    first = compute_build_id(chunks, "config: a", "model-a")
    second = compute_build_id(chunks, "config: a", "model-a")

    assert first == second
    assert first != compute_build_id(chunks, "config: b", "model-a")


def test_mismatched_build_ids_are_detected() -> None:
    with pytest.raises(IndexMismatchError, match="build IDs do not match"):
        assert_index_builds_match("build-a", "build-b")


def test_missing_build_ids_are_detected() -> None:
    with pytest.raises(IndexMismatchError, match="missing"):
        assert_index_builds_match(None, "build-a")


def test_sqlite_records_build_id(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    db_path = tmp_path / "lexical.sqlite"
    _write_chunks(chunks_path)

    store = SQLiteLexicalStore(db_path=db_path)
    store.rebuild_from_chunks(chunks_path, build_id="build-123")

    assert store.read_build_id() == "build-123"
    assert store.list_indexed_chunk_ids() == [
        "chk_login",
        "chk_refresh",
        "chk_ticket",
    ]
