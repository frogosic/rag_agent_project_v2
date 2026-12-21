import json
from pathlib import Path

from rag.stores.sqlite_lexical_store import SQLiteLexicalStore


def _write_chunks(path: Path) -> None:
    chunks = [
        {
            "id": "chk_refresh",
            "document_id": "doc_session",
            "section_id": "sec_refresh",
            "text": "Refresh flow uses POST /auth/refresh with a refresh token.",
            "metadata": {
                "source": "session_management.md",
                "source_path": "data/raw/technical/session_management.md",
                "content_type": "technical",
                "domain": "technical",
                "doc_role": "reference",
            },
        },
        {
            "id": "chk_login",
            "document_id": "doc_api",
            "section_id": "sec_login",
            "text": "POST /auth/login exchanges credentials for tokens.",
            "metadata": {
                "source": "auth_api_reference.md",
                "source_path": "data/raw/technical/auth_api_reference.md",
                "content_type": "technical",
                "domain": "technical",
                "doc_role": "reference",
            },
        },
        {
            "id": "chk_ticket",
            "document_id": "doc_ticket",
            "section_id": "sec_ticket",
            "text": "SUP-1108 failed because the signing key id was missing.",
            "metadata": {
                "source": "SUP-1108.txt",
                "source_path": "data/raw/support/SUP-1108.txt",
                "content_type": "support_ticket",
                "domain": "support",
                "doc_role": "incident",
            },
        },
    ]

    with path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk) + "\n")


def test_sqlite_lexical_search_and_filters(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    db_path = tmp_path / "lexical.sqlite"
    _write_chunks(chunks_path)

    store = SQLiteLexicalStore(db_path=db_path)
    store.rebuild_from_chunks(chunks_path)

    refresh_hits = store.search("POST /auth/refresh", limit=5)
    assert refresh_hits
    assert refresh_hits[0]["payload"]["chunk_id"] == "chk_refresh"
    assert refresh_hits[0]["retrieval_mode"] == "lexical_sqlite"

    ticket_hits = store.search("SUP-1108", limit=5)
    assert ticket_hits[0]["payload"]["source"] == "SUP-1108.txt"

    support_hits = store.search("SUP-1108", limit=5, filters={"domain": "support"})
    assert [hit["payload"]["chunk_id"] for hit in support_hits] == ["chk_ticket"]

    technical_hits = store.search("SUP-1108", limit=5, filters={"domain": "technical"})
    assert technical_hits == []


def test_sqlite_lexical_search_rejects_blank_query(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    db_path = tmp_path / "lexical.sqlite"
    _write_chunks(chunks_path)

    store = SQLiteLexicalStore(db_path=db_path)
    store.rebuild_from_chunks(chunks_path)

    assert store.search("   ") == []
