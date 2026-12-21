from pathlib import Path

from rag.config.content_types import load_content_types_config
from rag.ingestion.pipeline import IngestionPipeline
from rag.ingestion.token_counter import get_token_counter


def _chunks(project_root: Path):
    config = load_content_types_config(project_root / "config/content_types.yaml")
    return IngestionPipeline(config=config, project_root=project_root).run()


def test_no_chunk_exceeds_minilm_limit(project_root: Path) -> None:
    counter = get_token_counter()
    chunks = _chunks(project_root)

    over_limit = [
        (chunk.metadata.get("source"), counter.count(chunk.text))
        for chunk in chunks
        if counter.count(chunk.text) > counter.max_tokens
    ]

    assert counter.max_tokens == 256
    assert over_limit == []
    assert all(chunk.metadata.get("token_count", 0) <= 256 for chunk in chunks)


def test_faq_ticket_and_runbook_carry_context(project_root: Path) -> None:
    chunks = _chunks(project_root)

    faq_tail = [
        chunk
        for chunk in chunks
        if chunk.metadata.get("source") == "medical_leave_faq.txt"
        and "How does medical leave interact with parental leave?" in chunk.text
    ]
    ticket_chunks = [
        chunk for chunk in chunks if chunk.metadata.get("source") == "SUP-1108.txt"
    ]
    ticket_header_chunks = [
        chunk
        for chunk in ticket_chunks
        if chunk.metadata.get("section_heading") == "HEADER"
    ]
    ticket_body_chunks = [
        chunk
        for chunk in chunks
        if chunk.metadata.get("source") == "SUP-1156.txt"
        and "allkeys-lru" in chunk.text
    ]
    split_header_chunks = [
        chunk
        for chunk in chunks
        if chunk.metadata.get("source") == "SUP-1156.txt"
        and chunk.metadata.get("section_heading")
        in {"STATUS", "DATE", "TICKET ID", "CATEGORY", "PRIORITY"}
    ]
    parental_eligibility_chunks = [
        chunk
        for chunk in chunks
        if chunk.metadata.get("source") == "parental_leave_policy.txt"
        and chunk.metadata.get("section_heading") == "2 ELIGIBILITY"
    ]
    parental_preamble_chunks = [
        chunk
        for chunk in chunks
        if chunk.metadata.get("source") == "parental_leave_policy.txt"
        and chunk.metadata.get("section_heading") is None
    ]
    runbook_chunks = [
        chunk
        for chunk in chunks
        if chunk.metadata.get("source") == "auth_troubleshooting_runbook.txt"
    ]

    assert faq_tail
    assert all("MEDICAL LEAVE" in chunk.text for chunk in faq_tail)
    assert ticket_chunks
    assert all("SUP-1108" in chunk.text for chunk in ticket_chunks)
    assert len(ticket_header_chunks) == 1
    assert "STATUS: resolved" in ticket_header_chunks[0].text
    assert ticket_body_chunks
    assert split_header_chunks == []
    assert parental_eligibility_chunks
    assert all(
        "PARENTAL LEAVE POLICY" in chunk.text
        and "six months of continuous employment" in chunk.text
        for chunk in parental_eligibility_chunks
    )
    assert parental_preamble_chunks
    assert all("PARENTAL LEAVE POLICY" in chunk.text for chunk in parental_preamble_chunks)
    assert runbook_chunks
    assert all("auth troubleshooting runbook" in chunk.text.lower() for chunk in runbook_chunks)


def test_long_paragraph_is_split_under_limit() -> None:
    counter = get_token_counter()
    text = "refresh " * 400
    pieces = counter.split_to_limit(text, max_tokens=counter.max_tokens, overlap=16)

    assert len(pieces) > 1
    assert all(counter.count(piece) <= counter.max_tokens for piece in pieces)
