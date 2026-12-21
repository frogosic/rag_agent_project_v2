import pytest

from rag.application.errors import InvalidCitationError
from rag.generation.citations import validate_citations


def test_validate_citations_accepts_retrieved_passage_numbers() -> None:
    citations = validate_citations(
        "Refresh tokens rotate on every use. [1]",
        [{"payload": {"chunk_id": "chk_1", "source": "session_management.md"}}],
    )

    assert citations == [
        {
            "passage": 1,
            "chunk_id": "chk_1",
            "source": "session_management.md",
            "source_path": None,
        }
    ]


def test_validate_citations_rejects_invented_passage_numbers() -> None:
    with pytest.raises(InvalidCitationError, match="were not retrieved"):
        validate_citations(
            "This is supported by [9].",
            [{"payload": {"chunk_id": "chk_1", "source": "session_management.md"}}],
        )
