import re
from typing import Any

from rag.application.errors import InvalidCitationError


_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def extract_citation_numbers(answer: str) -> list[int]:
    return [int(value) for value in _CITATION_PATTERN.findall(answer)]


def validate_citations(
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return cited passages, rejecting numbers that were not retrieved."""
    cited_numbers = extract_citation_numbers(answer)
    max_rank = len(retrieved_chunks)
    invalid = sorted({number for number in cited_numbers if number < 1 or number > max_rank})
    if invalid:
        raise InvalidCitationError(
            "Answer cited passage numbers that were not retrieved: "
            + ", ".join(str(number) for number in invalid)
        )

    citations: list[dict[str, Any]] = []
    seen: set[int] = set()
    for number in cited_numbers:
        if number in seen:
            continue
        seen.add(number)
        chunk = retrieved_chunks[number - 1]
        payload = chunk.get("payload") or chunk
        citations.append(
            {
                "passage": number,
                "chunk_id": payload.get("chunk_id"),
                "source": payload.get("source"),
                "source_path": payload.get("source_path"),
            }
        )
    return citations
