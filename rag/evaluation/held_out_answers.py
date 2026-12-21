"""Helpers for the held-out answer study. Manual grades stay separate from generation."""

from typing import Any


ANSWERABLE_GRADE_FIELDS = ("facts_correct", "citations_sufficient")
UNSUPPORTED_GRADE_FIELDS = ("abstention_correct",)


def blank_grade(case: dict[str, Any]) -> dict[str, Any]:
    """Return an unfilled grade row for one held-out case."""
    grade: dict[str, Any] = {
        "id": case["id"],
        "answerable": bool(case["answerable"]),
        "notes": "",
    }
    if case["answerable"]:
        grade["facts_correct"] = None
        grade["citations_sufficient"] = None
    else:
        grade["abstention_correct"] = None
    return grade


def blank_grades(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [blank_grade(case) for case in cases]


def record_answer_result(
    case: dict[str, Any],
    result: dict[str, Any] | None,
    elapsed_ms: float,
    error: str | None = None,
) -> dict[str, Any]:
    """Store one generated answer without deciding whether it is correct."""
    row: dict[str, Any] = {
        "id": case["id"],
        "category": case["category"],
        "answerable": bool(case["answerable"]),
        "query": case["query"],
        "elapsed_ms": round(elapsed_ms, 3),
        "error": error,
        "status": None,
        "answer": None,
        "citations": [],
        "retrieved_chunks": [],
        "invalid_citation": False,
    }
    if result is None:
        row["invalid_citation"] = bool(error and "cited passage" in error.lower())
        return row

    row.update(
        {
            "status": result.get("status"),
            "answer": result.get("answer"),
            "citations": result.get("citations") or [],
            "retrieved_chunks": [
                {
                    "rank": chunk.get("rank"),
                    "source": chunk.get("source"),
                    "chunk_id": chunk.get("chunk_id"),
                    "text": chunk.get("text"),
                }
                for chunk in result.get("retrieved_chunks") or []
            ],
        }
    )
    return row


def grades_are_complete(grades: list[dict[str, Any]]) -> bool:
    for grade in grades:
        fields = (
            ANSWERABLE_GRADE_FIELDS
            if grade.get("answerable")
            else UNSUPPORTED_GRADE_FIELDS
        )
        if any(grade.get(field) is None for field in fields):
            return False
    return True


def summarize_grades(
    grades: list[dict[str, Any]],
    answers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Count manual grades. Do not infer correctness from model output."""
    if not grades_are_complete(grades):
        raise ValueError("Held-out grades are incomplete.")

    answerable = [grade for grade in grades if grade.get("answerable")]
    unsupported = [grade for grade in grades if not grade.get("answerable")]
    cited_and_correct = sum(
        1
        for grade in answerable
        if grade.get("facts_correct") and grade.get("citations_sufficient")
    )
    abstentions = sum(1 for grade in unsupported if grade.get("abstention_correct"))
    invalid_citations = 0
    if answers:
        invalid_citations = sum(1 for row in answers if row.get("invalid_citation"))

    return {
        "answerable_n": len(answerable),
        "correct_sufficiently_cited": cited_and_correct,
        "unsupported_n": len(unsupported),
        "correct_abstentions": abstentions,
        "nonexistent_citations": invalid_citations,
    }
