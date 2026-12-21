from pathlib import Path

import pytest
import yaml

from rag.evaluation.held_out_answers import (
    blank_grades,
    grades_are_complete,
    record_answer_result,
    summarize_grades,
)
from scripts.eval_retrieval import load_eval_cases


def test_grade_sheet_matches_held_out_cases(project_root: Path) -> None:
    cases = load_eval_cases(project_root / "data/eval/held_out.yaml")
    grades = yaml.safe_load(
        (project_root / "data/eval/held_out_grades.yaml").read_text(encoding="utf-8")
    )["grades"]

    assert [grade["id"] for grade in grades] == [case["id"] for case in cases]
    assert [grade["answerable"] for grade in grades] == [
        bool(case["answerable"]) for case in cases
    ]
    for case, grade in zip(cases, grades, strict=True):
        expected_keys = set(blank_grades([case])[0])
        assert expected_keys <= set(grade)


def test_answer_recording_keeps_manual_grading_separate() -> None:
    case = {
        "id": "held_tech_01_refresh_reuse",
        "category": "technical",
        "answerable": True,
        "query": "What happens if a refresh token is used twice?",
    }
    row = record_answer_result(
        case,
        {
            "status": "answered",
            "answer": "The session is revoked. [1]",
            "citations": [{"passage": 1, "chunk_id": "c1", "source": "session_management.md"}],
            "retrieved_chunks": [
                {
                    "rank": 1,
                    "source": "session_management.md",
                    "chunk_id": "c1",
                    "text": "refresh_token_reused",
                }
            ],
        },
        elapsed_ms=12.3456,
    )

    assert row["status"] == "answered"
    assert row["elapsed_ms"] == 12.346
    assert "facts_correct" not in row


def test_grade_summary_counts_manual_review_only() -> None:
    grades = [
        {
            "id": "a",
            "answerable": True,
            "facts_correct": True,
            "citations_sufficient": True,
        },
        {
            "id": "b",
            "answerable": True,
            "facts_correct": True,
            "citations_sufficient": False,
        },
        {
            "id": "c",
            "answerable": False,
            "abstention_correct": True,
        },
    ]
    answers = [
        {"id": "a", "invalid_citation": False},
        {"id": "b", "invalid_citation": True},
        {"id": "c", "invalid_citation": False},
    ]

    assert summarize_grades(grades, answers) == {
        "answerable_n": 2,
        "correct_sufficiently_cited": 1,
        "unsupported_n": 1,
        "correct_abstentions": 1,
        "nonexistent_citations": 1,
    }


def test_incomplete_grades_cannot_be_scored() -> None:
    with pytest.raises(ValueError, match="incomplete"):
        summarize_grades(
            [{"id": "a", "answerable": True, "facts_correct": True, "citations_sufficient": None}]
        )
