import json
from pathlib import Path
from typing import Any

from scripts.eval_retrieval import evaluate_case, load_eval_cases


EVAL_006_ID = "eval_006_exact_endpoint_refresh"


def _load_eval_006(project_root: Path) -> dict[str, Any]:
    cases = load_eval_cases(project_root / "data/eval/retrieval_eval.yaml")
    matches = [case for case in cases if case["id"] == EVAL_006_ID]
    assert len(matches) == 1
    return matches[0]


def _load_fixture(project_root: Path, name: str) -> list[dict[str, Any]]:
    fixture_path = project_root / "tests/fixtures" / name
    return json.loads(fixture_path.read_text(encoding="utf-8"))


def test_eval_006_expects_refresh_flow_evidence(project_root: Path) -> None:
    case = _load_eval_006(project_root)
    labels = case["expected"]["evidence_any"]

    assert case["query"] == "POST /auth/refresh"
    assert labels == [
        {
            "source": "session_management.md",
            "heading": "Refresh flow",
            "text_contains": "POST /auth/refresh",
        }
    ]


def test_eval_006_rejects_login_only_credit(project_root: Path) -> None:
    case = _load_eval_006(project_root)
    results = _load_fixture(project_root, "eval_006_login_only.json")

    scored = evaluate_case(case, results, retrieval_mode="dense")

    assert scored["passed"] is False
    assert scored["expected_hit"] is False
    assert scored["top_result_source"] == "auth_api_reference.md"
    assert "POST /auth/login" in results[0]["payload"]["text"]
    assert "POST /auth/refresh" not in results[0]["payload"]["text"]


def test_eval_006_accepts_refresh_flow_passage(project_root: Path) -> None:
    case = _load_eval_006(project_root)
    results = _load_fixture(project_root, "eval_006_refresh_flow.json")

    scored = evaluate_case(case, results, retrieval_mode="dense")

    assert scored["passed"] is True
    assert scored["expected_hit"] is True
    assert scored["top_result_source"] == "session_management.md"
    assert "POST /auth/refresh" in results[0]["payload"]["text"]
