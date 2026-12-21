"""Generate or score held-out answers. Run generation yourself; do not auto-grade."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import yaml

from rag.application.errors import GenerationError, InvalidCitationError, RetrievalError
from rag.evaluation.held_out_answers import (
    grades_are_complete,
    record_answer_result,
    summarize_grades,
)
from rag.retrieval.modes import DEFAULT_RETRIEVAL_MODE, SUPPORTED_RETRIEVAL_MODES
from scripts.eval_retrieval import load_eval_cases


DEFAULT_CASES_PATH = Path("data/eval/held_out.yaml")
DEFAULT_GRADES_PATH = Path("data/eval/held_out_grades.yaml")
DEFAULT_ANSWERS_PATH = Path("data/eval/results/held_out_answers.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or score the held-out answer study."
    )
    parser.add_argument(
        "--score",
        action="store_true",
        help="Count filled manual grades without generating answers.",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=sorted(SUPPORTED_RETRIEVAL_MODES),
        default=DEFAULT_RETRIEVAL_MODE,
    )
    parser.add_argument("--cases-path", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--grades-path", type=Path, default=DEFAULT_GRADES_PATH)
    parser.add_argument("--answers-path", type=Path, default=DEFAULT_ANSWERS_PATH)
    return parser.parse_args()


def load_grades(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    grades = data.get("grades") if isinstance(data, dict) else None
    if not isinstance(grades, list):
        raise ValueError("Grade file must contain a top-level 'grades' list.")
    return grades


def write_answers(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def generate_answers(args: argparse.Namespace) -> int:
    from rag.application.rag_service import RAGService

    cases = load_eval_cases(args.cases_path)
    service = RAGService()
    rows: list[dict[str, Any]] = []

    for case in cases:
        start = perf_counter()
        try:
            result = service.answer(
                query=case["query"],
                top_k=5,
                retrieval_mode=args.retrieval_mode,
            )
            error = None
        except (RetrievalError, GenerationError, InvalidCitationError) as exc:
            result = None
            error = str(exc)
        elapsed_ms = (perf_counter() - start) * 1000
        rows.append(record_answer_result(case, result, elapsed_ms, error=error))
        print(f"{case['id']}: {rows[-1]['status'] or 'error'}")

    write_answers(
        args.answers_path,
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "retrieval_mode": args.retrieval_mode,
            "top_k": 5,
            "results": rows,
        },
    )
    print(args.answers_path)
    print("Fill data/eval/held_out_grades.yaml, then rerun with --score.")
    return 0


def score_answers(args: argparse.Namespace) -> int:
    grades = load_grades(args.grades_path)
    if not grades_are_complete(grades):
        raise SystemExit("Held-out grades are incomplete.")

    answers = None
    if args.answers_path.exists():
        payload = json.loads(args.answers_path.read_text(encoding="utf-8"))
        answers = payload.get("results")

    summary = summarize_grades(grades, answers)
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    args = parse_args()
    if args.score:
        return score_answers(args)
    return generate_answers(args)


if __name__ == "__main__":
    raise SystemExit(main())
