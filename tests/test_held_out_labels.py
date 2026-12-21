from collections import Counter
from pathlib import Path

from rag.config.content_types import load_content_types_config
from rag.evaluation.labels import resolve_evidence_labels
from rag.ingestion.pipeline import IngestionPipeline
from scripts.eval_held_out import summarize
from scripts.eval_retrieval import load_eval_cases


def test_held_out_set_has_required_category_counts(project_root: Path) -> None:
    cases = load_eval_cases(project_root / "data/eval/held_out.yaml")
    counts = Counter(case["category"] for case in cases)

    assert len(cases) == 30
    assert counts == {
        "technical": 10,
        "hr": 8,
        "support": 6,
        "unsupported": 6,
    }
    assert all(case.get("split") == "held_out" for case in cases)
    assert all(case.get("expected_facts") for case in cases)


def test_held_out_answerable_labels_resolve(project_root: Path) -> None:
    cases = [
        case
        for case in load_eval_cases(project_root / "data/eval/held_out.yaml")
        if case.get("answerable")
    ]
    config = load_content_types_config(project_root / "config/content_types.yaml")
    chunks = IngestionPipeline(config=config, project_root=project_root).run()
    resolve_evidence_labels(
        cases,
        [{"id": chunk.id, "text": chunk.text, "metadata": chunk.metadata} for chunk in chunks],
    )


def test_held_out_queries_do_not_copy_development_queries(project_root: Path) -> None:
    development = {
        case["query"]
        for case in load_eval_cases(project_root / "data/eval/retrieval_eval.yaml")
    }
    held_out = {
        case["query"]
        for case in load_eval_cases(project_root / "data/eval/held_out.yaml")
    }

    assert development.isdisjoint(held_out)


def test_partial_evidence_counts_as_hit_but_not_full_coverage() -> None:
    summary = summarize([
        {"rank": 1, "label_ranks": [1, None], "ms": 4},
        {"rank": 5, "label_ranks": [5], "ms": 2},
        {"rank": None, "label_ranks": [None], "ms": 3},
    ])
    assert summary == {
        "n": 3,
        "hit_at_1": 1,
        "hit_at_5": 2,
        "mrr_at_5": 0.4,
        "all_labels_at_5": 1,
        "median_ms": 3,
    }
