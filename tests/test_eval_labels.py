from pathlib import Path

import pytest

from rag.config.content_types import load_content_types_config
from rag.evaluation.labels import UnresolvedLabelError, resolve_evidence_labels
from rag.ingestion.pipeline import IngestionPipeline
from scripts.eval_retrieval import load_eval_cases, validate_case


def _corpus_chunks(project_root: Path) -> list[dict]:
    config = load_content_types_config(project_root / "config/content_types.yaml")
    chunks = IngestionPipeline(config=config, project_root=project_root).run()
    return [
        {"id": chunk.id, "text": chunk.text, "metadata": chunk.metadata}
        for chunk in chunks
    ]


def test_eval_labels_resolve_against_current_corpus(project_root: Path) -> None:
    cases = load_eval_cases(project_root / "data/eval/retrieval_eval.yaml")
    for case in cases:
        validate_case(case)

    resolve_evidence_labels(cases, _corpus_chunks(project_root))


def test_unresolved_labels_stop_evaluation(project_root: Path) -> None:
    cases = [
        {
            "id": "eval_missing",
            "query": "missing",
            "expected": {
                "evidence_any": [
                    {
                        "source": "does_not_exist.md",
                        "text_contains": "nope",
                    }
                ]
            },
        }
    ]

    with pytest.raises(UnresolvedLabelError, match="Unresolved eval labels"):
        resolve_evidence_labels(cases, _corpus_chunks(project_root))
