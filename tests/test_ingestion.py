from collections import Counter
from pathlib import Path

from rag.config.content_types import load_content_types_config
from rag.ingestion.pipeline import IngestionPipeline


def _run_ingestion(project_root: Path):
    config = load_content_types_config(project_root / "config/content_types.yaml")
    pipeline = IngestionPipeline(config=config, project_root=project_root)
    return pipeline.run()


def test_ingestion_produces_deterministic_chunks(project_root: Path) -> None:
    first_run = _run_ingestion(project_root)
    second_run = _run_ingestion(project_root)

    assert len(first_run) == 56
    assert [chunk.id for chunk in first_run] == [chunk.id for chunk in second_run]
    assert [chunk.text for chunk in first_run] == [chunk.text for chunk in second_run]

    counts = Counter(chunk.metadata["content_type"] for chunk in first_run)
    assert counts == {
        "technical": 21,
        "hr_policy": 27,
        "hr_faq": 2,
        "support_ticket": 4,
        "support_runbook": 2,
    }

    chunk_ids = [chunk.id for chunk in first_run]
    assert len(chunk_ids) == len(set(chunk_ids))
    assert all(chunk.text.strip() for chunk in first_run)
    assert all(chunk.metadata.get("source") for chunk in first_run)
    assert all(
        str(chunk.metadata.get("source_path", "")).startswith("data/raw/")
        for chunk in first_run
    )
