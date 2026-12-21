import shutil
from pathlib import Path

from rag.config.content_types import load_content_types_config
from rag.ingestion.ids import make_chunk_id
from rag.ingestion.pipeline import IngestionPipeline


def _ingest(project_root: Path):
    config = load_content_types_config(project_root / "config/content_types.yaml")
    return IngestionPipeline(config=config, project_root=project_root).run()


def test_two_checkout_roots_produce_identical_ids(
    project_root: Path,
    tmp_path: Path,
) -> None:
    replica_root = tmp_path / "replica"
    shutil.copytree(project_root / "config", replica_root / "config")
    shutil.copytree(project_root / "data" / "raw", replica_root / "data" / "raw")

    original = _ingest(project_root)
    replica = _ingest(replica_root)

    assert [chunk.id for chunk in original] == [chunk.id for chunk in replica]
    assert all(
        not str(chunk.metadata["source_path"]).startswith("/")
        for chunk in original
    )


def test_content_change_after_character_500_changes_chunk_id() -> None:
    prefix = "a" * 500
    first = make_chunk_id("sec_demo", 0, prefix + " original-tail")
    second = make_chunk_id("sec_demo", 0, prefix + " changed-tail")

    assert first != second
