from pathlib import Path

from rag.config.content_types import load_content_types_config


def test_load_content_types_config(project_root: Path) -> None:
    config = load_content_types_config(project_root / "config/content_types.yaml")

    assert set(config.content_types) == {
        "technical",
        "hr_policy",
        "hr_faq",
        "support_ticket",
        "support_runbook",
    }

    technical = config.content_types["technical"]
    assert technical.reader == "text"
    assert technical.sectioner == "markdown"
    assert technical.chunker == "section_window"
    assert technical.source_dir == Path("data/raw/technical")
