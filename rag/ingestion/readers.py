import logging
from pathlib import Path

from rag.config.content_types import ContentTypeConfig
from rag.domain.documents import Document
from rag.ingestion.ids import (
    canonical_source_key,
    content_revision,
    make_document_id,
)

logger = logging.getLogger(__name__)


class TextReader:
    """Reads a text-based source file into a Document.

    This reader handles plain text-like formats:
    - .txt
    - .md
    - .policy

    It does not section or chunk the document.
    """

    def read(
        self,
        source_path: Path,
        config_name: str,
        config: ContentTypeConfig,
        project_root: Path,
    ) -> Document:
        """Read the source file and create a Document."""
        absolute_path = source_path.resolve()
        logger.debug("Reading source file: %s", absolute_path)

        text = absolute_path.read_text(encoding="utf-8").strip()
        source_key = canonical_source_key(absolute_path, project_root)
        revision = content_revision(text)

        document_id = make_document_id(
            content_type=config_name,
            source_key=source_key,
        )

        metadata = dict(config.metadata)
        metadata.update(
            {
                "source": absolute_path.name,
                "source_path": source_key,
                "source_key": source_key,
                "content_revision": revision,
                "doc_format": absolute_path.suffix.lstrip("."),
            }
        )

        return Document(
            id=document_id,
            source_path=source_key,
            content_type=config_name,
            title=absolute_path.stem,
            text=text,
            metadata=metadata,
        )


def get_reader(reader_name: str) -> TextReader:
    """Factory function to get the appropriate reader based on the name."""
    if reader_name == "text":
        return TextReader()

    raise ValueError(f"Unknown reader: {reader_name}")
