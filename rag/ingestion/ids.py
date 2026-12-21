import hashlib
import re
from pathlib import Path


CHUNKING_VERSION = "ids-v5-policy-titles"


def stable_hash(value: str, length: int = 12) -> str:
    """Create a short deterministic hash from a string."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def content_revision(text: str) -> str:
    """Return a full-content digest for a document, section, or chunk."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_source_key(source_path: Path, project_root: Path) -> str:
    """Return a corpus-relative POSIX path for identity, filters, and traces."""
    resolved_path = source_path.resolve()
    resolved_root = project_root.resolve()

    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"Source path {resolved_path} is outside project root {resolved_root}."
        ) from exc


def slugify(value: str | None, fallback: str = "untitled") -> str:
    """Create a readable ID-safe slug."""
    if not value:
        return fallback

    slug = value.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    slug = slug.strip("-")

    return slug or fallback


def make_document_id(content_type: str, source_key: str) -> str:
    """Create a stable document ID from content type and corpus-relative path."""
    source_name = Path(source_key).stem
    path_hash = stable_hash(source_key)

    return f"doc_{content_type}_{source_name}_{path_hash}"


def make_section_id(
    document_id: str,
    ordinal: int,
    heading: str | None,
    text: str,
) -> str:
    """Create a stable section ID from the full section text."""
    heading_slug = slugify(heading, fallback="section")
    content_hash = stable_hash(text)

    return f"sec_{document_id}_{ordinal:04d}_{heading_slug}_{content_hash}"


def make_chunk_id(
    section_id: str,
    ordinal: int,
    text: str,
) -> str:
    """Create a stable chunk ID from the full chunk text."""
    content_hash = stable_hash(text)

    return f"chk_{section_id}_{ordinal:04d}_{content_hash}"
