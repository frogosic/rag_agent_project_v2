import argparse
import logging
from pathlib import Path

from rag.indexing.build_manifest import (
    DEFAULT_MANIFEST_PATH,
    compute_build_id,
    load_chunks_jsonl,
    write_build_manifest,
)
from rag.stores.sqlite_lexical_store import SQLiteLexicalStore

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build SQLite FTS lexical index from chunks."
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=Path("data/processed/chunks.jsonl"),
        help="Path to processed chunks JSONL file.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("data/indexes/lexical.sqlite"),
        help="Path to SQLite lexical index database.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )

    args = parse_args()
    project_root = Path.cwd().resolve()
    config_text = (project_root / "config/content_types.yaml").read_text(encoding="utf-8")
    chunks = load_chunks_jsonl(args.chunks_path)
    build_id = compute_build_id(chunks, config_text, DEFAULT_EMBEDDING_MODEL)

    logger.info("Building SQLite lexical index")
    logger.info("chunks_path: %s", args.chunks_path)
    logger.info("db_path: %s", args.db_path)
    logger.info("build_id: %s", build_id)

    store = SQLiteLexicalStore(db_path=args.db_path)
    store.rebuild_from_chunks(chunks_path=args.chunks_path, build_id=build_id)
    write_build_manifest(
        path=DEFAULT_MANIFEST_PATH,
        build_id=build_id,
        chunk_ids=[chunk["id"] for chunk in chunks],
        embedding_model=DEFAULT_EMBEDDING_MODEL,
    )

    logger.info("SQLite lexical index build complete")


if __name__ == "__main__":
    main()
