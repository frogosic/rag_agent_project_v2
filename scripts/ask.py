import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from rag.application.errors import (
    GenerationError,
    InvalidCitationError,
    InvalidFiltersError,
    InvalidQueryError,
    RetrievalError,
)
from rag.application.rag_service import RAGService
from rag.application.run_store import RunStore
from rag.retrieval.modes import DEFAULT_RETRIEVAL_MODE, SUPPORTED_RETRIEVAL_MODES


logger = logging.getLogger(__name__)

DEFAULT_RUNS_DIR = Path("data/runs/ask_runs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask a question against the local RAG index."
    )
    parser.add_argument("query", type=str, help="Question to answer.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved chunks to use as context.")
    parser.add_argument(
        "--retrieval-mode",
        choices=sorted(SUPPORTED_RETRIEVAL_MODES),
        default=DEFAULT_RETRIEVAL_MODE,
        help="Retrieval mode to use for context selection.",
    )
    parser.add_argument("--domain", type=str, default=None, help="Optional metadata filter for domain.")
    parser.add_argument("--doc-role", type=str, default=None, help="Optional metadata filter for doc_role.")
    parser.add_argument("--content-type", type=str, default=None, help="Optional metadata filter for content_type.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help="Directory where ask run JSON files should be written.",
    )
    return parser.parse_args()


def build_filters(args: argparse.Namespace) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    if args.domain:
        filters["domain"] = args.domain
    if args.doc_role:
        filters["doc_role"] = args.doc_role
    if args.content_type:
        filters["content_type"] = args.content_type
    return filters


def print_result(result: dict[str, Any]) -> None:
    print(f"status: {result['status']}")
    print(f"run_id: {result['run_id']}")
    print()
    print(result["answer"])
    print()
    print("sources:")
    if not result["retrieved_chunks"]:
        print("- none")
        return

    for chunk in result["retrieved_chunks"]:
        print(
            f"- [{chunk['rank']}] {chunk.get('source')} "
            f"{chunk.get('chunk_id')}"
        )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )

    args = parse_args()
    filters = build_filters(args)

    try:
        rag_service = RAGService()
        result = rag_service.answer(
            query=args.query,
            top_k=args.top_k,
            filters=filters,
            retrieval_mode=args.retrieval_mode,
        )
    except (InvalidQueryError, InvalidFiltersError) as exc:
        logger.error("%s", exc)
        return 2
    except RetrievalError as exc:
        logger.error("%s", exc)
        return 3
    except (GenerationError, InvalidCitationError) as exc:
        logger.error("%s", exc)
        return 4

    run_store = RunStore(runs_dir=args.output_dir)
    output_path = run_store.write_ask_run(result=result)
    print_result(result)
    logger.info("Wrote ask run to %s", output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
