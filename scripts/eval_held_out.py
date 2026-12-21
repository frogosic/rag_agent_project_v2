"""Measure held-out retrieval without generating answers or grading refusals."""

import json
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

from rag.evaluation.labels import find_evidence_rank, resolve_evidence_labels
from rag.indexing.build_manifest import assert_index_builds_match, compute_build_id
from rag.indexing.embedding_service import EmbeddingService
from rag.retrieval.reranker_config import DEFAULT_RERANKER_MODEL_NAME
from rag.retrieval.retriever import RetrieveRequest, Retriever
from scripts.eval_all_modes import MODES
from scripts.eval_retrieval import load_corpus_chunks, load_eval_cases, validate_case


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranks = [row["rank"] for row in rows]
    return {
        "n": len(rows),
        "hit_at_1": ranks.count(1),
        "hit_at_5": sum(rank is not None for rank in ranks),
        "mrr_at_5": round(sum(1 / rank for rank in ranks if rank) / len(rows), 4),
        "all_labels_at_5": sum(None not in row["label_ranks"] for row in rows),
        "median_ms": round(median(row["ms"] for row in rows), 2),
    }


def main() -> None:
    cases = load_eval_cases(Path("data/eval/held_out.yaml"))
    answerable = [case for case in cases if case["answerable"]]
    for case in answerable:
        validate_case(case)
    chunks = load_corpus_chunks(Path.cwd())
    resolve_evidence_labels(answerable, chunks)
    embedding = EmbeddingService()
    retriever = Retriever(embedding_service=embedding)
    build = compute_build_id(
        chunks,
        Path("config/content_types.yaml").read_text(encoding="utf-8"),
        embedding.model_name,
    )
    ids = [chunk["id"] for chunk in chunks]
    modes = {}
    for mode in MODES:
        for store in (retriever.qdrant_store, retriever.lexical_store):
            assert_index_builds_match(build, store.read_build_id(), ids, store.list_indexed_chunk_ids())
        # Warm up with a development query, including the semantic rerank path.
        retriever.retrieve(RetrieveRequest(query="How do refresh tokens work?", mode=mode))
        rows = []
        for case in cases:
            request = RetrieveRequest(query=case["query"], mode=mode, top_k=5)
            start = perf_counter()
            hits, debug = retriever.retrieve(request)
            elapsed = (perf_counter() - start) * 1000
            row: dict[str, Any] = {
                "id": case["id"], "category": case["category"],
                "ms": round(elapsed, 3), "diagnostics": debug,
                "chunk_ids": [hit["payload"]["chunk_id"] for hit in hits],
            }
            if case["answerable"]:
                labels = case["expected"]["evidence_any"]
                row["rank"] = find_evidence_rank(hits, labels)
                row["label_ranks"] = [find_evidence_rank(hits, [label]) for label in labels]
            rows.append(row)

        scored = [row for row in rows if "rank" in row]
        summary = {"overall": summarize(scored)}
        for category in ("technical", "hr", "support"):
            summary[category] = summarize([r for r in scored if r["category"] == category])
        unsupported = [row for row in rows if "rank" not in row]
        modes[mode] = {"summary": summary, "results": rows}
        print(mode, summary)
        print("Unsupported with hits:", sum(bool(r["chunk_ids"]) for r in unsupported), "/", len(unsupported))
        print("Misses:", [r["id"] for r in scored if r["rank"] is None])
        print("Multi-label:", [(r["id"], r["label_ranks"]) for r in scored if len(r["label_ranks"]) > 1])

    output = Path("data/eval/results/held_out_retrieval.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "build_id": build,
        "embedding_model": embedding.model_name,
        "reranker": DEFAULT_RERANKER_MODEL_NAME,
        "modes": modes,
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(build, output)


if __name__ == "__main__":
    main()
