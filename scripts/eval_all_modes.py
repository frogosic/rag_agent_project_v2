import json
import logging
from pathlib import Path

from scripts.eval_retrieval import main as run_eval


MODES = ["dense", "lexical", "hybrid_rrf", "hybrid_rrf_rerank"]
BASELINE_DIR = Path("data/eval/baselines")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )
    logger = logging.getLogger(__name__)

    summaries: dict[str, dict] = {}
    exit_code = 0

    for mode in MODES:
        results_path = BASELINE_DIR / f"retrieval_eval_{mode}.json"
        logger.info("Evaluating mode=%s", mode)

        import sys

        sys.argv = [
            "eval_retrieval",
            "--mode",
            mode,
            "--results-path",
            str(results_path),
        ]
        mode_exit = run_eval()
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        summaries[mode] = payload["summary"]
        if mode_exit != 0:
            exit_code = mode_exit

    comparison = {
        "modes": summaries,
        "notes": (
            "All modes ran on one corpus snapshot with top_k=5, "
            "branch_depth=15 and fused_depth=15 for hybrid modes."
        ),
    }
    comparison_path = BASELINE_DIR / "retrieval_eval_comparison.json"
    comparison_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote comparison to %s", comparison_path)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
