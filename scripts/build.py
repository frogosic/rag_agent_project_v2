import logging
import subprocess
import sys


STEPS = [
    [sys.executable, "-m", "scripts.check_config"],
    [sys.executable, "-m", "scripts.ingest"],
    [sys.executable, "-m", "scripts.embed_chunks"],
    [sys.executable, "-m", "scripts.index_qdrant"],
    [sys.executable, "-m", "scripts.index_lexical"],
]


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )
    logger = logging.getLogger(__name__)

    for step in STEPS:
        logger.info("Running %s", " ".join(step[1:]))
        completed = subprocess.run(step, check=False)
        if completed.returncode != 0:
            logger.error("Build step failed: %s", " ".join(step[1:]))
            return completed.returncode

    logger.info("Build completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
