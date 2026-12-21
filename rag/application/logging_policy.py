import os


def log_query_text_enabled() -> bool:
    return os.getenv("RAG_LOG_QUERY_TEXT", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def summarize_query(query: str) -> str:
    if log_query_text_enabled():
        return query
    return f"<query length={len(query)}>"
