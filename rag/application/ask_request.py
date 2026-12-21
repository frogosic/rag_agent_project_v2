from typing import Any

from rag.application.errors import InvalidFiltersError, InvalidQueryError
from rag.retrieval.modes import DEFAULT_RETRIEVAL_MODE, SUPPORTED_RETRIEVAL_MODES


ALLOWED_FILTER_KEYS = {
    "domain",
    "doc_role",
    "content_type",
    "source",
    "source_path",
}
MIN_TOP_K = 1
MAX_TOP_K = 20
MAX_QUERY_LENGTH = 2000


def normalize_query(query: str) -> str:
    normalized = query.strip()
    if not normalized:
        raise InvalidQueryError("Query must not be blank.")
    if len(normalized) > MAX_QUERY_LENGTH:
        raise InvalidQueryError(
            f"Query must be at most {MAX_QUERY_LENGTH} characters."
        )
    return normalized


def normalize_top_k(top_k: int) -> int:
    if top_k < MIN_TOP_K or top_k > MAX_TOP_K:
        raise InvalidQueryError(
            f"top_k must be between {MIN_TOP_K} and {MAX_TOP_K}."
        )
    return top_k


def normalize_filters(filters: dict[str, Any] | None) -> dict[str, Any]:
    normalized = dict(filters or {})
    invalid_keys = set(normalized) - ALLOWED_FILTER_KEYS
    if invalid_keys:
        allowed_keys = ", ".join(sorted(ALLOWED_FILTER_KEYS))
        invalid_keys_text = ", ".join(sorted(invalid_keys))
        raise InvalidFiltersError(
            f"Unsupported filter field(s): {invalid_keys_text}. "
            f"Allowed fields: {allowed_keys}."
        )

    invalid_value_keys = [
        key for key, value in normalized.items() if not isinstance(value, str)
    ]
    if invalid_value_keys:
        invalid_values_text = ", ".join(sorted(invalid_value_keys))
        raise InvalidFiltersError(
            f"Unsupported filter value type for field(s): {invalid_values_text}. "
            "Only string filter values are currently supported."
        )
    return normalized


def normalize_retrieval_mode(retrieval_mode: str) -> str:
    if retrieval_mode not in SUPPORTED_RETRIEVAL_MODES:
        raise InvalidQueryError(
            "retrieval_mode must be one of: "
            + ", ".join(sorted(SUPPORTED_RETRIEVAL_MODES))
        )
    return retrieval_mode or DEFAULT_RETRIEVAL_MODE
