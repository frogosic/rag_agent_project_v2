import re


_TICKET_PATTERN = re.compile(r"^SUP-\d+$", re.IGNORECASE)
_ENDPOINT_PATTERN = re.compile(
    r"^(GET|POST|PUT|PATCH|DELETE)\s+/[A-Za-z0-9_./:-]+$",
    re.IGNORECASE,
)
_ENV_VAR_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")


def is_exact_lookup_query(query: str) -> bool:
    """Return True for ticket IDs, HTTP endpoints, and env-var identifiers."""
    stripped = query.strip()

    if not stripped:
        return False

    return bool(
        _TICKET_PATTERN.fullmatch(stripped)
        or _ENDPOINT_PATTERN.fullmatch(stripped)
        or _ENV_VAR_PATTERN.fullmatch(stripped)
    )


def exact_ticket_source(query: str) -> str | None:
    """Return the ticket filename when the query is only a ticket ID."""
    stripped = query.strip()
    if not stripped or not _TICKET_PATTERN.fullmatch(stripped):
        return None
    return f"{stripped.upper()}.txt"
