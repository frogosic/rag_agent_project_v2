from rag.retrieval.query_classifier import exact_ticket_source, is_exact_lookup_query


def test_exact_lookup_matches_identifiers_not_ordinary_words() -> None:
    assert is_exact_lookup_query("SUP-1108")
    assert is_exact_lookup_query("POST /auth/refresh")
    assert is_exact_lookup_query("AUTH_REFRESH_TOKEN_TTL")
    assert not is_exact_lookup_query("benefits")
    assert not is_exact_lookup_query("Benefits")
    assert not is_exact_lookup_query("How do refresh tokens work?")


def test_exact_ticket_source_maps_id_queries_to_filenames() -> None:
    assert exact_ticket_source("SUP-1156") == "SUP-1156.txt"
    assert exact_ticket_source("sup-1108") == "SUP-1108.txt"
    assert exact_ticket_source("What happened in SUP-1108?") is None
    assert exact_ticket_source("POST /auth/refresh") is None
