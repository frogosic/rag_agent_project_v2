import pytest

from rag.application.ask_request import normalize_query, normalize_top_k
from rag.application.errors import InvalidQueryError


def test_normalize_query_rejects_whitespace() -> None:
    with pytest.raises(InvalidQueryError, match="blank"):
        normalize_query("   ")


def test_normalize_top_k_rejects_out_of_range() -> None:
    with pytest.raises(InvalidQueryError, match="top_k"):
        normalize_top_k(0)
