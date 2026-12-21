import pytest

from rag.retrieval.rrf import reciprocal_rank_fusion


def _hit(chunk_id: str, mode: str, score: float) -> dict:
    return {
        "score": score,
        "retrieval_mode": mode,
        "payload": {"chunk_id": chunk_id, "text": chunk_id},
    }


def test_rrf_prefers_chunks_ranked_high_in_both_lists() -> None:
    dense = [
        _hit("shared", "dense", 0.91),
        _hit("dense_only", "dense", 0.80),
    ]
    lexical = [
        _hit("lexical_only", "lexical_sqlite", 12.0),
        _hit("shared", "lexical_sqlite", 8.0),
    ]

    fused = reciprocal_rank_fusion(
        [dense, lexical],
        k=60,
        limit=3,
        weights=[1.0, 0.6],
    )

    assert [result["payload"]["chunk_id"] for result in fused] == [
        "shared",
        "dense_only",
        "lexical_only",
    ]
    assert fused[0]["retrieval_mode"] == "hybrid_rrf"
    assert fused[0]["source_modes"] == ["dense", "lexical_sqlite"]
    assert fused[0]["score"] == pytest.approx((1.0 / 61) + (0.6 / 62))


def test_rrf_skips_hits_without_chunk_id_and_honors_limit() -> None:
    fused = reciprocal_rank_fusion(
        [
            [
                {"score": 0.9, "retrieval_mode": "dense", "payload": {}},
                _hit("keep", "dense", 0.8),
                _hit("drop", "dense", 0.7),
            ]
        ],
        limit=1,
    )

    assert [result["payload"]["chunk_id"] for result in fused] == ["keep"]


def test_rrf_requires_matching_weights() -> None:
    with pytest.raises(ValueError, match="weights must have the same length"):
        reciprocal_rank_fusion(
            [[_hit("a", "dense", 0.5)]],
            weights=[1.0, 0.6],
        )
