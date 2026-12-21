from typing import Any


class UnresolvedLabelError(ValueError):
    """Raised when an eval evidence label does not match the current corpus."""


def evidence_matches_payload(evidence: dict[str, Any], payload: dict[str, Any]) -> bool:
    """Return whether one retrieved payload satisfies an evidence label."""
    source = evidence.get("source")
    if source and payload.get("source") != source:
        return False

    heading = evidence.get("heading")
    if heading:
        payload_heading = payload.get("section_heading")
        text = payload.get("text") or ""
        if payload_heading != heading and heading not in text:
            return False

    question = evidence.get("question")
    if question:
        text = payload.get("text") or ""
        payload_heading = payload.get("section_heading")
        if payload_heading != question and question not in text:
            return False

    text_contains = evidence.get("text_contains")
    if text_contains and text_contains not in (payload.get("text") or ""):
        return False

    return bool(source or heading or question or text_contains)


def result_matches_evidence(
    result: dict[str, Any],
    evidence_labels: list[dict[str, Any]],
) -> bool:
    payload = result.get("payload") or {}
    return any(evidence_matches_payload(label, payload) for label in evidence_labels)


def find_evidence_rank(
    results: list[dict[str, Any]],
    evidence_labels: list[dict[str, Any]],
) -> int | None:
    for index, result in enumerate(results, start=1):
        if result_matches_evidence(result, evidence_labels):
            return index
    return None


def chunk_to_payload(chunk: dict[str, Any]) -> dict[str, Any]:
    metadata = chunk.get("metadata") or {}
    return {
        "source": chunk.get("source") or metadata.get("source"),
        "source_path": chunk.get("source_path") or metadata.get("source_path"),
        "section_heading": chunk.get("section_heading") or metadata.get("section_heading"),
        "text": chunk.get("text") or "",
        "chunk_id": chunk.get("chunk_id") or chunk.get("id"),
    }


def resolve_evidence_labels(
    cases: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
) -> None:
    """Stop evaluation when any evidence label cannot be resolved."""
    payloads = [chunk_to_payload(chunk) for chunk in chunks]
    unresolved: list[str] = []

    for case in cases:
        labels = (case.get("expected") or {}).get("evidence_any") or []
        for label in labels:
            if not any(evidence_matches_payload(label, payload) for payload in payloads):
                unresolved.append(f"{case['id']}: {label}")

    if unresolved:
        raise UnresolvedLabelError(
            "Unresolved eval labels: " + "; ".join(unresolved)
        )
