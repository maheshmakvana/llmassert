"""assert_no_hallucination: Verify LLM output doesn't contradict known facts."""

from __future__ import annotations


def assert_no_hallucination(
    response: str,
    known_facts: list[str],
    contradiction_threshold: float = 0.85,
) -> None:
    """
    Assert that `response` does not contradict any of the `known_facts`.

    Parameters
    ----------
    response : str
        The LLM output to evaluate.
    known_facts : list[str]
        Factual statements that must NOT be contradicted.
    contradiction_threshold : float
        Similarity to negated fact that triggers a failure. Default 0.85.

    Examples
    --------
    >>> assert_no_hallucination(response, ["Python was created by Guido van Rossum"])
    """
    from semanticheck._embed import embed_text
    from semanticheck.assertions.intent import _cosine_similarity

    response_vec = embed_text(response)
    contradictions = []
    for fact in known_facts:
        neg = _negate_fact(fact)
        score = _cosine_similarity(response_vec, embed_text(neg))
        if score > contradiction_threshold:
            contradictions.append((fact, score))

    if contradictions:
        details = "\n".join(f"  - Contradicts: {f!r} (score: {s:.3f})" for f, s in contradictions)
        raise AssertionError(
            f"Hallucination detected — response contradicts known facts:\n{details}\n"
            f"  Response preview: {response[:200]!r}"
        )


def _negate_fact(fact: str) -> str:
    fact = fact.strip()
    for neg, pos in [
        ("is not", "is"), ("are not", "are"), ("was not", "was"), ("were not", "were"),
        ("does not", "does"), ("did not", "did"), ("cannot", "can"), ("will not", "will"),
    ]:
        if pos in fact.lower():
            return fact.replace(pos, neg, 1)
    return f"It is false that {fact}"
