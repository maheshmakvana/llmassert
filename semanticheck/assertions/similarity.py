"""assert_similar_to: Assert semantic similarity between response and reference."""

from __future__ import annotations


def assert_similar_to(response: str, reference: str, threshold: float = 0.80) -> float:
    """
    Assert that `response` is semantically similar to `reference`.

    Parameters
    ----------
    response : str
        The LLM output to evaluate.
    reference : str
        The reference text to compare against.
    threshold : float
        Cosine similarity threshold (0–1). Default 0.80.

    Returns
    -------
    float
        The cosine similarity score.

    Examples
    --------
    >>> assert_similar_to(response, "The capital of France is Paris.")
    """
    from semanticheck._embed import embed_text
    from semanticheck.assertions.intent import _cosine_similarity

    score = _cosine_similarity(embed_text(response), embed_text(reference))
    if score < threshold:
        raise AssertionError(
            f"Similarity assertion failed.\n"
            f"  Reference        : {reference[:200]!r}\n"
            f"  Cosine similarity: {score:.3f} (threshold: {threshold})\n"
            f"  Response preview : {response[:200]!r}"
        )
    return score
