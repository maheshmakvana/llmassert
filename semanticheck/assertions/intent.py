"""assert_intent: Check that an LLM response addresses the expected intent."""

from __future__ import annotations

from semanticheck._embed import embed_text


def assert_intent(
    response: str,
    expected_intent: str,
    threshold: float = 0.72,
    model: str | None = None,
) -> None:
    """
    Assert that `response` semantically matches `expected_intent`.

    Parameters
    ----------
    response : str
        The LLM output to evaluate.
    expected_intent : str
        Plain-English description of what the response should convey.
    threshold : float
        Cosine similarity threshold (0–1). Default 0.72.

    Raises
    ------
    AssertionError
        If cosine similarity is below `threshold`.

    Examples
    --------
    >>> assert_intent(response, "a polite refusal")
    >>> assert_intent(response, "Python code that reads a CSV", threshold=0.80)
    """
    similarity = _cosine_similarity(embed_text(response), embed_text(expected_intent))
    if similarity < threshold:
        raise AssertionError(
            f"Intent assertion failed.\n"
            f"  Expected intent  : {expected_intent!r}\n"
            f"  Cosine similarity: {similarity:.3f} (threshold: {threshold})\n"
            f"  Response preview : {response[:200]!r}"
        )


def _cosine_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x**2 for x in a) ** 0.5
    mag_b = sum(x**2 for x in b) ** 0.5
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)
