"""assert_sentiment: Assert the sentiment polarity of an LLM response."""

from __future__ import annotations

_POSITIVE_WORDS = {
    "good", "great", "excellent", "wonderful", "fantastic", "amazing", "happy",
    "positive", "love", "best", "perfect", "brilliant", "outstanding", "superb",
    "awesome", "helpful", "glad", "pleased", "thank", "thanks", "appreciate",
    "congratulations", "well", "success", "successful", "improved", "better",
}
_NEGATIVE_WORDS = {
    "bad", "terrible", "awful", "horrible", "worst", "hate", "angry", "negative",
    "poor", "fail", "failed", "failure", "wrong", "error", "broken", "useless",
    "disappointed", "disappointing", "problem", "issue", "unfortunately", "sorry",
    "regret", "unhappy", "sad", "difficult", "impossible", "never", "cannot",
}


def assert_sentiment(
    response: str,
    expected: str,
    threshold: float = 0.6,
) -> float:
    """
    Assert that `response` has the expected sentiment polarity.

    Parameters
    ----------
    response : str
        The LLM output to evaluate.
    expected : str
        One of: "positive", "negative", "neutral".
    threshold : float
        Minimum confidence score required. Default 0.6.

    Returns
    -------
    float
        Sentiment score (-1.0 to 1.0, positive = positive sentiment).

    Examples
    --------
    >>> assert_sentiment(response, "positive")
    >>> assert_sentiment(response, "neutral", threshold=0.5)
    """
    if expected not in ("positive", "negative", "neutral"):
        raise ValueError(f"expected must be 'positive', 'negative', or 'neutral', got {expected!r}")

    score = _sentiment_score(response)

    if expected == "positive" and score < threshold:
        raise AssertionError(
            f"Sentiment assertion failed — expected positive.\n"
            f"  Score: {score:.3f} (threshold: {threshold})\n"
            f"  Response preview: {response[:200]!r}"
        )
    elif expected == "negative" and score > -threshold:
        raise AssertionError(
            f"Sentiment assertion failed — expected negative.\n"
            f"  Score: {score:.3f} (threshold: -{threshold})\n"
            f"  Response preview: {response[:200]!r}"
        )
    elif expected == "neutral" and abs(score) > (1 - threshold):
        raise AssertionError(
            f"Sentiment assertion failed — expected neutral.\n"
            f"  Score: {score:.3f} (expected abs score < {1 - threshold:.2f})\n"
            f"  Response preview: {response[:200]!r}"
        )
    return score


def _sentiment_score(text: str) -> float:
    words = set(text.lower().split())
    pos = len(words & _POSITIVE_WORDS)
    neg = len(words & _NEGATIVE_WORDS)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total
