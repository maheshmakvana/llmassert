"""assert_token_budget: Assert that an LLM response stays within a token budget."""

from __future__ import annotations


def assert_token_budget(response: str, max_tokens: int, model: str = "gpt-3.5-turbo") -> int:
    """
    Assert that `response` uses no more than `max_tokens` tokens.

    Parameters
    ----------
    response : str
        The LLM output to evaluate.
    max_tokens : int
        Maximum allowed tokens.
    model : str
        Tokenizer model hint. Uses tiktoken if available, else word-based estimate.

    Returns
    -------
    int
        Actual token count.

    Examples
    --------
    >>> assert_token_budget(response, max_tokens=150)
    """
    count = _count_tokens(response, model)
    if count > max_tokens:
        raise AssertionError(
            f"Token budget exceeded.\n"
            f"  Max tokens : {max_tokens}\n"
            f"  Actual     : {count}\n"
            f"  Overage    : {count - max_tokens} tokens\n"
            f"  Response preview: {response[:200]!r}"
        )
    return count


def _count_tokens(text: str, model: str) -> int:
    try:
        import tiktoken
        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))
    except (ImportError, KeyError):
        return max(1, int(len(text.split()) / 0.75))
