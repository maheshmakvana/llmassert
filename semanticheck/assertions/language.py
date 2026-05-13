"""assert_language: Assert that an LLM response is in the expected language."""

from __future__ import annotations

import re

_LANG_PATTERNS: dict[str, list[str]] = {
    "english":    [r"[a-zA-Z]"],
    "spanish":    [r"[a-záéíóúüñ¿¡]"],
    "french":     [r"[a-zàâçéèêëîïôùûüÿœæ]"],
    "german":     [r"[a-zäöüß]"],
    "portuguese": [r"[a-záàâãéêíóôõúç]"],
    "italian":    [r"[a-zàèéìîòóùú]"],
    "dutch":      [r"[a-záéëïóöüij]"],
    "chinese":    [r"[\u4e00-\u9fff]"],
    "japanese":   [r"[\u3040-\u30ff\u4e00-\u9fff]"],
    "korean":     [r"[\uac00-\ud7af\u1100-\u11ff]"],
    "arabic":     [r"[\u0600-\u06ff]"],
    "russian":    [r"[\u0400-\u04ff]"],
    "hindi":      [r"[\u0900-\u097f]"],
}


def assert_language(response: str, expected_language: str, threshold: float = 0.5) -> None:
    """
    Assert that `response` is written in the expected language.

    Parameters
    ----------
    response : str
        The LLM output to evaluate.
    expected_language : str
        Language name (case-insensitive). E.g. "english", "french", "chinese".
    threshold : float
        Minimum fraction of characters matching the language script. Default 0.5.

    Examples
    --------
    >>> assert_language(response, "english")
    >>> assert_language(response, "french", threshold=0.4)
    """
    lang = expected_language.lower()
    patterns = _LANG_PATTERNS.get(lang)
    if patterns is None:
        raise ValueError(f"Unknown language: {expected_language!r}. Supported: {list(_LANG_PATTERNS)}")

    text = response.strip()
    if not text:
        raise AssertionError("Language assertion failed — response is empty.")

    matched = sum(1 for ch in text if any(re.match(p, ch, re.IGNORECASE) for p in patterns))
    ratio = matched / len(text)

    if ratio < threshold:
        raise AssertionError(
            f"Language assertion failed.\n"
            f"  Expected language: {expected_language!r}\n"
            f"  Match ratio      : {ratio:.2%} (threshold: {threshold:.0%})\n"
            f"  Response preview : {response[:200]!r}"
        )
