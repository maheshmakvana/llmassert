"""assert_readability: Assert Flesch-Kincaid readability score. Zero dependencies."""

from __future__ import annotations

import re

_PRESETS = {
    "easy":         (70.0, None),
    "standard":     (50.0, None),
    "professional": (None, 30.0),
}


def assert_readability(
    response: str,
    min_score: float | None = None,
    max_score: float | None = None,
    level: str | None = None,
) -> float:
    """
    Assert that `response` meets a Flesch Reading Ease score.

    Scale: 90–100 very easy, 70–90 easy, 60–70 standard, 30–50 difficult, 0–30 very difficult.

    Parameters
    ----------
    response : str
        The LLM output to evaluate.
    min_score : float | None
        Minimum Flesch score required.
    max_score : float | None
        Maximum Flesch score allowed.
    level : str | None
        Shortcut: "easy" (>70), "standard" (>50), "professional" (<30).

    Examples
    --------
    >>> assert_readability(response, min_score=60)
    >>> assert_readability(response, level="easy")
    """
    if level:
        preset = _PRESETS.get(level.lower())
        if preset is None:
            raise ValueError(f"Unknown level: {level!r}. Valid: {list(_PRESETS)}")
        min_score, max_score = preset

    score = _flesch(response)

    if min_score is not None and score < min_score:
        raise AssertionError(
            f"Readability too low.\n  Score: {score:.1f} (required >= {min_score})\n"
            f"  Response preview: {response[:200]!r}"
        )
    if max_score is not None and score > max_score:
        raise AssertionError(
            f"Readability too high.\n  Score: {score:.1f} (required <= {max_score})\n"
            f"  Response preview: {response[:200]!r}"
        )
    return score


def _flesch(text: str) -> float:
    sentences = max(1, len(re.findall(r"[.!?]+", text)))
    words = text.split()
    if not words:
        return 0.0
    syllables = sum(_syllables(w) for w in words)
    return 206.835 - (1.015 * len(words) / sentences) - (84.6 * syllables / len(words))


def _syllables(word: str) -> int:
    word = word.lower().strip(".,!?;:'\"")
    if not word:
        return 1
    count, prev_vowel = 0, False
    for ch in word:
        v = ch in "aeiouy"
        if v and not prev_vowel:
            count += 1
        prev_vowel = v
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)
