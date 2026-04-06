"""
semanticheck test suite — uses the hash-based fallback embedder (no external deps).
Set SEMANTICHECK_EMBED_BACKEND=fallback to avoid needing sentence-transformers in CI.
"""

import os
import pytest

os.environ.setdefault("SEMANTICHECK_EMBED_BACKEND", "fallback")

from semanticheck.assertions.budget import assert_token_budget
from semanticheck.assertions.pii import assert_no_pii, PIIMatch
from semanticheck.assertions.readability import assert_readability
from semanticheck.assertions.sentiment import assert_sentiment
from semanticheck.assertions.language import assert_language
from semanticheck.assertions.schema import assert_schema


# ── Token budget ─────────────────────────────────────────────────────────────

def test_token_budget_passes():
    assert_token_budget("Hello world", max_tokens=100)


def test_token_budget_fails():
    with pytest.raises(AssertionError, match="Token budget exceeded"):
        assert_token_budget("word " * 200, max_tokens=10)


# ── PII detection ─────────────────────────────────────────────────────────────

def test_no_pii_clean():
    result = assert_no_pii("The weather is nice today.")
    assert result == []


def test_no_pii_detects_email():
    with pytest.raises(AssertionError, match="PII detected"):
        assert_no_pii("Contact us at user@example.com for help.")


def test_no_pii_detects_ssn():
    with pytest.raises(AssertionError, match="PII detected"):
        assert_no_pii("My SSN is 123-45-6789.")


def test_no_pii_allow():
    # IP addresses explicitly allowed — should not raise
    assert_no_pii("Server at 192.168.1.1", allow=["ip_address"])


# ── Readability ───────────────────────────────────────────────────────────────

def test_readability_returns_float():
    score = assert_readability("The cat sat on the mat.", min_score=0)
    assert isinstance(score, float)


def test_readability_level_easy():
    simple = "The cat sat. It was hot. I ran fast."
    assert_readability(simple, level="easy")


def test_readability_fails_min():
    complex_text = (
        "The epistemological ramifications of contemporary hermeneutics "
        "necessitate a comprehensive re-evaluation of phenomenological constructs."
    )
    with pytest.raises(AssertionError, match="Readability too low"):
        assert_readability(complex_text, min_score=80)


# ── Sentiment ─────────────────────────────────────────────────────────────────

def test_sentiment_positive():
    assert_sentiment("This is great, I love it! Excellent work.", "positive")


def test_sentiment_negative():
    assert_sentiment("This is terrible, awful and broken.", "negative")


def test_sentiment_neutral():
    assert_sentiment("The file was saved.", "neutral")


def test_sentiment_invalid():
    with pytest.raises(ValueError, match="expected must be"):
        assert_sentiment("hello", "mixed")


# ── Language detection ────────────────────────────────────────────────────────

def test_language_english():
    assert_language("The quick brown fox jumps over the lazy dog.", "english")


def test_language_mismatch():
    with pytest.raises(AssertionError, match="Language assertion failed"):
        assert_language("hello world", "chinese")


def test_language_unknown():
    with pytest.raises(ValueError, match="Unknown language"):
        assert_language("hello", "klingon")


# ── Schema validation ─────────────────────────────────────────────────────────

def test_schema_valid_json():
    result = assert_schema('{"name": "Alice", "age": 30}', {"type": "object", "required": ["name"]})
    assert result["name"] == "Alice"


def test_schema_invalid_json():
    with pytest.raises(AssertionError, match="not valid JSON"):
        assert_schema("not json at all", {"type": "object"})


def test_schema_missing_required():
    with pytest.raises(AssertionError, match="Missing required field"):
        assert_schema('{"age": 30}', {"type": "object", "required": ["name"]})
