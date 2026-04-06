"""
semanticheck — pytest-native semantic testing for LLM and generative AI applications.

Drop-in pytest plugin. No servers. No SaaS. No config.
Works with OpenAI, Anthropic, LiteLLM, or any LLM client.
"""

from semanticheck.assertions.intent import assert_intent
from semanticheck.assertions.tone import assert_tone
from semanticheck.assertions.hallucination import assert_no_hallucination
from semanticheck.assertions.budget import assert_token_budget
from semanticheck.assertions.schema import assert_schema
from semanticheck.assertions.similarity import assert_similar_to
from semanticheck.assertions.language import assert_language
from semanticheck.assertions.pii import assert_no_pii, PIIMatch
from semanticheck.assertions.readability import assert_readability
from semanticheck.assertions.sentiment import assert_sentiment
from semanticheck.baseline import record_baseline, compare_baseline
from semanticheck.judge import LocalJudge

__version__ = "0.1.0"
__all__ = [
    "assert_intent",
    "assert_tone",
    "assert_no_hallucination",
    "assert_similar_to",
    "assert_token_budget",
    "assert_schema",
    "assert_language",
    "assert_no_pii",
    "assert_readability",
    "assert_sentiment",
    "PIIMatch",
    "record_baseline",
    "compare_baseline",
    "LocalJudge",
]
