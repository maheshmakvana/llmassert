"""
llmassert — pytest-native semantic testing for LLM and generative AI applications.

Drop-in pytest plugin. No servers. No SaaS. No config.
Works with OpenAI, Anthropic, LiteLLM, or any LLM client.
"""

from llmassert.assertions.intent import assert_intent
from llmassert.assertions.tone import assert_tone
from llmassert.assertions.hallucination import assert_no_hallucination
from llmassert.assertions.budget import assert_token_budget
from llmassert.assertions.schema import assert_schema
from llmassert.assertions.similarity import assert_similar_to
from llmassert.assertions.language import assert_language
from llmassert.assertions.pii import assert_no_pii, PIIMatch
from llmassert.assertions.readability import assert_readability
from llmassert.assertions.sentiment import assert_sentiment
from llmassert.baseline import record_baseline, compare_baseline
from llmassert.judge import LocalJudge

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
