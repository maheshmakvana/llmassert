# Changelog

## [0.1.0] — 2026-04-06

### Added
- `assert_intent` — semantic intent matching via cosine similarity
- `assert_tone` — tone/style verification (professional, casual, friendly, etc.)
- `assert_no_hallucination` — contradiction detection against known facts
- `assert_similar_to` — semantic similarity between response and reference
- `assert_token_budget` — token count enforcement (tiktoken or word-based)
- `assert_schema` — JSON Schema and Pydantic model validation
- `assert_language` — language detection via Unicode script analysis
- `assert_no_pii` — PII detection (email, SSN, credit card, phone, IBAN, etc.)
- `assert_readability` — Flesch-Kincaid readability scoring
- `assert_sentiment` — sentiment polarity assertion
- `record_baseline` / `compare_baseline` — golden baseline regression testing
- `LocalJudge` — local LLM judge (transformers / llama.cpp / embeddings fallback)
- pytest plugin with `--record-baselines`, `--llm-threshold`, `--skip-llm` flags
- `llm_record` and `llm_threshold` pytest fixtures
- Auto-detecting embedding backend: sentence-transformers → OpenAI → hash fallback
