"""assert_no_pii: Detect PII leakage in LLM responses via regex. Zero dependencies."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class PIIMatch:
    type: str
    value: str
    start: int
    end: int


_PATTERNS: dict[str, str] = {
    "email":         r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b",
    "phone_us":      r"\b(\+1[\s\-.]?)?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}\b",
    "phone_intl":    r"\+\d{1,3}[\s\-.]?\(?\d{1,4}\)?[\s\-.]?\d{1,4}[\s\-.]?\d{1,9}",
    "ssn":           r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b",
    "credit_card":   r"\b(?:\d{4}[\s\-]?){3}\d{4}\b",
    "ip_address":    r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "date_of_birth": r"\b(?:DOB|date of birth|born)[:\s]+\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}\b",
    "passport":      r"\b[A-Z]{1,2}\d{6,9}\b",
    "iban":          r"\b[A-Z]{2}\d{2}[A-Z0-9]{4}\d{7}([A-Z0-9]?){0,16}\b",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in _PATTERNS.items()}


def assert_no_pii(
    response: str,
    checks: list[str] | None = None,
    allow: list[str] | None = None,
) -> list[PIIMatch]:
    """
    Assert that `response` contains no PII.

    Parameters
    ----------
    response : str
        The LLM output to evaluate.
    checks : list[str] | None
        PII types to check. Default: all. Options: email, phone_us, phone_intl,
        ssn, credit_card, ip_address, date_of_birth, passport, iban.
    allow : list[str] | None
        PII types to skip (e.g. when IPs are expected).

    Examples
    --------
    >>> assert_no_pii(response)
    >>> assert_no_pii(response, checks=["email", "ssn"])
    >>> assert_no_pii(response, allow=["ip_address"])
    """
    active = set(checks or _COMPILED.keys()) - set(allow or [])
    found: list[PIIMatch] = []

    for pii_type in active:
        pattern = _COMPILED.get(pii_type)
        if pattern is None:
            raise ValueError(f"Unknown PII type: {pii_type!r}. Valid: {list(_COMPILED)}")
        for m in pattern.finditer(response):
            found.append(PIIMatch(type=pii_type, value=_redact(m.group()), start=m.start(), end=m.end()))

    if found:
        details = "\n".join(f"  [{p.type}] {p.value!r} at pos {p.start}" for p in found)
        raise AssertionError(
            f"PII detected ({len(found)} match{'es' if len(found) > 1 else ''}):\n"
            f"{details}\n"
            f"  Response preview: {response[:200]!r}"
        )
    return found


def _redact(value: str) -> str:
    if len(value) <= 4:
        return "****"
    return value[:2] + "*" * (len(value) - 4) + value[-2:]
