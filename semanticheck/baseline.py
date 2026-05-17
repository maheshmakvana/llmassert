"""
Golden baseline recording and regression comparison.

Usage:
    # First run — record the baseline
    record_baseline("my_test", response)

    # Subsequent runs — compare against it
    compare_baseline("my_test", response, threshold=0.85)
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
from datetime import datetime, timezone

_DEFAULT_BASELINE_DIR = ".semanticheck_baselines"
_MAX_BASELINE_STEM_LEN = 120


def _default_baseline_dir() -> str:
    return os.environ.get("SEMANTICHECK_BASELINE_DIR", _DEFAULT_BASELINE_DIR)


def record_baseline(
    name: str,
    response: str,
    baseline_dir: str | None = None,
    overwrite: bool = False,
) -> pathlib.Path:
    """
    Record `response` as the golden baseline for `name`.

    Parameters
    ----------
    name : str
        Unique identifier (e.g. "test_summarizer_concise").
    response : str
        The LLM output to record as the golden reference.
    baseline_dir : str
        Directory to store baseline files. Default: .semanticheck_baselines/
    overwrite : bool
        If True, overwrite existing baseline. Default False.

    Returns
    -------
    pathlib.Path
        Path to the saved baseline file.
    """
    resolved_dir = baseline_dir or _default_baseline_dir()
    path = _baseline_path(name, resolved_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Baseline {name!r} already exists at {path}.\n"
            f"Use overwrite=True or delete the file to re-record."
        )

    data = {
        "name": name,
        "response": response,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "version": 1,
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def compare_baseline(
    name: str,
    response: str,
    threshold: float = 0.82,
    baseline_dir: str | None = None,
    auto_record: bool = False,
) -> float:
    """
    Compare `response` against the recorded golden baseline for `name`.

    Parameters
    ----------
    name : str
        The baseline name (must match a previously recorded baseline).
    response : str
        The current LLM output to compare.
    threshold : float
        Cosine similarity threshold. Default 0.82.
    baseline_dir : str
        Directory where baselines are stored.
    auto_record : bool
        If True and no baseline exists, record this response as the baseline.

    Returns
    -------
    float
        The cosine similarity score.
    """
    resolved_dir = baseline_dir or _default_baseline_dir()
    path = _baseline_path(name, resolved_dir)

    if not path.exists():
        if auto_record:
            record_baseline(name, response, baseline_dir=resolved_dir)
            return 1.0
        raise FileNotFoundError(
            f"No baseline found for {name!r}.\n"
            f"Run record_baseline({name!r}, response) first.\n"
            f"Expected path: {path}"
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    reference = data["response"]

    from semanticheck._embed import embed_text
    from semanticheck.assertions.intent import _cosine_similarity

    score = _cosine_similarity(embed_text(response), embed_text(reference))

    if score < threshold:
        raise AssertionError(
            f"Baseline regression detected for {name!r}.\n"
            f"  Similarity: {score:.3f} (threshold: {threshold})\n"
            f"  Recorded at: {data.get('recorded_at', 'unknown')}\n"
            f"  Current  : {response[:150]!r}\n"
            f"  Baseline : {reference[:150]!r}\n"
            f"  Hint: re-record with overwrite=True if this is intentional."
        )

    return score


def _baseline_path(name: str, baseline_dir: str) -> pathlib.Path:
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)

    if len(safe_name) > _MAX_BASELINE_STEM_LEN:
        digest = hashlib.sha256(safe_name.encode("utf-8")).hexdigest()[:12]
        prefix = safe_name[:80].rstrip("_-")
        safe_name = f"{prefix}-{digest}"

    return pathlib.Path(baseline_dir) / f"{safe_name}.json"
