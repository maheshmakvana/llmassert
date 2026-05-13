"""
pytest plugin for semanticheck.

Auto-registered via entry_points in pyproject.toml.
Provides fixtures and marks for LLM tests.
"""

from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "llm: mark test as an LLM semantic test (may call embedding APIs)")
    config.addinivalue_line("markers", "llm_slow: mark test as slow — uses local judge model inference")


def pytest_addoption(parser):
    group = parser.getgroup("semanticheck")
    group.addoption("--record-baselines", action="store_true", default=False,
                    help="Record (or overwrite) golden baselines for all LLM tests.")
    group.addoption("--llm-threshold", type=float, default=None,
                    help="Override default similarity threshold for all assertions.")
    group.addoption("--skip-llm", action="store_true", default=False,
                    help="Skip all tests marked with @pytest.mark.llm.")
    group.addoption(
        "--baseline-dir",
        action="store",
        default=None,
        help="Directory to store/load semanticheck baselines. Overrides SEMANTICHECK_BASELINE_DIR.",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--skip-llm"):
        skip_llm = pytest.mark.skip(reason="--skip-llm flag set")
        for item in items:
            if "llm" in item.keywords:
                item.add_marker(skip_llm)


@pytest.fixture
def llm_record(request):
    """Returns True if --record-baselines flag is set."""
    return request.config.getoption("--record-baselines", default=False)


@pytest.fixture
def llm_threshold(request):
    """Returns the global threshold override (or None)."""
    return request.config.getoption("--llm-threshold", default=None)


@pytest.fixture
def llm_baseline_dir(request) -> pathlib.Path:
    """
    Resolved baseline directory.

    Precedence:
      1) pytest --baseline-dir
      2) SEMANTICHECK_BASELINE_DIR env var
      3) default: .semanticheck_baselines/

    Relative paths are resolved against pytest's rootpath for stability.
    """
    cli_value = request.config.getoption("--baseline-dir", default=None)
    value = cli_value or os.environ.get("SEMANTICHECK_BASELINE_DIR") or ".semanticheck_baselines"

    path = pathlib.Path(value)
    if not path.is_absolute():
        rootpath = pathlib.Path(str(request.config.rootpath))
        path = rootpath / path

    return path


@pytest.fixture
def llm_baseline_name(request) -> str:
    """
    Default baseline name for the current test node.

    Uses pytest's nodeid (includes parametrization) so baselines are unique.
    """
    return request.node.nodeid


@dataclass(frozen=True)
class _LLMBaselineHelper:
    baseline_dir: pathlib.Path
    default_name: str
    record_mode: bool
    threshold_override: float | None

    def _resolve_name(self, name: str | None) -> str:
        return name or self.default_name

    def _resolve_threshold(self, threshold: float | None) -> float:
        if threshold is not None:
            return float(threshold)
        if self.threshold_override is not None:
            return float(self.threshold_override)
        return 0.82

    def record(
        self,
        response: str,
        *,
        name: str | None = None,
        overwrite: bool = False,
    ) -> pathlib.Path:
        from semanticheck.baseline import record_baseline

        resolved_name = self._resolve_name(name)
        return record_baseline(
            resolved_name,
            response,
            baseline_dir=str(self.baseline_dir),
            overwrite=overwrite,
        )

    def compare(
        self,
        response: str,
        *,
        name: str | None = None,
        threshold: float | None = None,
        auto_record: bool = False,
    ) -> float:
        from semanticheck.baseline import compare_baseline

        resolved_name = self._resolve_name(name)
        resolved_threshold = self._resolve_threshold(threshold)
        return compare_baseline(
            resolved_name,
            response,
            threshold=resolved_threshold,
            baseline_dir=str(self.baseline_dir),
            auto_record=auto_record,
        )

    def check(
        self,
        response: str,
        *,
        name: str | None = None,
        threshold: float | None = None,
    ) -> float:
        """
        Record (overwrite) if --record-baselines is set, otherwise compare+assert.
        """
        resolved_name = self._resolve_name(name)
        if self.record_mode:
            self.record(response, name=resolved_name, overwrite=True)
            return 1.0
        return self.compare(response, name=resolved_name, threshold=threshold)


@pytest.fixture
def llm_baseline(
    llm_baseline_dir,
    llm_baseline_name,
    llm_record,
    llm_threshold,
) -> _LLMBaselineHelper:
    """
    Convenience helper for baseline regression tests.

    Typical usage:
        score = llm_baseline.check(response)
    """
    return _LLMBaselineHelper(
        baseline_dir=llm_baseline_dir,
        default_name=llm_baseline_name,
        record_mode=bool(llm_record),
        threshold_override=llm_threshold,
    )
