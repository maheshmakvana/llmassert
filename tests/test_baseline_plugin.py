import os

import pytest

pytest_plugins = ["pytester"]


def test_baseline_path_hashing_long_names():
    from semanticheck.baseline import _baseline_path

    name = "a" * 500
    path = _baseline_path(name, ".semanticheck_baselines")
    assert path.name.endswith(".json")
    assert len(path.stem) <= 120


def test_baseline_dir_is_lazy_env(tmp_path, monkeypatch):
    from semanticheck.baseline import record_baseline

    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"

    monkeypatch.setenv("SEMANTICHECK_BASELINE_DIR", str(d1))
    p1 = record_baseline("lazy_env_test", "hello", overwrite=True)
    assert p1.parent == d1

    monkeypatch.setenv("SEMANTICHECK_BASELINE_DIR", str(d2))
    p2 = record_baseline("lazy_env_test_2", "hello", overwrite=True)
    assert p2.parent == d2


def test_llm_baseline_dir_cli_overrides_env(pytester: pytest.Pytester):
    pytester.makepyfile(
        """
        import os
        from pathlib import Path

        def test_dir(llm_baseline_dir):
            assert llm_baseline_dir.is_absolute()
            Path(llm_baseline_dir).mkdir(parents=True, exist_ok=True)
        """
    )

    env_dir = pytester.path / "env_baselines"
    cli_dir = pytester.path / "cli_baselines"
    os.environ["SEMANTICHECK_BASELINE_DIR"] = str(env_dir)

    result = pytester.runpytest("-p", "semanticheck.plugin", "--baseline-dir", str(cli_dir))
    result.assert_outcomes(passed=1)


def test_llm_baseline_helper_records_and_compares(pytester: pytest.Pytester):
    pytester.makepyfile(
        """
        import json
        from pathlib import Path
        import pytest

        @pytest.mark.llm
        def test_record_then_compare(llm_baseline, llm_baseline_dir):
            # In record mode, check() overwrites/records without failing.
            llm_baseline.check("hello world")
            # Ensure a baseline file exists under the selected dir.
            files = list(Path(llm_baseline_dir).glob("*.json"))
            assert len(files) == 1
            data = json.loads(files[0].read_text(encoding="utf-8"))
            assert data["response"] == "hello world"
        """
    )

    baseline_dir = pytester.path / "baselines"

    # First run: record.
    result1 = pytester.runpytest(
        "-p",
        "semanticheck.plugin",
        "--baseline-dir",
        str(baseline_dir),
        "--record-baselines",
    )
    result1.assert_outcomes(passed=1)

    # Second run: compare (should pass with identical output).
    result2 = pytester.runpytest("-p", "semanticheck.plugin", "--baseline-dir", str(baseline_dir))
    result2.assert_outcomes(passed=1)


def test_llm_baseline_helper_detects_regression(pytester: pytest.Pytester):
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.llm
        def test_regress(llm_baseline):
            llm_baseline.check("VALUE")
        """
    )

    baseline_dir = pytester.path / "baselines"

    result1 = pytester.runpytest(
        "-p",
        "semanticheck.plugin",
        "--baseline-dir",
        str(baseline_dir),
        "--record-baselines",
    )
    result1.assert_outcomes(passed=1)

    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.llm
        def test_regress(llm_baseline):
            llm_baseline.check("DIFFERENT_VALUE")
        """
    )
    result2 = pytester.runpytest("-p", "semanticheck.plugin", "--baseline-dir", str(baseline_dir))
    result2.assert_outcomes(failed=1)
