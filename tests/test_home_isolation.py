from __future__ import annotations

import os
import subprocess
import sys


def test_pytest_never_writes_under_caller_home_screener(tmp_path):
    fake_home = tmp_path / "user-home"
    fake_home.mkdir()
    env = dict(os.environ)
    env["HOME"] = str(fake_home)
    env["SCREENER_OPTIMIZER_TRIALS_DB"] = str(
        fake_home / ".screener" / "override_trials.db"
    )
    env.pop("PYTEST_CURRENT_TEST", None)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_research_report.py",
            "-k",
            "test_run_research_report_end_to_end_stub",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert not (fake_home / ".screener").exists()
