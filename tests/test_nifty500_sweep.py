import csv
import json
import sys
from pathlib import Path

import pytest

from scripts import run_nifty500_pit_strategy_sweep as sweep


def baseline(strategy, sharpe):
    return {
        "strategy": strategy,
        "years": 5,
        "variant": "h20_t10",
        "signal_variant": "gates_default",
        "hold": 20,
        "top": 10,
        "metrics": {"sharpe": sharpe},
        "error": None,
    }


@pytest.mark.parametrize("populated", [False, True])
def test_report_only_builds_viewer_without_provider_setup(
    tmp_path, monkeypatch, populated
):
    def forbid():
        pytest.fail("report-only initialized live data sources")

    monkeypatch.setattr(sweep, "configure_fmp_sources", forbid)
    monkeypatch.setattr(
        sys, "argv", ["sweep", "--report-only", "--out-dir", str(tmp_path)]
    )
    if populated:
        for name, score in [("below", -0.5), ("flat", 0.0), ("missing", None)]:
            sweep.write_run(sweep.run_path(tmp_path, name), baseline(name, score))
    assert sweep.main() == 0
    template = Path(sweep.__file__).with_name("nifty500_pit_sweep_viewer.html")
    assert (tmp_path / "index.html").read_bytes() == template.read_bytes()
    assert json.loads((tmp_path / "configs.json").read_text())["baseline"]["cli"]
    with (tmp_path / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    report = (tmp_path / "report.md").read_text()
    if populated:
        assert len(rows) == 3
        assert "| 1 | `flat` | 0.00 |" in report
        assert "| 2 | `below` | -0.50 |" in report
    else:
        assert rows == []
        assert "Runs written: 0" in report


def test_interrupted_sweep_write_preserves_saved_run(tmp_path, monkeypatch):
    path = sweep.run_path(tmp_path, "demo")
    saved = baseline("demo", 0.0)
    sweep.write_run(path, saved)

    def interrupt(target, text):
        with target.open("w") as stream:
            stream.write(text[:2])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", interrupt)
    with pytest.raises(OSError, match="disk full"):
        sweep.write_run(path, baseline("demo", 1.0))
    assert sweep.read_run(path) == saved
    assert list(path.parent.iterdir()) == [path]


def test_beat_nifty_counts_only_windows_with_a_comparison():
    rows = [baseline("blank", None)]
    for year, excess in [(5, None), (4, 0.02), (3, 0.0), (2, -0.05)]:
        row = baseline("partial", 1.0)
        row["years"] = year
        row["metrics"]["excess_return"] = excess
        rows.append(row)
    report = sweep.build_markdown(rows, "")
    assert "| `partial` | 1/3 | - | yes | no | no | - |" in report
    assert "| `blank` | - | - | - | - | - | - |" in report


def test_report_uses_only_paired_sharpes_for_overlay_median():
    rows = [baseline("a", 1), baseline("b", 1), baseline("missing", None)]
    for name, score in [("a", 0), ("b", 4), ("missing", 6)]:
        rows.append(dict(baseline(name, score), variant="h20_t10__rank_exit_monthly"))
    assert "| `rank_exit_monthly` | +1.00 | 1/2 | 2 |" in sweep.build_markdown(rows, "")


def test_report_skips_malformed_runs_and_keeps_multiline_failures_in_one_row(
    tmp_path, capsys
):
    for name, update in [
        ("no_year", {"years": None}),
        ("no_hold", {"hold": None}),
        ("bad_score", {"metrics": {"sharpe": "unavailable"}}),
        ("missing_score", {"metrics": {"other": 123}}),
        ("failure", {"error": 'failure, "X"\nsecond line', "metrics": {}}),
        ("valid", {}),
    ]:
        sweep.write_run(sweep.run_path(tmp_path, name), baseline(name, 0.0) | update)
    sweep.write_report(tmp_path, "")
    with (tmp_path / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["strategy"] for row in rows] == ["failure", "valid"]
    assert rows[0]["error"] == 'failure, "X" second line'
    assert capsys.readouterr().err.count("Skipping incomplete run") == 4


def test_missing_viewer_preserves_existing_report(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "__file__", str(tmp_path / "sweep.py"))
    report = tmp_path / "report.md"
    report.write_text("existing")
    with pytest.raises(FileNotFoundError):
        sweep.write_report(tmp_path, "")
    assert report.read_text() == "existing"
    assert not (tmp_path / "results.csv").exists()


def test_smoke_failure_sets_exit_status(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["sweep", "--smoke", "--skip-warm", "--out-dir", str(tmp_path)]
    )
    monkeypatch.setattr(sweep, "configure_fmp_sources", lambda: None)
    monkeypatch.setattr(sweep, "expression_strategy_names", lambda: ["test"])
    monkeypatch.setattr(
        sweep, "sweep_signal_unit", lambda unit: {"failed": 1, "error": None}
    )
    assert sweep.main() == 1


@pytest.mark.parametrize("previous", ["{", '{"error":"failed"}', "{}", "null", "ok"])
def test_sweep_only_skips_successful_records(tmp_path, monkeypatch, previous):
    monkeypatch.setattr(sweep, "configure_fmp_sources", lambda: None)
    unit = sweep.planned_units(["test"], smoke=True)[0]
    unit["out_dir"] = str(tmp_path)
    job = sweep.book_jobs(unit["signal_variant"])[0]
    path = sweep.run_path(tmp_path, f"test__1y__{job['variant']}")
    path.parent.mkdir()
    if previous == "ok":
        sweep.write_run(
            path, dict(baseline("test", 1.5), years=1, variant=job["variant"])
        )
    else:
        path.write_text(previous)

    def prepare(**kwargs):
        raise RuntimeError("preparing missing job")

    monkeypatch.setattr(sweep, "make_request", prepare)
    result = sweep.sweep_signal_unit(unit)
    if previous == "ok":
        assert result["skipped"] == 1 and result["error"] is None
    else:
        assert "preparing missing job" in result["error"]
        assert path.read_text() == previous
