import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest

from scripts import run_all_strategies_monte_carlo as monte_carlo
from scripts import run_india_momentum_comparison as momentum
from scripts import run_india_veto as veto
from scripts import run_nifty500_pit_strategy_sweep as sweep


@pytest.mark.parametrize("study", [monte_carlo, momentum, sweep])
def test_study_serialization_preserves_snapshot_types(study):
    value = {
        1: (np.int64(2), np.float32("inf"), float("nan"), {"X"}),
        "dates": [date(2024, 1, 1), datetime(2024, 2, 1, 10, 30)],
        "path": Path("data.csv"),
    }
    assert json.loads(json.dumps(study.jsonable(value), allow_nan=False)) == {
        "1": [2, None, None, ["X"] if study is momentum else "{'X'}"],
        "dates": ["2024-01-01", "2024-02-01T10:30:00"],
        "path": "data.csv",
    }


@pytest.mark.parametrize("compounding", [False, True])
def test_momentum_report_uses_configured_compounding(compounding):
    semantics = momentum._semantics(momentum.variant_grid(), compounding=compounding)
    assert semantics["compounding"] is compounding


def test_replay_rejects_aliased_source_before_writing(tmp_path, capsys):
    source = tmp_path / "original"
    source.mkdir()
    status = source / "status.json"
    status.write_text("original")
    destination = tmp_path / "alias"
    destination.symlink_to(source, target_is_directory=True)
    with pytest.raises(SystemExit) as err:
        momentum.main(["--replay-from", str(source), "--out-dir", str(destination)])
    assert err.value.code == 2
    assert "--replay-from" in capsys.readouterr().err
    assert status.read_text() == "original"
    assert list(source.iterdir()) == [status]


@pytest.mark.parametrize(
    "bad",
    [
        {"metrics": {}},
        {"metrics": None},
        {"error": "failed"},
        {"mc_error": "failed"},
        {"sizing": "equal_slot"},
        {"strategy": "other"},
        {"years": 5},
        {"variant": "different"},
    ],
)
def test_veto_only_skips_matching_successful_jobs(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(veto, "OUT", tmp_path)
    job = ("demo", 1, "base")
    for sizing, _ in veto.SIZING:
        path = veto.record_path(*job, sizing)
        row = dict(
            strategy="demo",
            years=1,
            variant="base",
            sizing=sizing,
            metrics={"sharpe": 0.5},
            error=None,
        )
        path.write_text(json.dumps(row))
    assert veto.job_complete(*job)
    path.write_text(json.dumps(row | bad))
    assert not veto.job_complete(*job)


def test_veto_archiving_preserves_every_previous_version(monkeypatch, tmp_path):
    out = tmp_path / "runs"
    archive = tmp_path / "archive"
    monkeypatch.setattr(veto, "OUT", out)
    monkeypatch.setattr(veto, "ARCHIVE", archive)
    out.mkdir()
    for content in ["{}", "invalid-json", "null", '{"sizing":"old"}']:
        (out / "demo.json").write_text(content)
        assert veto.archive_stale_veto() == 1
    assert {p.read_text() for p in archive.iterdir()} == {
        "{}",
        "invalid-json",
        "null",
        '{"sizing":"old"}',
    }


def test_veto_retry_cannot_replace_a_completed_book_with_a_prepare_failure(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(veto, "OUT", tmp_path)
    monkeypatch.setattr(veto.study, "configure_fmp_sources", lambda: None)

    def fail(*args):
        raise RuntimeError("preparation failed")

    monkeypatch.setattr(veto, "make_request", fail)
    job = ("demo", 1, "base")
    path = veto.record_path(*job, "equal_slot")
    record = json.dumps(
        dict(
            strategy="demo",
            years=1,
            variant="base",
            sizing="equal_slot",
            metrics={"sharpe": 0.5},
            error=None,
        )
    )
    path.write_text(record)
    assert veto.run_one(*job, {})["status"] == "error"
    assert path.read_text() == record
    pending = veto.record_path(*job, "reinvested_equal_slot")
    assert "preparation failed" in json.loads(pending.read_text())["error"]
