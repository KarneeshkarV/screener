from __future__ import annotations

from click.testing import CliRunner

from scripts import frozen_backtest


def _replay(snapshot, end: str):
    return CliRunner().invoke(
        frozen_backtest.cli,
        [
            "replay",
            str(snapshot),
            "--name",
            "a",
            "--",
            "backtest-rolling",
            "--end",
            end,
        ],
    )


def test_replay_guards_the_holdout_the_inputs_and_determinism(tmp_path, monkeypatch):
    home = tmp_path / "live"
    (home / "prices").mkdir(parents=True)
    (home / "prices" / "AAA.parquet").write_bytes(b"bars")
    monkeypatch.setattr(frozen_backtest, "SCREENER_HOME", home)
    snapshot = tmp_path / "snapshot"
    frozen = CliRunner().invoke(
        frozen_backtest.cli, ["freeze", str(snapshot), "--holdout-after", "2026-12-18"]
    )
    assert frozen.exit_code == 0, frozen.output

    ledgers = iter(["ledger", "ledger", "ledger", "other"])
    monkeypatch.setattr(frozen_backtest, "_run_offline", lambda *args: next(ledgers))
    assert "holdout" in _replay(snapshot, "2026-12-19").output
    assert _replay(snapshot, "2026-12-18").exit_code == 0
    assert (snapshot / "results" / "a.csv").read_text() == "ledger"
    assert "different ledgers" in _replay(snapshot, "2026-12-18").output

    (snapshot / "home/.screener/prices/AAA.parquet").write_bytes(b"new bars")
    assert "inputs changed" in _replay(snapshot, "2026-12-18").output
