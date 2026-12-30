from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

import screener.cache as screener_cache
from screener.cli import cli
from screener.commands.cache import known_cache_dirs


@pytest.fixture
def cache_dirs(tmp_path) -> dict[str, Path]:
    screener_cache.reset_cache_area_paths()
    dirs = {
        "prices": tmp_path / "prices",
        "fmp_prices": tmp_path / "fmp_prices",
        "universes": tmp_path / "universes",
        "scanner": tmp_path / "cache",
        "panels": tmp_path / "panels",
        "bhavcopy": tmp_path / "bhavcopy",
        "nse_bhavcopy": tmp_path / "nse_bhavcopy",
    }
    for name, path in dirs.items():
        screener_cache.set_cache_area_path(name, path)
    try:
        yield dirs
    finally:
        screener_cache.reset_cache_area_paths()


def _write(path: Path, content: bytes = b"x" * 10, age_days: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    if age_days:
        old = time.time() - age_days * 86400
        os.utime(path, (old, old))


def test_known_cache_dirs_reflect_monkeypatched_modules(cache_dirs):
    assert known_cache_dirs() == cache_dirs


def test_cache_status_lists_every_dir_with_counts(cache_dirs):
    _write(cache_dirs["prices"] / "AAPL.parquet", b"a" * 100)
    _write(cache_dirs["prices"] / "nested" / "MSFT.parquet", b"b" * 50)
    _write(cache_dirs["panels"] / "fii_dii.parquet", b"c" * 25)
    res = CliRunner().invoke(cli, ["cache", "status"], env={"COLUMNS": "250"})
    assert res.exit_code == 0, res.output
    assert "Cache status" in res.output
    for name in cache_dirs:
        assert name in res.output
    prices_row = next(line for line in res.output.splitlines() if " prices " in line)
    assert " 2 " in prices_row
    assert "150 B" in prices_row
    panels_row = next(line for line in res.output.splitlines() if " panels " in line)
    assert " 1 " in panels_row
    scanner_row = next(line for line in res.output.splitlines() if " scanner " in line)
    assert " 0 " in scanner_row


def test_cache_clean_dry_run_deletes_nothing(cache_dirs):
    old = cache_dirs["prices"] / "old.parquet"
    fresh = cache_dirs["prices"] / "fresh.parquet"
    _write(old, b"o" * 10, age_days=40)
    _write(fresh, b"f" * 10)
    res = CliRunner().invoke(cli, ["cache", "clean", "--older-than", "30", "--dry-run"])
    assert res.exit_code == 0, res.output
    assert old.exists()
    assert fresh.exists()
    assert f"Would remove [prices] {old}" in res.output
    assert "fresh.parquet" not in res.output
    assert "Would reclaim 10 B from 1 file(s)" in res.output


def test_cache_clean_removes_only_old_files(cache_dirs):
    old = cache_dirs["bhavcopy"] / "legacy.parquet"
    fresh = cache_dirs["bhavcopy"] / "recent.parquet"
    _write(old, b"o" * 10, age_days=40)
    _write(fresh, b"f" * 10)
    res = CliRunner().invoke(cli, ["cache", "clean", "--older-than", "30"])
    assert res.exit_code == 0, res.output
    assert not old.exists()
    assert fresh.exists()
    assert f"Removed [bhavcopy] {old}" in res.output
    assert "Reclaimed 10 B from 1 file(s)" in res.output


def test_cache_clean_dir_option_scopes_to_one_dir(cache_dirs):
    bhavcopy_old = cache_dirs["bhavcopy"] / "old_bhavcopy.parquet"
    prices_old = cache_dirs["prices"] / "old_price.parquet"
    _write(bhavcopy_old, age_days=40)
    _write(prices_old, age_days=40)
    res = CliRunner().invoke(
        cli, ["cache", "clean", "--older-than", "30", "--dir", "bhavcopy"]
    )
    assert res.exit_code == 0, res.output
    assert not bhavcopy_old.exists()
    assert prices_old.exists()


def test_cache_clean_refuses_unknown_dir(cache_dirs, tmp_path):
    outside = tmp_path / "outside"
    _write(outside / "victim.txt", age_days=40)
    res = CliRunner().invoke(
        cli, ["cache", "clean", "--older-than", "0", "--dir", str(outside)]
    )
    assert res.exit_code != 0
    assert "unknown cache dir" in res.output
    assert (outside / "victim.txt").exists()


@pytest.mark.parametrize("extra_args", [[], ["--dir", "universes"]])
def test_cache_clean_preserves_universe_membership_history_and_prunes_downloads(
    cache_dirs, extra_args
):
    snapshots = cache_dirs["universes"] / "nifty50_snapshots.csv"
    custom = cache_dirs["universes"] / "custom_history.csv"
    old_txt = cache_dirs["universes"] / "nifty50_2025-01-01.v2.txt"
    old_json = cache_dirs["universes"] / "sp500_live_2025-01-01.json"
    _write(snapshots, b"effective_date,symbol\n2025-01-01,TCS\n", age_days=100)
    _write(custom, b"effective_date,symbol\n2025-01-01,INFY\n", age_days=100)
    _write(old_txt, b"TCS\n", age_days=100)
    _write(old_json, b'["AAPL"]', age_days=100)

    dry = CliRunner().invoke(
        cli, ["cache", "clean", "--older-than", "0", "--dry-run", *extra_args]
    )
    assert dry.exit_code == 0, dry.output
    assert "nifty50_snapshots.csv" not in dry.output
    assert "custom_history.csv" not in dry.output
    assert str(old_txt) in dry.output
    assert str(old_json) in dry.output
    assert "from 2 file(s)" in dry.output
    assert old_txt.exists() and old_json.exists()

    real = CliRunner().invoke(cli, ["cache", "clean", "--older-than", "0", *extra_args])
    assert real.exit_code == 0, real.output
    assert snapshots.exists()
    assert custom.exists()
    assert not old_txt.exists()
    assert not old_json.exists()
    assert "nifty50_snapshots.csv" not in real.output
    assert "custom_history.csv" not in real.output
    assert "from 2 file(s)" in real.output


@pytest.mark.parametrize("extra_args", [[], ["--dir", "panels"]])
def test_cache_clean_preserves_panels_history(cache_dirs, extra_args):
    fii_dii = cache_dirs["panels"] / "fii_dii.parquet"
    other_panel = cache_dirs["panels"] / "nested" / "other.parquet"
    _write(fii_dii, b"p" * 20, age_days=100)
    _write(other_panel, b"q" * 10, age_days=100)

    dry = CliRunner().invoke(
        cli, ["cache", "clean", "--older-than", "0", "--dry-run", *extra_args]
    )
    assert dry.exit_code == 0, dry.output
    assert "fii_dii.parquet" not in dry.output
    assert "other.parquet" not in dry.output
    assert "Would reclaim 0 B from 0 file(s)" in dry.output
    assert fii_dii.exists()
    assert other_panel.exists()

    real = CliRunner().invoke(cli, ["cache", "clean", "--older-than", "0", *extra_args])
    assert real.exit_code == 0, real.output
    assert fii_dii.exists()
    assert other_panel.exists()
    assert "fii_dii.parquet" not in real.output
    assert "other.parquet" not in real.output
    assert "Reclaimed 0 B from 0 file(s)" in real.output
