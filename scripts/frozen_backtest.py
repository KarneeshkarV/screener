#!/usr/bin/env python
"""Freeze the backtest inputs, then replay a run against them offline.

    scripts/frozen_backtest.py freeze SNAPSHOT --holdout-after 2026-12-18
    scripts/frozen_backtest.py replay SNAPSHOT --name before -- \\
        backtest-rolling -m us --universe sp500 --strategy momentum_12_1 \\
        --start 2021-12-20 --end 2026-12-18
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import click

from screener.cache import SCREENER_HOME

AREAS = (
    "prices",
    "fmp_prices",
    "fmp_ist",
    "india_pit",
    "universes",
    "sectors",
    "cache",
)
MANIFEST = "manifest.json"
DEAD_PROXY = "http://127.0.0.1:9"
REPO = Path(__file__).resolve().parents[1]


def _files(root: Path) -> Iterator[Path]:
    for folder, _dirs, names in os.walk(root):
        for name in names:
            yield Path(folder) / name


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _digests(root: Path) -> dict[str, str]:
    paths = sorted(_files(root))
    with ThreadPoolExecutor(max_workers=4) as pool:
        return {
            str(path.relative_to(root)): digest
            for path, digest in zip(paths, pool.map(_digest, paths), strict=True)
        }


def _code_version() -> dict[str, object]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO, check=True, capture_output=True, text=True
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "modified": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


@click.group()
def cli() -> None:
    """Freeze backtest inputs and replay runs against them."""


@cli.command()
@click.argument("snapshot", type=click.Path(path_type=Path))
@click.option("--holdout-after", type=click.DateTime(["%Y-%m-%d"]), required=True)
def freeze(snapshot: Path, holdout_after: date) -> None:
    """Copy the cached inputs to SNAPSHOT and record a hash of every file."""
    home = snapshot / "home" / ".screener"
    if snapshot.exists():
        raise click.ClickException(f"{snapshot} already exists")
    frozen_at = time.time()
    for area in AREAS:
        if (SCREENER_HOME / area).is_dir():
            shutil.copytree(SCREENER_HOME / area, home / area)
    manifest = {
        "frozen_at": frozen_at,
        "holdout_after": f"{holdout_after:%Y-%m-%d}",
        "code": _code_version(),
        "sha256": _digests(home),
        "mtime": {
            str(path.relative_to(home)): path.stat().st_mtime for path in _files(home)
        },
    }
    (snapshot / MANIFEST).write_text(json.dumps(manifest))
    click.echo(f"froze {len(manifest['sha256'])} files in {snapshot}")


def _run_offline(home: Path, manifest: dict, arguments: tuple[str, ...]) -> str:
    """Run the CLI on a hard-linked copy of the inputs, with no network."""
    with tempfile.TemporaryDirectory(dir=home.parent) as scratch:
        run_home = Path(scratch)
        shutil.copytree(home, run_home, copy_function=os.link, dirs_exist_ok=True)
        # Cache ages must be the ages at the freeze, or entries expire with time.
        elapsed = time.time() - manifest["frozen_at"]
        for name, mtime in manifest["mtime"].items():
            os.utime(run_home / ".screener" / name, (mtime + elapsed, mtime + elapsed))
        proxies = dict.fromkeys(("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"), DEAD_PROXY)
        proxies |= {name.lower(): value for name, value in proxies.items()}
        settings = {
            k: v for k, v in os.environ.items() if not k.startswith("SCREENER_")
        }
        # The key only decides whether the frozen FMP bars are read, and a .env
        # file in the current directory could otherwise change the result.
        settings["FMP_API_KEY"] = "offline"
        completed = subprocess.run(
            [str(Path(sys.executable).with_name("screener")), *arguments, "--csv"],
            env={**settings, **proxies, "HOME": str(run_home), "NO_PROXY": ""},
            stdout=subprocess.PIPE,
            text=True,
        )
    if completed.returncode:
        raise click.ClickException(f"the run failed with code {completed.returncode}")
    return completed.stdout


@cli.command(context_settings={"ignore_unknown_options": True})
@click.argument("snapshot", type=click.Path(exists=True, path_type=Path))
@click.option("--name", required=True, help="Name to save the ledger under.")
@click.option("--runs", type=click.IntRange(min=1), default=2, show_default=True)
@click.argument("arguments", nargs=-1, required=True, type=click.UNPROCESSED)
def replay(snapshot: Path, name: str, runs: int, arguments: tuple[str, ...]) -> None:
    """Run ARGUMENTS on SNAPSHOT and fail if two runs give different ledgers."""
    manifest = json.loads((snapshot / MANIFEST).read_text())
    if "--end" not in arguments or (
        arguments[arguments.index("--end") + 1] > manifest["holdout_after"]
    ):
        raise click.ClickException(
            f"pass --end {manifest['holdout_after']} or earlier; "
            "later sessions are the holdout"
        )
    home = snapshot / "home"
    if _digests(home / ".screener") != manifest["sha256"]:
        raise click.ClickException("the frozen inputs changed since the freeze")
    ledgers = [_run_offline(home, manifest, arguments) for _ in range(runs)]
    if len(set(ledgers)) != 1:
        raise click.ClickException("two runs on the same inputs gave different ledgers")
    results = snapshot / "results"
    results.mkdir(exist_ok=True)
    (results / f"{name}.csv").write_text(ledgers[0])
    digest = hashlib.sha256(ledgers[0].encode()).hexdigest()
    (results / f"{name}.json").write_text(
        json.dumps(
            {"arguments": arguments, "code": _code_version(), "sha256": digest},
            indent=2,
        )
    )
    click.echo(f"{runs} identical ledgers, sha256 {digest}")


if __name__ == "__main__":
    cli()
