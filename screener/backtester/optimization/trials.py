from __future__ import annotations

import hashlib
import math
import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np

from screener.backtester.models import BacktestConfig
from screener.backtester.optimization.cache import (
    config_fingerprint,
    dumps_metrics_json,
    dumps_strict_json,
    universe_membership_identity_from_config,
)

TrialStatus = Literal["attempted", "completed", "rejected", "error"]

_DEFAULT_DB = Path.home() / ".screener" / "optimizer_trials.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    trial_key TEXT NOT NULL,
    params_json TEXT NOT NULL,
    status TEXT NOT NULL,
    score REAL,
    sharpe REAL,
    metrics_json TEXT,
    error TEXT,
    trade_count INTEGER NOT NULL DEFAULT 0,
    created_ts TEXT NOT NULL,
    UNIQUE(experiment_id, trial_key)
);
CREATE INDEX IF NOT EXISTS idx_trials_experiment ON trials(experiment_id);
"""


_UPSERT_TRIAL = """
INSERT INTO trials (
    experiment_id, trial_key, params_json, status, score, sharpe,
    metrics_json, error, trade_count, created_ts
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
ON CONFLICT(experiment_id, trial_key) DO UPDATE SET
    params_json=excluded.params_json,
    status=excluded.status,
    score=excluded.score,
    sharpe=excluded.sharpe,
    metrics_json=excluded.metrics_json,
    error=excluded.error,
    trade_count=excluded.trade_count,
    created_ts=excluded.created_ts
"""


_INSERT_ATTEMPTED_TRIAL = """
INSERT INTO trials (
    experiment_id, trial_key, params_json, status, score, sharpe,
    metrics_json, error, trade_count, created_ts
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
ON CONFLICT(experiment_id, trial_key) DO NOTHING
"""


def default_trial_db_path() -> Path:
    override = os.environ.get("SCREENER_OPTIMIZER_TRIALS_DB")
    if override:
        return Path(override)
    return _DEFAULT_DB


def resolve_trial_db_path(path: Path | str | None) -> Path:
    if path is None:
        return default_trial_db_path()
    return Path(path)


def default_experiment_id(
    cfg: BacktestConfig,
    parameter_grid: dict[str, list[Any]],
    *,
    runner: str,
    start_date: date | None,
    end_date: date | None,
    metric: str,
    min_trades: int,
) -> str:
    payload = {
        "config": config_fingerprint(cfg),
        "universe_membership_identity": universe_membership_identity_from_config(cfg),
        "parameter_keys": sorted(parameter_grid),
        "runner": runner,
        "start_date": None if start_date is None else start_date.isoformat(),
        "end_date": None if end_date is None else end_date.isoformat(),
        "metric": metric,
        "min_trades": min_trades,
    }
    raw = dumps_strict_json(payload)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def trial_config_identity(
    tested_cfg: BacktestConfig,
    *,
    runner: str,
    start_date: date | None,
    end_date: date | None,
    metric: str,
    min_trades: int,
) -> str:
    payload = {
        "config": config_fingerprint(tested_cfg),
        "universe_membership_identity": universe_membership_identity_from_config(
            tested_cfg
        ),
        "runner": runner,
        "start_date": None if start_date is None else start_date.isoformat(),
        "end_date": None if end_date is None else end_date.isoformat(),
        "metric": metric,
        "min_trades": min_trades,
    }
    raw = dumps_strict_json(payload)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TrialSearchStats:
    experiment_id: str
    n_trials_nominal: int
    n_trials_scored: int
    n_trials_effective: int | None
    sr_trial_std_annual: float | None
    sharpes: tuple[float, ...]


class TrialSchemaError(ValueError):
    """The selected database cannot safely store optimization trials."""


def _check_trial_schema(
    conn: sqlite3.Connection, path: Path, *, writing: bool = False
) -> bool:
    columns = list(conn.execute("PRAGMA table_info(trials)"))
    if not columns:
        return False
    required = {
        "experiment_id",
        "trial_key",
        "params_json",
        "status",
        "score",
        "sharpe",
        "metrics_json",
        "error",
        "trade_count",
        "created_ts",
    }
    missing = required.difference(row[1] for row in columns)
    indexes = list(conn.execute("PRAGMA index_list(trials)"))
    # SQLite assigns an INTEGER PRIMARY KEY itself when it aliases the rowid.
    has_pk_index = any(index[3] == "pk" for index in indexes)
    unsupplied = [
        name
        for _, name, kind, not_null, default, pk in columns
        if name not in required
        and not_null
        and (default is None or default.upper() == "NULL")
        and not (pk and kind.upper() == "INTEGER" and not has_pk_index)
    ]
    if missing:
        reason = "missing columns " + ", ".join(sorted(missing))
    elif writing and unsupplied:
        reason = "required columns without defaults " + ", ".join(unsupplied)
    else:
        for index in indexes:
            if not index[2] or index[4]:
                continue
            keys = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM pragma_index_info(?) ORDER BY seqno", (index[1],)
                )
            ]
            if len(keys) == 2 and set(keys) == {"experiment_id", "trial_key"}:
                return True
        reason = "missing unique key on (experiment_id, trial_key)"
    raise TrialSchemaError(
        f"Incompatible trials table in {path} ({reason}). "
        "Migrate the existing register or select a different --trial-db."
    )


@contextmanager
def _writer(path: Path) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        _check_trial_schema(conn, path, writing=True)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(_SCHEMA)
        with conn:
            yield conn


def _finite_sharpe(metrics: dict[str, float] | None) -> float | None:
    if not metrics:
        return None
    value = metrics.get("sharpe")
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def record_trial(
    experiment_id: str,
    params: dict[str, Any],
    *,
    status: TrialStatus,
    score: float | None,
    metrics: dict[str, float] | None,
    trade_count: int,
    trial_key: str,
    error: str | None = None,
    db_path: Path | str | None = None,
) -> None:
    path = resolve_trial_db_path(db_path)
    sharpe = _finite_sharpe(metrics)
    score_value: float | None
    if score is None:
        score_value = None
    else:
        number = float(score)
        if math.isnan(number):
            score_value = None
        elif math.isinf(number) and number < 0:
            score_value = float("-inf")
        elif math.isfinite(number):
            score_value = number
        else:
            score_value = None
    with _writer(path) as conn:
        conn.execute(
            _UPSERT_TRIAL,
            (
                experiment_id,
                trial_key,
                dumps_strict_json(params),
                status,
                score_value,
                sharpe,
                None if metrics is None else dumps_metrics_json(metrics),
                error,
                int(trade_count),
            ),
        )


def record_attempted_trials(
    experiment_id: str,
    trials: list[tuple[str, dict[str, Any]]],
    *,
    db_path: Path | str | None = None,
) -> None:
    if not trials:
        return
    with _writer(resolve_trial_db_path(db_path)) as conn:
        conn.executemany(
            _INSERT_ATTEMPTED_TRIAL,
            [
                (experiment_id, key, dumps_strict_json(params), "attempted")
                + (None, None, None, None, 0)
                for key, params in trials
            ],
        )


def load_trial_search_stats(
    experiment_id: str,
    *,
    db_path: Path | str | None = None,
    n_trials_effective: int | None = None,
) -> TrialSearchStats:
    if n_trials_effective is not None:
        if (
            not isinstance(n_trials_effective, int)
            or isinstance(n_trials_effective, bool)
            or n_trials_effective < 1
        ):
            raise ValueError("n_trials_effective must be an int >= 1 when provided")
    path = resolve_trial_db_path(db_path)
    sharpes: list[float] = []
    nominal = 0
    if path.exists():
        uri = path.absolute().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            if _check_trial_schema(conn, path):
                rows = conn.execute(
                    "SELECT sharpe FROM trials WHERE experiment_id = ?",
                    (experiment_id,),
                )
                for (sharpe,) in rows:
                    nominal += 1
                    if sharpe is not None and math.isfinite(float(sharpe)):
                        sharpes.append(float(sharpe))
    if n_trials_effective is not None:
        if nominal < 1 or n_trials_effective > nominal:
            raise ValueError(
                "n_trials_effective must be between 1 and n_trials_nominal inclusive"
            )
    std: float | None
    if len(sharpes) >= 2:
        std = float(np.std(sharpes, ddof=1))
        if not math.isfinite(std):
            std = None
    else:
        std = None
    return TrialSearchStats(
        experiment_id=experiment_id,
        n_trials_nominal=nominal,
        n_trials_scored=len(sharpes),
        n_trials_effective=n_trials_effective,
        sr_trial_std_annual=std,
        sharpes=tuple(sharpes),
    )


def classify_trial_status(
    *,
    error: str | None,
    score: float,
    trade_count: int,
    min_trades: int,
) -> TrialStatus:
    if error:
        return "error"
    if trade_count < min_trades or math.isnan(score) or score == float("-inf"):
        return "rejected"
    return "completed"
