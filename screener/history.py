import os
import sqlite3
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

_DEFAULT_DB_PATH = Path.home() / ".screener" / "history.db"
DB_PATH = Path(os.environ.get("SCREENER_HISTORY_DB") or _DEFAULT_DB_PATH)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_ts        TEXT NOT NULL,
    market        TEXT NOT NULL,
    criteria      TEXT NOT NULL,
    total_matches INTEGER NOT NULL,
    UNIQUE(run_ts, market, criteria)
);

CREATE TABLE IF NOT EXISTS run_rows (
    run_id      INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    ticker      TEXT NOT NULL,
    name        TEXT,
    close       REAL,
    change      REAL,
    volume      REAL,
    market_cap  REAL,
    setup_score REAL,
    rank        INTEGER NOT NULL,
    PRIMARY KEY (run_id, ticker)
);

CREATE INDEX IF NOT EXISTS idx_runs_key ON runs(market, criteria, run_ts DESC);
"""


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    # foreign_keys must be enabled per-connection for run_rows' ON DELETE CASCADE
    # to fire.
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(_SCHEMA)
    return conn


def _to_float(val) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if pd.isna(f):
        return None
    return f


def _screen_ticker_keys(df: pd.DataFrame) -> pd.Series:
    def cleaned(column: str) -> pd.Series:
        values = df.get(column, pd.Series(index=df.index, dtype=object))
        return values.map(lambda value: "" if pd.isna(value) else str(value).strip())

    tickers = cleaned("ticker")
    return tickers.where(tickers != "", cleaned("name"))


def save_run(market: str, criteria: str, total: int, df: pd.DataFrame) -> int:
    run_ts = datetime.now(UTC).isoformat(timespec="seconds")
    conn = _connect()
    try:
        conn.execute(
            """
            INSERT INTO runs (run_ts, market, criteria, total_matches)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(run_ts, market, criteria)
            DO UPDATE SET total_matches = excluded.total_matches
            """,
            (run_ts, market, criteria, int(total)),
        )
        id_row = conn.execute(
            "SELECT id FROM runs WHERE run_ts = ? AND market = ? AND criteria = ?",
            (run_ts, market, criteria),
        ).fetchone()
        if id_row is None:
            raise RuntimeError("upsert into runs did not yield a rowid")
        run_id = int(id_row[0])
        conn.execute("DELETE FROM run_rows WHERE run_id = ?", (run_id,))

        rows = []
        columns = [
            "name",
            "description",
            "close",
            "change",
            "volume",
            "market_cap_basic",
            "setup_score",
        ]
        stored = df.reindex(columns=columns).copy()
        stored["name"] = _screen_ticker_keys(df)
        records = stored.itertuples(index=False, name=None)
        for rank, (symbol, description, *values) in enumerate(records, start=1):
            ticker = "" if pd.isna(symbol) else str(symbol).strip()
            if not ticker:
                continue
            rows.append(
                (
                    run_id,
                    ticker,
                    None if pd.isna(description) else str(description),
                    *(_to_float(value) for value in values),
                    rank,
                )
            )

        if rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO run_rows
                    (run_id, ticker, name, close, change, volume, market_cap, setup_score, rank)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        conn.commit()
        return run_id
    finally:
        conn.close()


def _market_date(run_ts: str, market: str) -> date:
    from screener.markets import MARKETS

    ts = datetime.fromisoformat(run_ts)
    spec = MARKETS.get(market)
    if spec is None or ts.tzinfo is None:
        return ts.date()
    return ts.astimezone(ZoneInfo(spec.timezone)).date()


@dataclass(frozen=True)
class RunSnapshot:
    run_id: int
    run_ts: str
    market: str
    criteria: str
    total_matches: int
    rows: pd.DataFrame

    @property
    def run_date(self) -> date:
        return _market_date(self.run_ts, self.market)

    @property
    def tickers(self) -> list[str]:
        return [str(t) for t in self.rows["ticker"].dropna().tolist()]


def load_run(run_id: int) -> RunSnapshot | None:
    conn = _connect()
    try:
        meta = conn.execute(
            "SELECT id, run_ts, market, criteria, total_matches FROM runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        if meta is None:
            return None
        rows = pd.read_sql_query(
            "SELECT ticker, name, close, change, volume, market_cap, setup_score, rank "
            "FROM run_rows WHERE run_id = ? ORDER BY rank",
            conn,
            params=(run_id,),
        )
        return RunSnapshot(
            run_id=int(meta[0]),
            run_ts=str(meta[1]),
            market=str(meta[2]),
            criteria=str(meta[3]),
            total_matches=int(meta[4]),
            rows=rows,
        )
    finally:
        conn.close()


def _newest_run_id(
    conn: sqlite3.Connection,
    market: str,
    match_sql: str,
    match_params: tuple[str, ...],
    on_or_before: date | None,
) -> int | None:
    cursor = conn.execute(
        f"SELECT id, run_ts FROM runs WHERE market = ? AND {match_sql} "
        "ORDER BY run_ts DESC, id DESC",
        (market, *match_params),
    )
    if on_or_before is None:
        row = cursor.fetchone()
    else:
        row = next(
            (r for r in cursor if _market_date(r[1], market) <= on_or_before),
            None,
        )
    return int(row[0]) if row is not None else None


def _default_universe_alias_patterns(criteria: str) -> tuple[str, str]:
    escaped = criteria.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return (f"{escaped}@tv#%", f"{escaped}@%")


def find_run(
    market: str, criteria: str, on_or_before: date | None = None
) -> int | None:
    conn = _connect()
    try:
        if "@" in criteria or "#" in criteria:
            return _newest_run_id(
                conn, market, "criteria = ?", (criteria,), on_or_before
            )
        default_alias, any_alias = _default_universe_alias_patterns(criteria)
        run_id = _newest_run_id(
            conn,
            market,
            "(criteria = ? OR criteria LIKE ? ESCAPE '\\')",
            (criteria, default_alias),
            on_or_before,
        )
        if run_id is not None:
            return run_id
        return _newest_run_id(
            conn,
            market,
            "criteria LIKE ? ESCAPE '\\'",
            (any_alias,),
            on_or_before,
        )
    finally:
        conn.close()


def list_runs(
    market: str | None = None,
    criteria: str | None = None,
    limit: int = 20,
) -> pd.DataFrame:
    where = []
    params: list[str | int] = []
    if market:
        where.append("r.market = ?")
        params.append(market)
    if criteria:
        where.append("r.criteria = ?")
        params.append(criteria)
    where_sql = f"WHERE {' AND '.join(where)}" if where else ""
    params.append(int(limit))
    conn = _connect()
    try:
        return pd.read_sql_query(
            f"""
            SELECT r.id, r.run_ts, r.market, r.criteria, r.total_matches,
                   COUNT(rr.ticker) AS saved_rows
            FROM runs r
            LEFT JOIN run_rows rr ON rr.run_id = r.id
            {where_sql}
            GROUP BY r.id
            ORDER BY r.run_ts DESC, r.id DESC
            LIMIT ?
            """,
            conn,
            params=tuple(params),
        )
    finally:
        conn.close()


def resolve_replay_run(spec: str, min_age_days: int = 0) -> RunSnapshot:
    spec = spec.strip()
    if spec.isdigit():
        snap = load_run(int(spec))
        if snap is None:
            raise ValueError(f"no screen run with id {spec} in {DB_PATH}")
    else:
        market, sep, criteria = spec.partition(":")
        if not sep or not market or not criteria:
            raise ValueError(
                f"invalid --from-run {spec!r}: expected a run id or MARKET:CRITERIA "
                "(e.g. 42 or india:ema)"
            )
        cutoff = (
            date.today() - timedelta(days=int(min_age_days))
            if min_age_days > 0
            else None
        )
        run_id = find_run(market, criteria, on_or_before=cutoff)
        if run_id is None:
            aged = f" at least {min_age_days} days old" if min_age_days > 0 else ""
            raise ValueError(
                f"no persisted {market}/{criteria} screen run{aged} in {DB_PATH}; "
                "run `screener screen` first or check `screener history`"
            )
        snap = load_run(run_id)
        assert snap is not None
    if snap.rows.empty:
        raise ValueError(f"screen run #{snap.run_id} has no saved rows to replay")
    return snap


def previous_run(market: str, criteria: str, before_id: int) -> pd.DataFrame | None:
    conn = _connect()
    try:
        prev = conn.execute(
            """
            SELECT id FROM runs
            WHERE market = ? AND criteria = ?
              AND (run_ts, id) < (SELECT run_ts, id FROM runs WHERE id = ?)
            ORDER BY run_ts DESC, id DESC
            LIMIT 1
            """,
            (market, criteria, before_id),
        ).fetchone()

        if prev is None:
            return None

        prev_id = prev[0]
        return pd.read_sql_query(
            "SELECT ticker, name, close, change, volume, market_cap, setup_score, rank "
            "FROM run_rows WHERE run_id = ? ORDER BY rank",
            conn,
            params=(prev_id,),
        )
    finally:
        conn.close()


def diff(current: pd.DataFrame, previous: pd.DataFrame) -> tuple[list[str], list[str]]:
    current_set = (
        set(_screen_ticker_keys(current)) if current is not None else set()
    ) - {""}
    previous_set = (
        set(_screen_ticker_keys(previous)) if previous is not None else set()
    ) - {""}
    aliases: dict[str, set[str]] = {}
    for ticker in current_set:
        aliases.setdefault(ticker.split(":", 1)[-1], set()).add(ticker)
    previous_set = {
        next(iter(aliases[ticker]))
        if ":" not in ticker and len(aliases.get(ticker, set())) == 1
        else ticker
        for ticker in previous_set
    }

    added = sorted(current_set - previous_set)
    removed = sorted(previous_set - current_set)
    return added, removed
