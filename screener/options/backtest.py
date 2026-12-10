from __future__ import annotations

from dataclasses import dataclass
from types import NoneType
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd

from screener.backtester.pine import Node, collect_names
from screener.options.models import ChainMetrics
from screener.options.panels import read_options_panel
from screener.symbols import tv_to_nse, tv_to_yf

_MAX_NEXT_SESSION_GAP_DAYS = 5
_MARKET_CLOSE_INFO: dict[str, tuple[str, tuple[int, int]]] = {
    "india": ("Asia/Kolkata", (15, 30)),
    "us": ("America/New_York", (16, 0)),
}


def _local_pub_ts(
    pub_ts: pd.Timestamp, market: str
) -> tuple[pd.Timestamp, tuple[int, int]]:
    tz_name, close_hm = _MARKET_CLOSE_INFO.get(market.lower(), ("UTC", (23, 59)))
    local_ts = (
        pub_ts.tz_convert(tz_name)
        if pub_ts.tzinfo is not None
        else pub_ts.tz_localize(tz_name)
    )
    return local_ts, close_hm


def _next_session_date(
    session_dates: pd.DatetimeIndex,
    anchor: pd.Timestamp,
    *,
    strictly_after: bool,
) -> pd.Timestamp:
    side: Literal["left", "right"] = "right" if strictly_after else "left"
    idx = int(session_dates.searchsorted(anchor, side=side))
    if idx < len(session_dates) and (session_dates[idx] - anchor) <= pd.Timedelta(
        days=_MAX_NEXT_SESSION_GAP_DAYS
    ):
        return pd.Timestamp(session_dates[idx])
    return anchor + pd.Timedelta(days=1) if strictly_after else anchor


def _numeric_metrics_fields() -> frozenset[str]:
    numeric_types = {int, float}
    return frozenset(
        name
        for name, field in ChainMetrics.model_fields.items()
        if (set(get_args(field.annotation) or (field.annotation,)) - {NoneType})
        and (set(get_args(field.annotation) or (field.annotation,)) - {NoneType})
        <= numeric_types
    )


PANEL_DERIVED_EXPRESSION_FIELDS = frozenset(
    {
        "options_volume",
        "iv_rank",
        "iv_percentile",
        "iv_history_days",
        "options_volume_avg_20",
        "unusual_options_ratio",
        "history_days",
    }
)
OPTION_EXPRESSION_FIELDS = _numeric_metrics_fields() | PANEL_DERIVED_EXPRESSION_FIELDS


@dataclass(frozen=True)
class OptionsJoinResult:
    bars_by_tv: dict[str, pd.DataFrame]
    fields: tuple[str, ...]
    covered_symbols: tuple[str, ...]
    panel_rows: int


def referenced_options_fields(*nodes: Node | None) -> set[str]:
    names: set[str] = set()
    for node in nodes:
        if node is not None:
            names |= collect_names(node)
    return names & OPTION_EXPRESSION_FIELDS


def _symbol_key(symbol: str, market: str) -> str:
    if market == "india":
        return tv_to_nse(symbol, strip_suffix=True)
    return tv_to_yf(symbol, market).upper().replace(".", "-")


def _parse_timestamp(value: Any) -> pd.Timestamp | None:
    if value is None:
        return None
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(parsed):
        return None
    return parsed


def _is_midnight(ts: pd.Timestamp) -> bool:
    return (
        ts.hour == 0
        and ts.minute == 0
        and ts.second == 0
        and ts.microsecond == 0
        and ts.nanosecond == 0
    )


def _is_intraday_index(index: pd.DatetimeIndex) -> bool:
    if len(index) == 0:
        return False
    normalized = index.normalize()
    if bool((index != normalized).any()):
        return True
    return bool(normalized.duplicated().any())


def _sort_key_ns(ts: pd.Timestamp) -> int:
    if ts.tzinfo is not None:
        return int(ts.tz_convert("UTC").value)
    return int(ts.value)


def _prepare_panel_rows(
    source: pd.DataFrame, *, market: str, requested: tuple[str, ...]
) -> pd.DataFrame:
    if source.empty or not {"as_of", "SYMBOL"} <= set(source.columns):
        return pd.DataFrame(columns=["as_of", "SYMBOL", *requested])

    has_published = "published_at" in source.columns
    as_of_values = source["as_of"].tolist()
    pub_values = (
        source["published_at"].tolist() if has_published else [None] * len(source)
    )

    keep_positions: list[int] = []
    as_of_dates: list[pd.Timestamp] = []
    pub_timestamps: list[pd.Timestamp] = []
    date_only_flags: list[bool] = []
    sort_keys: list[int] = []

    for pos, (raw_as_of, raw_pub) in enumerate(
        zip(as_of_values, pub_values, strict=True)
    ):
        as_of_ts = _parse_timestamp(raw_as_of)
        if as_of_ts is None:
            continue
        pub_ts = _parse_timestamp(raw_pub) if raw_pub is not None else None
        effective_pub = pub_ts if pub_ts is not None else as_of_ts
        keep_positions.append(pos)
        as_of_dates.append(pd.Timestamp(as_of_ts.year, as_of_ts.month, as_of_ts.day))
        pub_timestamps.append(effective_pub)
        date_only_flags.append(_is_midnight(effective_pub))
        sort_keys.append(_sort_key_ns(effective_pub))

    if not keep_positions:
        return pd.DataFrame(columns=["as_of", "SYMBOL", *requested])

    usable = source.iloc[keep_positions].copy()
    usable["_as_of_date"] = as_of_dates
    usable["_pub_ts"] = pub_timestamps
    usable["_is_date_only"] = date_only_flags
    usable["_pub_sort"] = sort_keys
    usable["_symbol_key"] = usable["SYMBOL"].map(
        lambda value: _symbol_key(str(value), market)
    )
    usable = usable.sort_values("_pub_sort", kind="mergesort")
    usable = usable.drop_duplicates(
        ["_symbol_key", "_as_of_date", "_pub_sort", "_is_date_only"], keep="last"
    )
    return usable


def _align_daily_field(
    symbol_rows: pd.DataFrame,
    field: str,
    target_index: pd.DatetimeIndex,
    *,
    market: str,
    max_ffill_days: int,
    lag_eod: bool = False,
) -> pd.Series:
    target_dates = (
        target_index.tz_localize(None) if target_index.tz is not None else target_index
    ).normalize()
    session_dates = pd.DatetimeIndex(target_dates.unique()).sort_values()
    eff_dates: list[pd.Timestamp] = []
    raw_values = pd.to_numeric(symbol_rows[field], errors="coerce").to_numpy(
        dtype=float
    )
    for as_of_date, pub_ts, is_date_only in zip(
        symbol_rows["_as_of_date"].tolist(),
        symbol_rows["_pub_ts"].tolist(),
        symbol_rows["_is_date_only"].tolist(),
        strict=True,
    ):
        if is_date_only:
            pub_date = pd.Timestamp(pub_ts.year, pub_ts.month, pub_ts.day)
            anchor = max(as_of_date, pub_date)
            eff_date = (
                _next_session_date(session_dates, anchor, strictly_after=True)
                if lag_eod
                else anchor
            )
        else:
            local_ts, (close_hour, close_minute) = _local_pub_ts(pub_ts, market)
            pub_date = pd.Timestamp(local_ts.year, local_ts.month, local_ts.day)
            after_close = (
                local_ts.hour,
                local_ts.minute,
                local_ts.second,
                local_ts.microsecond,
            ) >= (close_hour, close_minute, 0, 0)
            if lag_eod:
                if after_close:
                    eff_date = _next_session_date(
                        session_dates, max(as_of_date, pub_date), strictly_after=True
                    )
                else:
                    eff_date = max(
                        as_of_date,
                        _next_session_date(
                            session_dates, pub_date, strictly_after=False
                        ),
                    )
            else:
                eff_date = max(as_of_date, pub_date)
        eff_dates.append(eff_date)
    series = pd.Series(raw_values, index=pd.DatetimeIndex(eff_dates), dtype=float)
    series = series[~series.index.duplicated(keep="last")].sort_index()
    if max_ffill_days == 0:
        return series.reindex(target_dates)
    return series.reindex(
        target_dates,
        method="ffill",
        tolerance=pd.Timedelta(days=max_ffill_days),
    )


def _align_intraday_field(
    symbol_rows: pd.DataFrame,
    field: str,
    target_index: pd.DatetimeIndex,
    *,
    max_ffill_days: int,
) -> pd.Series:
    target_dates = (
        target_index.tz_localize(None) if target_index.tz is not None else target_index
    ).normalize()
    session_dates = pd.DatetimeIndex(target_dates.unique()).sort_values()
    tz = target_index.tz

    eff_ts_list: list[pd.Timestamp] = []
    eff_date_list: list[pd.Timestamp] = []
    raw_values = pd.to_numeric(symbol_rows[field], errors="coerce").to_numpy(
        dtype=float
    )

    for as_of_date, pub_ts, is_date_only in zip(
        symbol_rows["_as_of_date"].tolist(),
        symbol_rows["_pub_ts"].tolist(),
        symbol_rows["_is_date_only"].tolist(),
        strict=True,
    ):
        if is_date_only:
            next_idx = int(session_dates.searchsorted(as_of_date, side="right"))
            if next_idx < len(session_dates) and (
                session_dates[next_idx] - as_of_date
            ) <= pd.Timedelta(days=_MAX_NEXT_SESSION_GAP_DAYS):
                eff_date = pd.Timestamp(session_dates[next_idx])
            else:
                eff_date = as_of_date + pd.Timedelta(days=1)
            eff_ts = eff_date.tz_localize(tz) if tz is not None else eff_date
        else:
            if tz is not None:
                eff_ts = (
                    pub_ts.tz_convert(tz)
                    if pub_ts.tzinfo is not None
                    else pub_ts.tz_localize(tz)
                )
            else:
                eff_ts = (
                    pub_ts.tz_convert("UTC").tz_localize(None)
                    if pub_ts.tzinfo is not None
                    else pub_ts
                )
            pub_date = pd.Timestamp(eff_ts.year, eff_ts.month, eff_ts.day)
            first_bar_idx = int(target_index.searchsorted(eff_ts, side="left"))
            if first_bar_idx < len(target_index):
                first_bar_date = pd.Timestamp(target_dates[first_bar_idx])
                if (first_bar_date - pub_date) <= pd.Timedelta(
                    days=_MAX_NEXT_SESSION_GAP_DAYS
                ):
                    eff_date = first_bar_date
                else:
                    eff_date = pub_date
            else:
                eff_date = pub_date
        eff_ts_list.append(eff_ts)
        eff_date_list.append(eff_date)

    order = np.argsort(
        np.array([_sort_key_ns(ts) for ts in eff_ts_list], dtype=np.int64),
        kind="mergesort",
    )
    dedup_ts: list[pd.Timestamp] = []
    dedup_dates: list[pd.Timestamp] = []
    dedup_vals: list[float] = []
    for idx in order:
        ts = eff_ts_list[int(idx)]
        dt = eff_date_list[int(idx)]
        val = float(raw_values[int(idx)])
        if dedup_ts and dedup_ts[-1] == ts:
            dedup_dates[-1] = dt
            dedup_vals[-1] = val
        else:
            dedup_ts.append(ts)
            dedup_dates.append(dt)
            dedup_vals.append(val)

    eff_ts_index = pd.DatetimeIndex(dedup_ts).astype(target_index.dtype)
    eff_date_index = pd.DatetimeIndex(dedup_dates)
    val_arr = np.asarray(dedup_vals, dtype=float)

    pos = eff_ts_index.searchsorted(target_index, side="right") - 1
    out = np.full(len(target_index), np.nan, dtype=float)
    has_match = pos >= 0
    if bool(has_match.any()):
        matched_pos = pos[has_match]
        age = target_dates[has_match] - eff_date_index[matched_pos]
        within_window = age <= pd.Timedelta(days=max_ffill_days)
        valid_indices = np.flatnonzero(has_match)[within_window]
        out[valid_indices] = val_arr[pos[valid_indices]]
    return pd.Series(out, index=target_index, dtype=float)


def merge_options_into_bars(
    bars_by_tv: dict[str, pd.DataFrame],
    *,
    market: str,
    fields: set[str],
    panel: pd.DataFrame | None = None,
    max_ffill_days: int = 0,
    intraday: bool | None = None,
    lag_daily_eod: bool = False,
) -> OptionsJoinResult:
    if max_ffill_days < 0:
        raise ValueError("max_ffill_days must be >= 0")
    requested = tuple(sorted(fields & OPTION_EXPRESSION_FIELDS))
    if not requested:
        return OptionsJoinResult(dict(bars_by_tv), (), (), 0)
    source = read_options_panel(market) if panel is None else panel.copy()
    usable = _prepare_panel_rows(source, market=market, requested=requested)

    out: dict[str, pd.DataFrame] = {}
    covered: list[str] = []
    for tv_symbol, original in bars_by_tv.items():
        if original is None or original.empty:
            out[tv_symbol] = original
            continue
        bars = original.copy()
        key = _symbol_key(tv_symbol, market)
        symbol_rows = (
            usable[usable["_symbol_key"] == key]
            if "_symbol_key" in usable.columns
            else usable.iloc[0:0]
        )
        target_index = pd.DatetimeIndex(pd.to_datetime(bars.index))
        bar_is_intraday = (
            intraday if intraday is not None else _is_intraday_index(target_index)
        )
        has_coverage = False
        for field in requested:
            existing = (
                pd.to_numeric(bars[field], errors="coerce")
                if field in bars.columns
                else pd.Series(float("nan"), index=bars.index, dtype=float)
            )
            if field not in symbol_rows.columns or symbol_rows.empty:
                bars[field] = existing
                continue
            if bar_is_intraday:
                aligned = _align_intraday_field(
                    symbol_rows,
                    field,
                    target_index,
                    max_ffill_days=max_ffill_days,
                )
            else:
                aligned = _align_daily_field(
                    symbol_rows,
                    field,
                    target_index,
                    market=market,
                    max_ffill_days=max_ffill_days,
                    lag_eod=lag_daily_eod,
                )
            aligned.index = bars.index
            bars[field] = aligned.combine_first(existing)
            has_coverage = has_coverage or bool(aligned.notna().any())
        if has_coverage:
            covered.append(tv_symbol)
        out[tv_symbol] = bars
    return OptionsJoinResult(
        bars_by_tv=out,
        fields=requested,
        covered_symbols=tuple(sorted(covered)),
        panel_rows=len(usable),
    )


def merge_referenced_options(
    bars_by_tv: dict[str, pd.DataFrame],
    *,
    market: str,
    entry_ast: Node,
    exit_ast: Node | None,
    warnings: list[str],
    max_ffill_days: int = 0,
    interval: str | None = None,
    entry_order_type: str | None = None,
) -> dict[str, pd.DataFrame]:
    fields = referenced_options_fields(entry_ast, exit_ast)
    if not fields:
        return bars_by_tv
    intraday = True if (interval is not None and interval != "1d") else None
    result = merge_options_into_bars(
        bars_by_tv,
        market=market,
        fields=fields,
        max_ffill_days=max_ffill_days,
        intraday=intraday,
        lag_daily_eod=entry_order_type == "moc",
    )
    covered = len(result.covered_symbols)
    total = len(
        [
            frame
            for frame in bars_by_tv.values()
            if frame is not None and not frame.empty
        ]
    )
    field_note = ", ".join(result.fields)
    if covered == 0:
        warnings.append(
            f"options panel has no point-in-time coverage for [{field_note}]; "
            "affected entry/exit comparisons evaluate false"
        )
    else:
        warnings.append(
            f"options panel joined point-in-time fields [{field_note}] for "
            f"{covered}/{total} ticker(s); uncovered dates remain NaN"
        )
    return result.bars_by_tv


__all__ = [
    "OPTION_EXPRESSION_FIELDS",
    "OptionsJoinResult",
    "merge_options_into_bars",
    "merge_referenced_options",
    "referenced_options_fields",
]
