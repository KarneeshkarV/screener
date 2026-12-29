from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, timedelta

import numpy as np
import pandas as pd

from screener.backtester.data import PriceFetcher
from screener.sector_rotation.catalogue import SectorGroup, SectorSelection
from screener.symbols import tv_to_yf


@dataclass(frozen=True)
class SectorRotationResult:
    selection: SectorSelection
    start: date
    end: date
    benchmark: str
    summary: pd.DataFrame
    members: pd.DataFrame
    curves: pd.DataFrame
    warnings: tuple[str, ...]


def _has_close(frame: pd.DataFrame | None) -> bool:
    return frame is not None and "close" in frame and not frame.empty


def _daily_values(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    dates = series.index
    if not isinstance(dates, pd.DatetimeIndex):
        dates = pd.DatetimeIndex(pd.to_datetime(dates))
    values.index = dates.tz_localize(None).normalize()
    if not values.index.is_unique:
        values = values[~values.index.duplicated(keep="last")]
    if not values.index.is_monotonic_increasing:
        values = values.sort_index()
    return values


def _usable_close(frame: pd.DataFrame | None) -> pd.Series:
    if frame is None or not _has_close(frame):
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    close = _daily_values(frame["close"])
    return close.where(np.isfinite(close) & (close > 0))


@dataclass(frozen=True)
class _MemberHistory:
    closes: dict[str, pd.Series]
    sessions: pd.DatetimeIndex

    def missing_sessions(
        self, benchmark_sessions: pd.DatetimeIndex, end: date
    ) -> list[pd.Timestamp]:
        start = self.sessions.searchsorted(benchmark_sessions[0])
        stop = self.sessions.searchsorted(pd.Timestamp(end), side="right")
        return list(self.sessions[start:stop].difference(benchmark_sessions))


def _member_history(
    selection: SectorSelection, prices: Mapping[str, pd.DataFrame]
) -> _MemberHistory:
    closes: dict[str, pd.Series] = {}
    sessions = pd.DatetimeIndex([])
    for group in selection.groups:
        for ticker in group.members:
            if ticker in closes:
                continue
            frame = prices.get(tv_to_yf(ticker, selection.catalogue.market))
            close = _usable_close(frame)
            closes[ticker] = close
            if close.empty:
                continue
            traded = close.notna().to_numpy()
            if frame is not None and "volume" in frame:
                values = _daily_values(frame["volume"]).to_numpy()
                traded = traded & np.isfinite(values) & (values > 0)
            sessions = sessions.union(pd.DatetimeIndex(close.index[traded]))
    return _MemberHistory(closes, sessions)


def _format_sessions(sessions: list[pd.Timestamp]) -> str:
    shown = ", ".join(session.date().isoformat() for session in sessions[:5])
    return shown + (f" and {len(sessions) - 5} more" if len(sessions) > 5 else "")


def _benchmark_window_sessions(
    close: pd.Series, start: date, end: date
) -> pd.DatetimeIndex:
    close = close.loc[: str(end)].dropna()
    anchors = close.index[close.index <= pd.Timestamp(start)]
    index = pd.DatetimeIndex(close.index)
    return index[index >= anchors[-1]] if len(anchors) else index[:0]


def build_sector_basket(
    closes: pd.DataFrame, *, minimum_coverage: float = 0.8
) -> tuple[pd.Series, pd.Series]:
    if not 0 < minimum_coverage <= 1 or closes.shape[1] == 0:
        raise ValueError("Sector rotation: coverage must be in (0, 1] with members")
    if not closes.index.is_monotonic_increasing or not closes.index.is_unique:
        raise ValueError("Sector rotation: basket sessions must be unique and sorted")
    closes = closes.astype(float).where(np.isfinite(closes) & (closes > 0))
    coverage = closes.notna().sum(axis=1) / closes.shape[1]
    curve = np.full(len(closes), np.nan)
    if closes.empty or coverage.iloc[0] < minimum_coverage:
        return pd.Series(curve, index=closes.index), coverage

    prices = closes.to_numpy()
    covered = coverage.to_numpy() >= minimum_coverage
    dates = pd.DatetimeIndex(closes.index)
    months = dates.year * 12 + dates.month
    changes = np.flatnonzero(months[1:] != months[:-1]) + 1
    curve[0] = 100.0
    unscaled_value = 1.0
    first = 1
    for stop in np.append(changes, len(prices)):
        if stop == first:
            continue
        previous = prices[first - 1]
        held = np.isfinite(previous)
        units = (unscaled_value / int(held.sum())) / previous[held]
        marks = prices[first:stop, held]
        missing = np.flatnonzero(~covered[first:stop] | np.isnan(marks).any(axis=1))
        count = int(missing[0]) if missing.size else len(marks)
        values = np.ascontiguousarray(marks[:count] * units).sum(axis=1)
        curve[first : first + count] = values * 100.0
        if missing.size:
            break
        unscaled_value = float(values[-1])
        first = stop
    return pd.Series(curve, index=closes.index), coverage


def _return_percent(close: pd.Series) -> float:
    if len(close) < 2 or close.isna().any():
        return float("nan")
    return float((close.iloc[-1] / close.iloc[0] - 1.0) * 100.0)


def _member_metrics(
    group: SectorGroup, histories: pd.DataFrame, window: pd.DataFrame
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for ticker in group.members:
        values = window[ticker]
        history = histories[ticker].loc[: window.index[-1]]
        latest = float(values.iloc[-1])
        row: dict[str, object] = {
            "group_id": group.id,
            "ticker": ticker,
            "return_pct": _return_percent(values),
            "coverage_pct": float(values.notna().mean() * 100),
            "latest_close": latest,
        }
        for days in (50, 200):
            average = history.rolling(days, min_periods=days).mean().iloc[-1]
            row[f"above_sma{days}"] = (
                bool(latest > average)
                if pd.notna(latest) and pd.notna(average)
                else None
            )
        rows.append(row)
    return rows


def compute_sector_rotation(
    selection: SectorSelection,
    prices: Mapping[str, pd.DataFrame],
    *,
    start: date,
    end: date,
    benchmark: str | None = None,
    minimum_coverage: float = 0.8,
) -> SectorRotationResult:
    benchmark = benchmark or selection.catalogue.benchmark
    return _compute_sector_rotation(
        selection,
        _member_history(selection, prices),
        _usable_close(prices.get(benchmark)),
        start=start,
        end=end,
        benchmark=benchmark,
        minimum_coverage=minimum_coverage,
    )


def _compute_sector_rotation(
    selection: SectorSelection,
    member_history: _MemberHistory,
    benchmark_close: pd.Series,
    *,
    start: date,
    end: date,
    benchmark: str,
    minimum_coverage: float,
) -> SectorRotationResult:
    if start >= end:
        raise ValueError("Sector rotation: start must be before end")
    if not 0 < minimum_coverage <= 1:
        raise ValueError("Sector rotation: minimum coverage must be in (0, 1]")
    if not selection.groups:
        raise ValueError("Sector rotation: at least one group is required")
    benchmark_close = benchmark_close.loc[str(start - timedelta(days=400)) : str(end)]
    if benchmark_close.empty:
        raise ValueError("Sector rotation: benchmark prices are missing or invalid")
    anchors = benchmark_close.index[benchmark_close.index <= pd.Timestamp(start)]
    if len(anchors) == 0:
        raise ValueError(
            "Sector rotation: benchmark does not cover the requested start"
        )
    anchor = anchors[-1]
    benchmark_window = benchmark_close.loc[anchor:]
    if benchmark_window.isna().any():
        raise ValueError(
            "Sector rotation: benchmark prices are missing or invalid in the analysis window"
        )
    missing_sessions = member_history.missing_sessions(
        pd.DatetimeIndex(benchmark_window.index), end
    )
    warnings = [selection.catalogue.membership_note]
    if missing_sessions:
        warnings.append(
            f"Benchmark {benchmark} has no price for "
            f"{len(missing_sessions)} session(s) where member stocks traded "
            f"({_format_sessions(missing_sessions)}); its last close was carried "
            "forward on those sessions."
        )
        benchmark_close = benchmark_close.reindex(
            benchmark_close.index.union(missing_sessions)
        ).ffill()
        benchmark_window = benchmark_close.loc[anchor:]
    if len(benchmark_window) < 2:
        raise ValueError("Sector rotation: fewer than two benchmark sessions")
    if (pd.Timestamp(start) - anchor).days > 7:
        raise ValueError(
            "Sector rotation: benchmark start is stale by more than seven days"
        )
    if (pd.Timestamp(end) - benchmark_window.index[-1]).days > 7:
        raise ValueError(
            "Sector rotation: benchmark end is stale by more than seven days"
        )
    if start < selection.catalogue.observed_on:
        warnings.append(
            "Historical view uses current curated members and has survivorship bias."
        )
    basket_curves = {"benchmark": benchmark_window / benchmark_window.iloc[0] * 100}
    benchmark_return = _return_percent(benchmark_window)
    summary_rows: list[dict[str, object]] = []
    member_rows: list[dict[str, object]] = []
    for group in selection.groups:
        histories = pd.DataFrame(
            {
                ticker: member_history.closes[ticker].reindex(benchmark_close.index)
                for ticker in group.members
            },
            index=benchmark_close.index,
        )
        window = histories.loc[anchor:]
        curve, coverage = build_sector_basket(window, minimum_coverage=minimum_coverage)
        basket_curves[group.id] = curve
        group_return = _return_percent(curve)
        members = _member_metrics(group, histories, window)
        member_rows.extend(members)
        status = "ok" if pd.notna(group_return) else "insufficient_data"
        row: dict[str, object] = {
            "group_id": group.id,
            "group": group.name,
            "parent": group.parent,
            "kind": group.kind,
            "market": selection.catalogue.market,
            "description": group.description,
            "drivers": "; ".join(group.drivers),
            "risks": "; ".join(group.risks),
            "notes": group.notes,
            "sources": "; ".join(group.sources),
            "start": anchor.date().isoformat(),
            "end": benchmark_window.index[-1].date().isoformat(),
            "return_pct": group_return,
            "benchmark_return_pct": benchmark_return,
            "excess_return_pp": group_return - benchmark_return,
            "relative_strength_pct": (
                ((1 + group_return / 100) / (1 + benchmark_return / 100) - 1) * 100
            ),
            "members": len(group.members),
            "priced_members": int(window.iloc[-1].notna().sum()),
            "minimum_coverage_pct": float(coverage.min() * 100),
            "status": status,
            "concentrated": len(group.members) < 3,
        }
        for days in (50, 200):
            available = [
                member[f"above_sma{days}"]
                for member in members
                if member[f"above_sma{days}"] is not None
            ]
            row[f"breadth_sma{days}_pct"] = (
                sum(bool(value) for value in available) / len(available) * 100
                if available
                else float("nan")
            )
            row[f"breadth_sma{days}_members"] = len(available)
        summary_rows.append(row)
    summary = (
        pd.DataFrame(summary_rows)
        .sort_values(
            ["excess_return_pp", "group_id"],
            ascending=[False, True],
            na_position="last",
        )
        .reset_index(drop=True)
    )
    summary.insert(
        0,
        "rank",
        summary["excess_return_pp"].rank(ascending=False, method="min").astype("Int64"),
    )
    incomplete = int((summary.status != "ok").sum())
    if incomplete:
        warnings.append(
            f"{incomplete} group(s) unranked because coverage or held prices are missing."
        )
    warnings.append("Baskets with fewer than three selected members are concentrated.")
    return SectorRotationResult(
        selection,
        anchor.date(),
        benchmark_window.index[-1].date(),
        benchmark,
        summary,
        pd.DataFrame(member_rows),
        pd.DataFrame(basket_curves),
        tuple(warnings),
    )


def fetch_sector_rotation(
    selection: SectorSelection,
    fetcher: PriceFetcher,
    *,
    start: date,
    end: date,
    benchmark: str | None = None,
    minimum_coverage: float = 0.8,
    fallback: PriceFetcher | None = None,
) -> SectorRotationResult:
    benchmark = benchmark or selection.catalogue.benchmark
    tickers = sorted(
        {
            tv_to_yf(ticker, selection.catalogue.market)
            for group in selection.groups
            for ticker in group.members
        }
        | {benchmark}
    )
    prices = fetcher.fetch(tickers, start - timedelta(days=400), end)
    fallback_warnings: list[str] = []
    empty = [ticker for ticker in tickers if not _has_close(prices.get(ticker))]
    if empty and fallback is not None:
        replacements = fallback.fetch(empty, start - timedelta(days=400), end)
        recovered = [ticker for ticker in empty if _has_close(replacements.get(ticker))]
        prices = {**prices, **{ticker: replacements[ticker] for ticker in recovered}}
        if recovered:
            fallback_warnings.append(
                f"yfinance returned no prices for {len(recovered)} ticker(s); "
                f"FMP history was used for the entire ticker: {', '.join(recovered)}."
            )
        empty = [ticker for ticker in empty if ticker not in recovered]
    if empty:
        fallback_warnings.append(
            f"No prices for {len(empty)} ticker(s)"
            + ("" if fallback is not None else " and FMP_API_KEY is not set")
            + f": {', '.join(empty)}."
        )
    benchmark_close = _usable_close(prices.get(benchmark)).loc[: str(end)]
    if not benchmark_close.empty:
        start = benchmark_close.index[-1].date() - (end - start)
    fallback_warning: str | None = None
    member_history = _member_history(selection, prices)
    sessions = _benchmark_window_sessions(benchmark_close, start, end)
    missing = member_history.missing_sessions(sessions, end) if len(sessions) else []
    if missing and fallback is None:
        fallback_warning = (
            f"Benchmark {benchmark}: FMP fallback not tried because FMP_API_KEY "
            "is not set."
        )
    elif missing and fallback is not None:
        fallback_warning = (
            f"Benchmark {benchmark}: FMP fallback does not cover the missing "
            "session(s), so the primary provider history was kept."
        )
        replacement = fallback.fetch([benchmark], start - timedelta(days=400), end).get(
            benchmark
        )
        replacement_close = _usable_close(replacement)
        replacement_sessions = _benchmark_window_sessions(replacement_close, start, end)
        if (
            replacement is not None
            and len(replacement_sessions)
            and replacement_sessions[0] <= sessions[0]
            and replacement_sessions[-1] >= sessions[-1]
            and not member_history.missing_sessions(replacement_sessions, end)
        ):
            benchmark_close = replacement_close
            if any(
                tv_to_yf(t, selection.catalogue.market) == benchmark
                for t in member_history.closes
            ):
                member_history = _member_history(
                    selection, {**prices, benchmark: replacement}
                )
            fallback_warning = (
                f"Benchmark {benchmark}: the primary provider has no price for "
                f"{len(missing)} session(s) where member stocks traded "
                f"({_format_sessions(missing)}); FMP history was used for the "
                "entire benchmark."
            )
    result = _compute_sector_rotation(
        selection,
        member_history,
        benchmark_close,
        start=start,
        end=end,
        benchmark=benchmark,
        minimum_coverage=minimum_coverage,
    )
    if fallback_warning is not None:
        fallback_warnings.append(fallback_warning)
    if not fallback_warnings:
        return result
    return replace(result, warnings=(*result.warnings, *fallback_warnings))
