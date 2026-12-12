from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _preview_warning(symbols: list[str], template: str) -> str:
    preview = ", ".join(sorted(symbols)[:5])
    more = "" if len(symbols) <= 5 else f" (+{len(symbols) - 5} more)"
    return template.format(count=len(symbols), preview=f"{preview}{more}")


@dataclass(frozen=True)
class _RollingCandidateMatrices:
    signal_mat: pd.DataFrame
    lookback_ok_mat: pd.DataFrame
    filter_mat: pd.DataFrame | None
    dollar_vol_mat: pd.DataFrame
    close_mat: pd.DataFrame
    volume_mat: pd.DataFrame
    bar_idx_mat: pd.DataFrame
    rank_score_mat: pd.DataFrame | None
    tickers: tuple[str, ...]
    row_by_day: dict[pd.Timestamp, int]
    col_by_ticker: dict[str, int]
    signal_np: np.ndarray
    lookback_ok_np: np.ndarray
    filter_np: np.ndarray | None
    dollar_vol_np: np.ndarray
    close_np: np.ndarray
    volume_np: np.ndarray
    bar_idx_np: np.ndarray
    rank_score_np: np.ndarray | None
    min_score: float | None = None
    bar_age_np: np.ndarray | None = None
    max_stale_sessions: int = 0


def _bar_age_block(bar_idx: np.ndarray) -> np.ndarray:
    n_days = bar_idx.shape[0]
    rows = np.arange(n_days)[:, None]
    fresh = np.empty(bar_idx.shape, dtype=bool)
    if n_days:
        fresh[0] = bar_idx[0] >= 0
        fresh[1:] = bar_idx[1:] > bar_idx[:-1]
    last_fresh = np.maximum.accumulate(np.where(fresh, rows, -1), axis=0)
    return np.where(last_fresh >= 0, rows - last_fresh, n_days)


def _carry_stale_rows(
    block: np.ndarray, bar_age: np.ndarray, max_stale_sessions: int
) -> np.ndarray:
    carry = (bar_age > 0) & (bar_age <= max_stale_sessions)
    if not carry.any():
        return block
    source = np.arange(block.shape[0])[:, None] - np.where(carry, bar_age, 0)
    return np.where(carry, np.take_along_axis(block, source, axis=0), block)


def _sector_neutralize_scores(
    rank_score_mat: pd.DataFrame,
    sector_by_tv: dict[str, str],
) -> pd.DataFrame:
    if rank_score_mat.empty:
        return rank_score_mat
    sectors = {
        col: sector_by_tv.get(col) or "UNKNOWN" for col in rank_score_mat.columns
    }
    finite_scores = rank_score_mat.where(
        np.isfinite(rank_score_mat.to_numpy(dtype=float))
    )
    transposed = finite_scores.T
    sector_codes = transposed.index.map(sectors)
    mu = transposed.groupby(sector_codes, sort=False).transform("mean")
    centered = transposed - mu
    var = centered.pow(2).groupby(sector_codes, sort=False).transform("mean")
    sigma = var.pow(0.5)
    zscore = centered / sigma
    zscore = zscore.mask(~(sigma > 0), 0.0)
    zscore = zscore.mask(transposed.isna(), np.nan)
    return zscore.T.reindex(index=rank_score_mat.index, columns=rank_score_mat.columns)


def _comparable_ticks(index: pd.Index, like: pd.DatetimeIndex) -> np.ndarray | None:
    if (
        isinstance(index, pd.DatetimeIndex)
        and isinstance(index.dtype, np.dtype)
        and index.dtype == like.dtype
        and index.is_monotonic_increasing
    ):
        return index.to_numpy().view("i8")
    return None


def _master_ticks(master_ix: pd.DatetimeIndex) -> np.ndarray | None:
    if isinstance(master_ix.dtype, np.dtype):
        return master_ix.to_numpy().view("i8")
    return None


def _exact_positions(
    index: pd.Index,
    master_ix: pd.DatetimeIndex,
    master_ticks: np.ndarray | None,
) -> np.ndarray:
    ticks = _comparable_ticks(index, master_ix) if master_ticks is not None else None
    if ticks is None or master_ticks is None:
        return index.get_indexer(master_ix)
    if ticks.size == 0:
        return np.full(master_ticks.size, -1, dtype=np.intp)
    positions = np.minimum(np.searchsorted(ticks, master_ticks), ticks.size - 1)
    return np.where(ticks[positions] == master_ticks, positions, -1)


def _last_positions(
    index: pd.Index,
    master_ix: pd.DatetimeIndex,
    master_ticks: np.ndarray | None,
) -> np.ndarray:
    ticks = _comparable_ticks(index, master_ix) if master_ticks is not None else None
    if ticks is None or master_ticks is None:
        return index.searchsorted(master_ix, side="right") - 1
    return np.searchsorted(ticks, master_ticks, side="right") - 1


def _lagged_rolling_means(values: list[np.ndarray], window: int) -> list[np.ndarray]:
    if not values:
        return []
    padded = np.full((max(len(v) for v in values), len(values)), np.nan)
    for column, v in enumerate(values):
        padded[: len(v), column] = np.where(np.isfinite(v), v, np.nan)
    rolled = (
        pd.DataFrame(padded, copy=False)
        .shift(1)
        .rolling(window, min_periods=window)
        .mean()
        .to_numpy()
    )
    return [rolled[: len(v), column] for column, v in enumerate(values)]


def _float_values(column: pd.Series) -> np.ndarray:
    if isinstance(column.dtype, np.dtype):
        return column.to_numpy(dtype=float)
    return column.astype(float).to_numpy()


def _signal_mask_matrix(
    signals_by_tv: Mapping[str, pd.Series | np.ndarray],
    bars_by_tv: dict[str, pd.DataFrame],
    master_ix: pd.DatetimeIndex,
    valid_tickers: list[str],
) -> pd.DataFrame:
    return pd.DataFrame(
        _signal_mask_block(signals_by_tv, bars_by_tv, master_ix, valid_tickers),
        index=master_ix,
        columns=valid_tickers,
        copy=False,
    )


def _signal_mask_block(
    signals_by_tv: Mapping[str, pd.Series | np.ndarray],
    bars_by_tv: dict[str, pd.DataFrame],
    master_ix: pd.DatetimeIndex,
    valid_tickers: list[str],
) -> np.ndarray:
    n_days = len(master_ix)
    n_tickers = len(valid_tickers)
    block = np.zeros((n_days, n_tickers), dtype=bool)
    master_ticks = _master_ticks(master_ix)
    for column, tv in enumerate(valid_tickers):
        signal = signals_by_tv.get(tv)
        if signal is None:
            continue
        if isinstance(signal, np.ndarray):
            index = bars_by_tv[tv].index
            if signal.dtype == bool:
                values = signal
            else:
                # Route a non-bool array through pandas rather than casting it,
                # so NaN reads as "no signal" exactly as it does for a Series.
                # A direct ``np.asarray(..., dtype=bool)`` maps NaN to True.
                values = (
                    pd.Series(signal).fillna(False).astype(bool).to_numpy(dtype=bool)
                )
            if len(values) != len(index):
                raise ValueError(
                    f"signal array for {tv} has {len(values)} values against "
                    f"{len(index)} bars"
                )
        else:
            index = signal.index
            if signal.dtype == np.dtype(bool):
                values = signal.to_numpy(dtype=bool)
            else:
                values = signal.fillna(False).astype(bool).to_numpy(dtype=bool)
        if len(values) == n_days and index.equals(master_ix):
            block[:, column] = values
            continue
        if not index.is_unique:
            block[:, column] = (
                pd.Series(values, index=index, copy=False)
                .reindex(master_ix)
                .fillna(False)
                .to_numpy(dtype=bool)
            )
            continue
        positions = _exact_positions(index, master_ix, master_ticks)
        found = positions >= 0
        block[found, column] = values[positions[found]]
    return block


def _build_rolling_candidate_matrices(
    bars_by_tv: dict[str, pd.DataFrame],
    entry_signals_by_tv: dict[str, pd.Series | np.ndarray],
    filter_signals_by_tv: dict[str, pd.Series],
    master_dates: list[pd.Timestamp],
    lookback_required: int,
    membership_added: dict[str, date] | None = None,
    membership_windows: tuple[tuple[str, date, date | None], ...] = (),
    dynamic_universe_size: int | None = None,
    dynamic_universe_lookback: int = 60,
    dynamic_universe_rebalance: str = "monthly",
    regime_allowed: pd.Series | None = None,
    earnings_blackout: dict[str, list[date]] | None = None,
    earnings_blackout_days: int | None = None,
    warnings: list[str] | None = None,
    *,
    sector_neutral: bool = False,
    sector_by_tv: dict[str, str] | None = None,
    require_next_bar: bool = True,
    min_score: float | None = None,
    max_stale_sessions: int = 0,
) -> _RollingCandidateMatrices:
    master_ix = pd.DatetimeIndex(master_dates)
    valid_tickers = [
        tv for tv, bars in bars_by_tv.items() if bars is not None and not bars.empty
    ]
    signal_np = _signal_mask_block(
        entry_signals_by_tv, bars_by_tv, master_ix, valid_tickers
    )
    master_ticks = _master_ticks(master_ix)
    n_days = len(master_ix)
    n_tickers = len(valid_tickers)
    bar_idx_np = np.empty((n_days, n_tickers), dtype=np.int64)
    for j, tv in enumerate(valid_tickers):
        pos = _last_positions(bars_by_tv[tv].index, master_ix, master_ticks)
        bar_idx_np[:, j] = np.where(pos < 0, -1, pos)
    bar_age_np: np.ndarray | None = None
    if max_stale_sessions > 0:
        bar_age_np = _bar_age_block(bar_idx_np)
        signal_np = _carry_stale_rows(signal_np, bar_age_np, max_stale_sessions)
    col_by_ticker = {tv: j for j, tv in enumerate(valid_tickers)}
    if membership_added:
        for tv, added in membership_added.items():
            column = col_by_ticker.get(tv)
            if column is not None:
                signal_np[np.asarray(master_ix < pd.Timestamp(added)), column] = False
    if membership_windows:
        membership_mask = np.zeros(signal_np.shape, dtype=bool)
        for tv, effective_from, effective_to in membership_windows:
            column = col_by_ticker.get(tv)
            if column is None:
                continue
            eligible = np.asarray(master_ix >= pd.Timestamp(effective_from))
            if effective_to is not None:
                eligible &= np.asarray(master_ix < pd.Timestamp(effective_to))
            membership_mask[eligible, column] = True
        signal_np &= membership_mask
    if regime_allowed is not None:
        allowed = (
            regime_allowed.reindex(master_ix, method="ffill").fillna(False).astype(bool)
        )
        signal_np[~allowed.to_numpy(dtype=bool), :] = False
    if (
        earnings_blackout is not None
        and earnings_blackout_days is not None
        and earnings_blackout_days >= 0
        and signal_np.size
    ):
        day_ord = master_ix.map(pd.Timestamp.toordinal).to_numpy(dtype=np.int64)
        missing_earnings: list[str] = []
        gated_tickers = 0
        for tv in valid_tickers:
            edates = earnings_blackout.get(tv) or []
            if not edates:
                missing_earnings.append(tv)
                continue
            gated_tickers += 1
            ed_ord = np.fromiter(
                (pd.Timestamp(d).toordinal() for d in edates),
                dtype=np.int64,
                count=len(edates),
            )
            diffs = ed_ord[None, :] - day_ord[:, None]
            in_blackout = ((diffs >= 0) & (diffs <= earnings_blackout_days)).any(axis=1)
            signal_np[in_blackout, col_by_ticker[tv]] = False
        if gated_tickers and warnings is not None:
            warnings.append(
                "earnings blackout uses realized event dates without schedule "
                "publication timestamps; pre-event gating assumes announcement "
                "dates were known in advance"
            )
        if missing_earnings and warnings is not None:
            warnings.append(
                _preview_warning(
                    missing_earnings,
                    "earnings blackout active but {count} ticker(s) lack earnings "
                    "dates; not gated: {preview}",
                )
            )
    filter_mat: pd.DataFrame | None
    if filter_signals_by_tv:
        filter_block = _signal_mask_block(
            filter_signals_by_tv, bars_by_tv, master_ix, valid_tickers
        )
        if bar_age_np is not None:
            filter_block = _carry_stale_rows(
                filter_block, bar_age_np, max_stale_sessions
            )
        filter_mat = pd.DataFrame(
            filter_block, index=master_ix, columns=valid_tickers, copy=False
        )
    else:
        filter_mat = None

    lookback_ok_np = np.empty((n_days, n_tickers), dtype=bool)
    close_np = np.empty((n_days, n_tickers), dtype=float)
    volume_np = np.empty((n_days, n_tickers), dtype=float)
    dollar_vol_np = np.empty((n_days, n_tickers), dtype=float)
    rank_score_np = np.full((n_days, n_tickers), np.nan, dtype=float)
    dynamic_score_np = (
        np.full((n_days, n_tickers), np.nan, dtype=float)
        if dynamic_universe_size is not None
        else None
    )
    any_score = False
    missing_score: list[str] = []
    later_session = np.arange(n_days) + 1 < n_days
    dollar_volumes = [
        _float_values(bars["dollar_volume"])
        if "dollar_volume" in bars.columns
        else _float_values(bars["close"]) * _float_values(bars["volume"])
        for bars in (bars_by_tv[tv] for tv in valid_tickers)
    ]
    lagged_advs = (
        _lagged_rolling_means(dollar_volumes, dynamic_universe_lookback)
        if dynamic_universe_size is not None
        else None
    )
    anchor_ts = (
        _period_first_session(
            [bars_by_tv[tv].index for tv in valid_tickers],
            master_ix[0],
            dynamic_universe_rebalance,
        )
        if lagged_advs is not None and n_days
        else None
    )
    anchor_scores = (
        np.full(n_tickers, np.nan, dtype=float) if anchor_ts is not None else None
    )
    session_ix: pd.DatetimeIndex | None = None
    master_session_rank: np.ndarray | None = None
    anchor_session_rank: int | None = None
    if lagged_advs is not None and max_stale_sessions > 0:
        session_ix = master_ix
        for tv in valid_tickers:
            session_ix = session_ix.union(pd.DatetimeIndex(bars_by_tv[tv].index))
        session_ix = session_ix.sort_values()
        master_session_rank = np.asarray(
            session_ix.searchsorted(master_ix, side="right")
        )
        if anchor_ts is not None:
            anchor_session_rank = int(session_ix.searchsorted(anchor_ts, side="right"))
    for column, tv in enumerate(valid_tickers):
        bars = bars_by_tv[tv]
        close = _float_values(bars["close"])
        volume = _float_values(bars["volume"])
        dollar_volume = dollar_volumes[column]
        pos = bar_idx_np[:, column]
        n = len(bars)
        has_bar = pos >= 0
        enough_history = (pos + 1 >= lookback_required + 1) & has_bar
        lookback_ok_np[:, column] = (
            (enough_history & (later_session | (pos + 1 < n)))
            if require_next_bar
            else enough_history
        )
        close_np[:, column] = np.where(has_bar, close[pos], np.nan)
        volume_np[:, column] = np.where(has_bar, volume[pos], np.nan)
        dollar_vol_np[:, column] = np.where(has_bar, dollar_volume[pos], np.nan)
        if lagged_advs is not None:
            lagged_adv = lagged_advs[column]
            assert dynamic_score_np is not None
            if max_stale_sessions > 0:
                assert session_ix is not None and master_session_rank is not None
                last_bar_stamps = bars.index.take(np.where(has_bar, pos, 0))
                bar_session_rank = session_ix.searchsorted(
                    last_bar_stamps, side="right"
                )
                still_listed = has_bar & (
                    (master_session_rank - bar_session_rank) <= max_stale_sessions
                )
            else:
                still_listed = (
                    _exact_positions(bars.index, master_ix, master_ticks) >= 0
                )
            dynamic_score_np[:, column] = np.where(
                still_listed, lagged_adv[pos], np.nan
            )
            if anchor_scores is not None and anchor_ts is not None:
                anchor_pos = int(bars.index.searchsorted(anchor_ts, side="right")) - 1
                if anchor_pos >= 0:
                    if max_stale_sessions > 0:
                        assert (
                            session_ix is not None and anchor_session_rank is not None
                        )
                        anchor_bar_rank = int(
                            session_ix.searchsorted(
                                bars.index[anchor_pos], side="right"
                            )
                        )
                        anchor_eligible = (
                            anchor_session_rank - anchor_bar_rank
                        ) <= max_stale_sessions
                    else:
                        anchor_eligible = bars.index[anchor_pos] == anchor_ts
                    if anchor_eligible:
                        anchor_scores[column] = lagged_adv[anchor_pos]
        if "rank_score" in bars.columns:
            any_score = True
            score = _float_values(bars["rank_score"])
            rank_score_np[:, column] = np.where(has_bar, score[pos], np.nan)
        else:
            missing_score.append(tv)

    if any_score and missing_score and warnings is not None:
        warnings.append(
            _preview_warning(
                missing_score,
                "factor ranking active but {count} ticker(s) lack a rank_score "
                "column; excluded from selection: {preview}",
            )
        )

    bar_idx_mat = pd.DataFrame(
        bar_idx_np, index=master_ix, columns=valid_tickers, copy=False
    )
    lookback_ok_mat = pd.DataFrame(
        lookback_ok_np, index=master_ix, columns=valid_tickers, copy=False
    )
    close_mat = pd.DataFrame(
        close_np, index=master_ix, columns=valid_tickers, copy=False
    )
    volume_mat = pd.DataFrame(
        volume_np, index=master_ix, columns=valid_tickers, copy=False
    )
    dollar_vol_mat = pd.DataFrame(
        dollar_vol_np, index=master_ix, columns=valid_tickers, copy=False
    )
    if dynamic_universe_size is not None:
        assert dynamic_score_np is not None
        dynamic_score_mat = pd.DataFrame(
            dynamic_score_np, index=master_ix, columns=valid_tickers, copy=False
        )
        signal_np &= _dynamic_eligibility_mask(
            dynamic_score_mat,
            size=dynamic_universe_size,
            rebalance=dynamic_universe_rebalance,
            anchor_scores=anchor_scores,
        ).to_numpy(dtype=bool)
    signal_mat = pd.DataFrame(
        signal_np, index=master_ix, columns=valid_tickers, copy=False
    )
    rank_score_mat = (
        pd.DataFrame(rank_score_np, index=master_ix, columns=valid_tickers, copy=False)
        if any_score
        else None
    )
    if sector_neutral and rank_score_mat is not None:
        sector_map = sector_by_tv or {}
        unknown = [
            tv
            for tv in rank_score_mat.columns
            if sector_map.get(tv, "UNKNOWN") == "UNKNOWN"
        ]
        if unknown and warnings is not None:
            warnings.append(
                _preview_warning(
                    unknown,
                    "sector neutralization: {count} ticker(s) mapped to UNKNOWN "
                    "sector: {preview}",
                )
            )
        sector_eligible = (
            signal_mat
            & lookback_ok_mat
            & pd.DataFrame(
                np.isfinite(close_np) & np.isfinite(dollar_vol_np),
                index=master_ix,
                columns=valid_tickers,
                copy=False,
            )
        )
        if filter_mat is not None:
            sector_eligible &= filter_mat
        rank_score_mat = _sector_neutralize_scores(
            rank_score_mat.where(sector_eligible), sector_map
        )
    final_rank_score_np = (
        rank_score_mat.to_numpy()
        if sector_neutral and rank_score_mat is not None
        else (rank_score_np if rank_score_mat is not None else None)
    )
    return _RollingCandidateMatrices(
        signal_mat=signal_mat,
        lookback_ok_mat=lookback_ok_mat,
        filter_mat=filter_mat,
        dollar_vol_mat=dollar_vol_mat,
        close_mat=close_mat,
        volume_mat=volume_mat,
        bar_idx_mat=bar_idx_mat,
        rank_score_mat=rank_score_mat,
        tickers=tuple(valid_tickers),
        row_by_day={ts: i for i, ts in enumerate(master_ix)},
        col_by_ticker=col_by_ticker,
        signal_np=signal_np,
        lookback_ok_np=lookback_ok_np,
        filter_np=filter_mat.to_numpy() if filter_mat is not None else None,
        dollar_vol_np=dollar_vol_np,
        close_np=close_np,
        volume_np=volume_np,
        bar_idx_np=bar_idx_np,
        rank_score_np=final_rank_score_np,
        min_score=min_score,
        bar_age_np=bar_age_np,
        max_stale_sessions=max_stale_sessions,
    )


_REBALANCE_FREQ = {"weekly": "W-FRI", "monthly": "M", "quarterly": "Q"}


def _period_first_session(
    indexes: list[pd.Index], window_start: pd.Timestamp, rebalance: str
) -> pd.Timestamp | None:
    freq = _REBALANCE_FREQ.get(rebalance)
    if freq is None:
        return None
    period_start = window_start.to_period(freq).start_time
    if not any(len(index) and index[0] < period_start for index in indexes):
        return None
    first: pd.Timestamp | None = None
    for index in indexes:
        lo = int(index.searchsorted(period_start, side="left"))
        if lo < len(index) and index[lo] < window_start:
            first = index[lo] if first is None else min(first, index[lo])
    return first


def _dynamic_eligibility_mask(
    scores: pd.DataFrame,
    *,
    size: int,
    rebalance: str,
    anchor_scores: np.ndarray | None = None,
) -> pd.DataFrame:
    mask = np.zeros(scores.shape, dtype=bool)
    if scores.empty:
        return pd.DataFrame(mask, index=scores.index, columns=scores.columns)
    if rebalance == "daily":
        rebalance_rows = np.arange(len(scores), dtype=int)
    else:
        freq = _REBALANCE_FREQ[rebalance]
        periods = pd.DatetimeIndex(scores.index).to_period(freq)
        rebalance_rows = np.flatnonzero(
            np.r_[True, periods[1:].to_numpy() != periods[:-1].to_numpy()]
        )
    raw = scores.to_numpy(dtype=float)
    period_ends = np.r_[rebalance_rows[1:], len(scores)]
    for row, period_end in zip(rebalance_rows, period_ends, strict=True):
        ranked = raw[row]
        if (
            row == 0
            and anchor_scores is not None
            and rebalance != "daily"
            and np.isfinite(anchor_scores).any()
        ):
            ranked = anchor_scores
        finite = np.flatnonzero(np.isfinite(ranked))
        if finite.size:
            order = np.argsort(-ranked[finite], kind="stable")
            mask[row:period_end, finite[order[:size]]] = True
    return pd.DataFrame(mask, index=scores.index, columns=scores.columns)


_PERCENTILE_SCALE = 100.0


def _setup_scores(values: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    scores = np.zeros(values.shape, dtype=float)
    cols = np.nonzero(eligible)[0]
    if cols.size == 0:
        return scores
    scores[cols] = _average_rank_pct(values[cols]) * _PERCENTILE_SCALE
    return scores


def _average_rank_pct(values: np.ndarray) -> np.ndarray:
    count = values.size
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    bounds = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1], True])
    starts, ends = bounds[:-1], bounds[1:]
    ranks = np.empty(count, dtype=float)
    ranks[order] = np.repeat((starts + 1 + ends) / 2.0, ends - starts)
    return ranks / count


def _apply_min_score(
    eligible: np.ndarray, setup_score: np.ndarray, min_score: float | None
) -> np.ndarray:
    if min_score is None:
        return eligible
    return eligible & (setup_score >= min_score)


def _drop_excluded(
    eligible: np.ndarray, col_by_ticker: dict[str, int], exclude: set[str]
) -> None:
    for ticker in exclude:
        col = col_by_ticker.get(ticker)
        if col is not None:
            eligible[col] = False


@dataclass(frozen=True)
class _DayRanking:
    row: int
    eligible_cols: np.ndarray
    order: np.ndarray
    dollar_vol: np.ndarray
    setup_score: np.ndarray


def _ranked_candidates_for_day(
    day: pd.Timestamp,
    matrices: _RollingCandidateMatrices,
    *,
    exclude: set[str],
) -> tuple[_DayRanking | None, list[str]]:
    warnings: list[str] = []
    row = matrices.row_by_day[day]
    eligible = matrices.signal_np[row] & matrices.lookback_ok_np[row]
    if matrices.filter_np is not None:
        eligible = eligible & matrices.filter_np[row]
    close = matrices.close_np[row]
    dollar_vol = matrices.dollar_vol_np[row]
    eligible = eligible & np.isfinite(close) & np.isfinite(dollar_vol)
    if matrices.rank_score_np is not None:
        rank_score = matrices.rank_score_np[row]
        eligible = eligible & np.isfinite(rank_score)
        setup_score = _setup_scores(rank_score, eligible)
        eligible = _apply_min_score(eligible, setup_score, matrices.min_score)
        _drop_excluded(eligible, matrices.col_by_ticker, exclude)
        eligible_cols = np.nonzero(eligible)[0]
        if eligible_cols.size == 0:
            return None, warnings
        order = np.lexsort((-dollar_vol[eligible_cols], -rank_score[eligible_cols]))
    else:
        setup_score = _setup_scores(dollar_vol, eligible)
        eligible = _apply_min_score(eligible, setup_score, matrices.min_score)
        _drop_excluded(eligible, matrices.col_by_ticker, exclude)
        eligible_cols = np.nonzero(eligible)[0]
        if eligible_cols.size == 0:
            return None, warnings
        order = np.argsort(-dollar_vol[eligible_cols], kind="stable")
    return (
        _DayRanking(
            row=row,
            eligible_cols=eligible_cols,
            order=order,
            dollar_vol=dollar_vol,
            setup_score=setup_score,
        ),
        warnings,
    )


def _materialize_candidate_rows(
    ranking: _DayRanking,
    matrices: _RollingCandidateMatrices,
    *,
    limit: int | None = None,
    offset: int = 0,
) -> list[dict]:
    rank_start = max(offset, 0)
    rank_end = None if limit is None or limit < 0 else rank_start + limit
    order = ranking.order[rank_start:rank_end]
    row = ranking.row
    rows: list[dict] = []
    for rank, col in enumerate(ranking.eligible_cols[order], start=rank_start + 1):
        rows.append(
            {
                "ticker": matrices.tickers[col],
                "signal_idx": int(matrices.bar_idx_np[row, col]),
                "as_of_close": float(matrices.close_np[row, col]),
                "as_of_volume": float(matrices.volume_np[row, col]),
                "as_of_dollar_vol": float(ranking.dollar_vol[col]),
                "rank": rank,
                "role": "active",
                "setup_score": float(ranking.setup_score[col]),
            }
        )
    return rows


def _candidate_rows_for_day(
    day: pd.Timestamp,
    matrices: _RollingCandidateMatrices,
    *,
    exclude: set[str],
    limit: int | None = None,
    offset: int = 0,
) -> tuple[list[dict], list[str]]:
    ranking, warnings = _ranked_candidates_for_day(day, matrices, exclude=exclude)
    if ranking is None:
        return [], warnings
    return (
        _materialize_candidate_rows(ranking, matrices, limit=limit, offset=offset),
        warnings,
    )
