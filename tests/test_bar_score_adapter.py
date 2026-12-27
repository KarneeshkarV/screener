from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import date

import numpy as np
import pandas as pd
import pytest

import screener.backtester.data as backtester_data
from screener.backtester.data import YFinancePriceFetcher, _save_cache
from screener.factors import get_price_score, score_bars
from screener.providers import StaleDataError
from screener.scoring import OUTPUT_SCORE_COLUMN
from screener.scoring import bar_scores as bar_scores_module
from screener.scoring.bar_scores import apply_bar_score, bar_scores_for_tickers

_LOGGER_NAME = "screener.scoring.bar_scores"
_MARKET = "india"
_SPEC = get_price_score("momentum_12_1")
_INDEX = pd.bdate_range("2022-01-03", periods=320)
_AS_OF = _INDEX[-1].date()


def _bars(
    start: float, daily_growth: float, periods: int = len(_INDEX)
) -> pd.DataFrame:
    index = _INDEX[-periods:]
    close = pd.Series(
        start * (1.0 + daily_growth) ** np.arange(periods, dtype=float), index=index
    )
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": pd.Series(1_000_000.0, index=index),
        }
    )


class _FakeFetcher:
    def __init__(self, data: dict[str, pd.DataFrame]) -> None:
        self._data = data
        self.requested: list[list[str]] = []

    def fetch(
        self, tickers: Iterable[str], start: date, end: date
    ) -> dict[str, pd.DataFrame]:
        symbols = list(tickers)
        self.requested.append(symbols)
        return {s: self._data.get(s, pd.DataFrame()) for s in symbols}


def _rows(*tv_tickers: str) -> pd.DataFrame:
    return pd.DataFrame([{"ticker": tv, "name": tv} for tv in tv_tickers])


def test_partial_price_outage_warns_and_names_the_count(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fetcher = _FakeFetcher({"ALPHA.NS": _bars(100.0, 0.002)})
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        scores = bar_scores_for_tickers(
            ["NSE:ALPHA", "NSE:BETA", "NSE:GAMMA"],
            _SPEC,
            market=_MARKET,
            as_of=_AS_OF,
            fetcher=fetcher,
        )

    assert not np.isnan(scores["NSE:ALPHA"])
    assert np.isnan(scores["NSE:BETA"]) and np.isnan(scores["NSE:GAMMA"])
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "2/3" in warnings[0].getMessage()
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_total_price_outage_is_logged_at_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fetcher = _FakeFetcher({})
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        scores = bar_scores_for_tickers(
            ["NSE:ALPHA", "NSE:BETA"],
            _SPEC,
            market=_MARKET,
            as_of=_AS_OF,
            fetcher=fetcher,
        )

    assert all(np.isnan(v) for v in scores.values())
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    message = errors[0].getMessage()
    assert "2/2" in message
    assert "outage" in message


def test_short_history_is_not_reported_as_a_fetch_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fetcher = _FakeFetcher(
        {
            "ALPHA.NS": _bars(100.0, 0.002),
            "BETA.NS": _bars(50.0, 0.001, periods=60),
        }
    )
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        scores = bar_scores_for_tickers(
            ["NSE:ALPHA", "NSE:BETA"],
            _SPEC,
            market=_MARKET,
            as_of=_AS_OF,
            fetcher=fetcher,
        )

    assert np.isnan(scores["NSE:BETA"])
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    infos = [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(infos) == 1
    assert "1/2" in infos[0].getMessage()


def test_a_frame_without_a_close_column_counts_as_no_price_data(
    caplog: pytest.LogCaptureFixture,
) -> None:
    broken = _bars(100.0, 0.002).drop(columns=["close"])
    fetcher = _FakeFetcher({"ALPHA.NS": broken})
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        scores = bar_scores_for_tickers(
            ["NSE:ALPHA"], _SPEC, market=_MARKET, as_of=_AS_OF, fetcher=fetcher
        )

    assert np.isnan(scores["NSE:ALPHA"])
    assert [r for r in caplog.records if r.levelno == logging.ERROR]


def test_unscored_rows_are_still_dropped_after_an_outage(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fetcher = _FakeFetcher({"ALPHA.NS": _bars(100.0, 0.002)})
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        scored = apply_bar_score(
            _rows("NSE:ALPHA", "NSE:BETA"),
            _SPEC,
            market=_MARKET,
            output_column=OUTPUT_SCORE_COLUMN,
            as_of=_AS_OF,
            fetcher=fetcher,
        )

    assert scored["ticker"].tolist() == ["NSE:ALPHA"]
    assert [r for r in caplog.records if r.levelno == logging.WARNING]


def test_a_fully_scored_scan_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    fetcher = _FakeFetcher(
        {"ALPHA.NS": _bars(100.0, 0.002), "BETA.NS": _bars(80.0, 0.001)}
    )
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        bar_scores_for_tickers(
            ["NSE:ALPHA", "NSE:BETA"],
            _SPEC,
            market=_MARKET,
            as_of=_AS_OF,
            fetcher=fetcher,
        )

    assert [r for r in caplog.records if r.name == _LOGGER_NAME] == []


def test_setup_score_is_the_percentile_of_the_raw_recipe_value() -> None:
    fetcher = _FakeFetcher(
        {"ALPHA.NS": _bars(100.0, 0.002), "BETA.NS": _bars(80.0, 0.001)}
    )
    scored = apply_bar_score(
        _rows("NSE:ALPHA", "NSE:BETA"),
        _SPEC,
        market=_MARKET,
        output_column=OUTPUT_SCORE_COLUMN,
        as_of=_AS_OF,
        fetcher=fetcher,
    ).set_index("ticker")

    raw_alpha = float(score_bars(_SPEC, _bars(100.0, 0.002)).iloc[-1])
    raw_beta = float(score_bars(_SPEC, _bars(80.0, 0.001)).iloc[-1])
    assert raw_alpha > raw_beta > 0
    assert scored.loc["NSE:ALPHA", "mom_12_1"] == pytest.approx(raw_alpha)
    assert scored.loc["NSE:BETA", "mom_12_1"] == pytest.approx(raw_beta)
    assert scored.loc["NSE:ALPHA", OUTPUT_SCORE_COLUMN] == pytest.approx(100.0)
    assert scored.loc["NSE:BETA", OUTPUT_SCORE_COLUMN] == pytest.approx(50.0)


def test_non_positive_momentum_is_dropped_before_the_percentile() -> None:
    fetcher = _FakeFetcher(
        {"WIN.NS": _bars(100.0, 0.002), "LOSE.NS": _bars(100.0, -0.001)}
    )
    scored = apply_bar_score(
        _rows("NSE:WIN", "NSE:LOSE"),
        _SPEC,
        market=_MARKET,
        output_column=OUTPUT_SCORE_COLUMN,
        as_of=_AS_OF,
        fetcher=fetcher,
    )

    assert scored["ticker"].tolist() == ["NSE:WIN"]
    assert float(scored["mom_12_1"].iloc[0]) > 0
    assert scored[OUTPUT_SCORE_COLUMN].iloc[0] == pytest.approx(100.0)


@pytest.fixture
def adjustment_probe(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def _fake_builder(**kwargs: object) -> _FakeFetcher:
        calls.append(kwargs)
        adjusted = bool(kwargs.get("auto_adjust"))
        return _FakeFetcher({"ALPHA.NS": _bars(100.0, 0.002 if adjusted else 0.001)})

    monkeypatch.setattr(backtester_data, "build_price_fetcher", _fake_builder)
    return calls


def test_default_adjustment_states_the_screens_assumption(
    adjustment_probe: list[dict[str, object]],
) -> None:
    assert bar_scores_module.DEFAULT_PRICE_ADJUSTMENT == "full"
    bar_scores_for_tickers(["NSE:ALPHA"], _SPEC, market=_MARKET, as_of=_AS_OF)
    assert adjustment_probe[0]["auto_adjust"] is True


@pytest.mark.parametrize(
    ("price_adjustment", "auto_adjust"),
    [("full", True), ("splits_only", False), ("none", False)],
)
def test_adjustment_maps_to_auto_adjust_exactly_as_the_backtester_does(
    adjustment_probe: list[dict[str, object]],
    price_adjustment: str,
    auto_adjust: bool,
) -> None:
    bar_scores_for_tickers(
        ["NSE:ALPHA"],
        _SPEC,
        market=_MARKET,
        as_of=_AS_OF,
        price_adjustment=price_adjustment,
    )
    assert adjustment_probe[0]["auto_adjust"] is auto_adjust


def test_strict_refresh_is_forwarded_to_the_price_fetcher(
    adjustment_probe: list[dict[str, object]],
) -> None:
    bar_scores_for_tickers(
        ["NSE:ALPHA"],
        _SPEC,
        market=_MARKET,
        as_of=_AS_OF,
        refresh=True,
        strict=True,
    )
    assert adjustment_probe[0]["refresh"] is True
    assert adjustment_probe[0]["strict"] is True


def test_strict_and_refresh_default_off_on_the_price_fetcher(
    adjustment_probe: list[dict[str, object]],
) -> None:
    bar_scores_for_tickers(["NSE:ALPHA"], _SPEC, market=_MARKET, as_of=_AS_OF)
    assert adjustment_probe[0]["refresh"] is False
    assert adjustment_probe[0]["strict"] is False


def test_bar_scores_strict_refresh_raises_instead_of_ranking_on_cache(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yfinance as yf

    cached = _bars(100.0, 0.002)
    _save_cache(YFinancePriceFetcher()._cache_key("ALPHA.NS"), cached, tmp_path)
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(backtester_data, "_retry_sleep", lambda seconds: None)

    def _builder(**kwargs: object) -> YFinancePriceFetcher:
        return YFinancePriceFetcher(cache_dir=tmp_path, **kwargs)

    monkeypatch.setattr(backtester_data, "build_price_fetcher", _builder)

    with pytest.raises(
        StaleDataError, match="strict refresh could not refresh bars for"
    ) as caught:
        bar_scores_for_tickers(
            ["NSE:ALPHA"],
            _SPEC,
            market=_MARKET,
            as_of=_AS_OF,
            refresh=True,
            strict=True,
        )

    last_bar = cached.index.max().date()
    age_days = (_AS_OF - last_bar).days
    assert (
        f"ALPHA.NS (newest bar {last_bar}, {age_days} calendar days old; "
        "yfinance served no bars on every attempt)"
    ) in str(caught.value)


def test_bar_scores_refresh_without_strict_still_ranks_on_cache(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yfinance as yf

    cached = _bars(100.0, 0.002)
    _save_cache(YFinancePriceFetcher()._cache_key("ALPHA.NS"), cached, tmp_path)
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: pd.DataFrame())

    def _builder(**kwargs: object) -> YFinancePriceFetcher:
        return YFinancePriceFetcher(cache_dir=tmp_path, **kwargs)

    monkeypatch.setattr(backtester_data, "build_price_fetcher", _builder)

    scores = bar_scores_for_tickers(
        ["NSE:ALPHA"],
        _SPEC,
        market=_MARKET,
        as_of=_AS_OF,
        refresh=True,
        strict=False,
    )

    assert not np.isnan(scores["NSE:ALPHA"])


def test_apply_bar_score_threads_the_adjustment_through(
    adjustment_probe: list[dict[str, object]],
) -> None:
    apply_bar_score(
        _rows("NSE:ALPHA"),
        _SPEC,
        market=_MARKET,
        output_column=OUTPUT_SCORE_COLUMN,
        as_of=_AS_OF,
        price_adjustment="splits_only",
    )
    assert adjustment_probe[0]["auto_adjust"] is False


def test_splits_only_screen_score_matches_split_adjusted_backtest_score() -> None:
    raw_bars = _bars(100.0, 0.001)
    split_row = 160
    raw_bars.loc[raw_bars.index[:split_row], ["open", "high", "low", "close"]] *= 2
    raw_bars["split_factor"] = 1.0
    raw_bars.loc[raw_bars.index[:split_row], "split_factor"] = 2.0
    fetcher = _FakeFetcher({"ALPHA.NS": raw_bars})

    adjusted_bars = backtester_data.apply_splits_only_adjustment(
        {"ALPHA.NS": raw_bars}
    )["ALPHA.NS"]
    backtest_score = float(score_bars(_SPEC, adjusted_bars).iloc[-1])
    raw_score = float(score_bars(_SPEC, raw_bars).iloc[-1])
    assert raw_score != pytest.approx(backtest_score)

    screen_score = bar_scores_for_tickers(
        ["NSE:ALPHA"],
        _SPEC,
        market=_MARKET,
        as_of=_AS_OF,
        fetcher=fetcher,
        price_adjustment="splits_only",
    )["NSE:ALPHA"]

    assert screen_score == pytest.approx(backtest_score)


def test_an_injected_fetcher_keeps_its_own_adjustment(
    adjustment_probe: list[dict[str, object]],
) -> None:
    fetcher = _FakeFetcher({"ALPHA.NS": _bars(100.0, 0.003)})
    scores = bar_scores_for_tickers(
        ["NSE:ALPHA"],
        _SPEC,
        market=_MARKET,
        as_of=_AS_OF,
        fetcher=fetcher,
        price_adjustment="none",
    )

    assert adjustment_probe == []
    assert scores["NSE:ALPHA"] == pytest.approx(
        float(score_bars(_SPEC, _bars(100.0, 0.003)).iloc[-1])
    )


def test_an_unknown_adjustment_spelling_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown price_adjustment"):
        bar_scores_for_tickers(
            ["NSE:ALPHA"],
            _SPEC,
            market=_MARKET,
            as_of=_AS_OF,
            price_adjustment="adjusted",
        )


def test_an_empty_ticker_list_short_circuits_before_any_fetch(
    adjustment_probe: list[dict[str, object]],
) -> None:
    assert bar_scores_for_tickers([], _SPEC, market=_MARKET, as_of=_AS_OF) == {}
    assert adjustment_probe == []


def test_below_floor_rows_are_logged_at_info_as_eligibility_drops(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fetcher = _FakeFetcher(
        {"WIN.NS": _bars(100.0, 0.002), "LOSE.NS": _bars(100.0, -0.001)}
    )
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        apply_bar_score(
            _rows("NSE:WIN", "NSE:LOSE"),
            _SPEC,
            market=_MARKET,
            output_column=OUTPUT_SCORE_COLUMN,
            as_of=_AS_OF,
            fetcher=fetcher,
        )

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    infos = [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(infos) == 1
    message = infos[0].getMessage()
    assert "1/2" in message
    assert "momentum_12_1" in message
    assert "(0)" in message


def test_a_floor_that_removes_every_candidate_warns_not_silences(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fetcher = _FakeFetcher(
        {"LOSE.NS": _bars(100.0, -0.001), "WORSE.NS": _bars(100.0, -0.002)}
    )
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        scored = apply_bar_score(
            _rows("NSE:LOSE", "NSE:WORSE"),
            _SPEC,
            market=_MARKET,
            output_column=OUTPUT_SCORE_COLUMN,
            as_of=_AS_OF,
            fetcher=fetcher,
        )

    assert scored.empty
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    message = warnings[0].getMessage().lower()
    assert "no name passed the recipe's floor" in message
    assert '"nothing matched your filters"' in message
    assert "2/2" in message
    assert "momentum_12_1" in message
    assert "(0)" in message


def test_a_recipe_without_a_floor_never_logs_floor_drops(
    caplog: pytest.LogCaptureFixture,
) -> None:
    spec = get_price_score("momentum_12_1")
    bare = spec.__class__(
        name=spec.name,
        score_fn=spec.score_fn,
        required_lookback=spec.required_lookback,
        description=spec.description,
        aux_column=spec.aux_column,
        eligible_above=None,
    )
    fetcher = _FakeFetcher({"ALPHA.NS": _bars(100.0, -0.001)})
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        apply_bar_score(
            _rows("NSE:ALPHA"),
            bare,
            market=_MARKET,
            output_column=OUTPUT_SCORE_COLUMN,
            as_of=_AS_OF,
            fetcher=fetcher,
        )

    assert [r for r in caplog.records if r.name == _LOGGER_NAME] == []


@pytest.mark.parametrize("as_of", [_AS_OF, _INDEX[-1], _INDEX[-1].to_pydatetime()])
def test_a_fresh_last_bar_scores_normally(
    as_of, caplog: pytest.LogCaptureFixture
) -> None:
    bars = _bars(100.0, 0.002)
    fetcher = _FakeFetcher({"ALPHA.NS": bars})
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        scores = bar_scores_for_tickers(
            ["NSE:ALPHA"], _SPEC, market=_MARKET, as_of=as_of, fetcher=fetcher
        )

    assert scores["NSE:ALPHA"] == pytest.approx(float(score_bars(_SPEC, bars).iloc[-1]))
    assert [r for r in caplog.records if r.name == _LOGGER_NAME] == []


@pytest.mark.parametrize("timezone", [None, "UTC", "Asia/Kolkata"])
def test_a_last_bar_60_days_before_as_of_yields_nan_and_logs_stale(
    timezone,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stale_bars = _bars(80.0, 0.001)
    stale_bars.index = (stale_bars.index - pd.Timedelta(days=60)).tz_localize(timezone)
    fetcher = _FakeFetcher({"ALPHA.NS": _bars(100.0, 0.002), "OLD.NS": stale_bars})
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        scores = bar_scores_for_tickers(
            ["NSE:ALPHA", "NSE:OLD"],
            _SPEC,
            market=_MARKET,
            as_of=_AS_OF,
            fetcher=fetcher,
        )

    assert not np.isnan(scores["NSE:ALPHA"])
    assert np.isnan(scores["NSE:OLD"])

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    infos = [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(infos) == 1
    message = infos[0].getMessage()
    assert "1/2" in message
    assert "stale last bar" in message
    assert "untradeable" in message
