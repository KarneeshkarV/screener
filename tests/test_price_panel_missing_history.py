from __future__ import annotations

import pandas as pd

from screener.backtester.pine import parse
from screener.backtester.price_panel import (
    PricePanelInputs,
    _warn_missing_price_history,
    build_price_panel,
)
from tests.conftest import StubPriceFetcher, make_bars


def test_warn_missing_price_history_is_bounded_and_skips_partial_series() -> None:
    warnings: list[str] = []
    bars = {
        "AAA": make_bars(start="2024-01-01", n=5),
        "IPO": make_bars(start="2024-06-01", n=3),
        "GONE": pd.DataFrame(),
        "MISSING": pd.DataFrame(),
        "EMPTY2": pd.DataFrame(),
        "EMPTY3": pd.DataFrame(),
        "EMPTY4": pd.DataFrame(),
        "EMPTY5": pd.DataFrame(),
        "EMPTY6": pd.DataFrame(),
    }
    _warn_missing_price_history(bars, warnings)
    assert len(warnings) == 1
    message = warnings[0]
    assert message.startswith("7 requested symbols have no price-provider history")
    assert "EMPTY2" in message
    assert "+2 more" in message
    assert "AAA" not in message
    assert "GONE" not in message.split(":", 1)[1].split(".", 1)[0]
    assert "mid-window IPOs" in message


def test_build_price_panel_records_empty_provider_history_without_live_fetch() -> None:
    aaa = make_bars(start="2024-01-02", n=10)
    fetcher = StubPriceFetcher({"AAA": aaa, "SPY": aaa})
    warnings: list[str] = []
    inputs = PricePanelInputs(
        market="us",
        benchmark="SPY",
        tickers=("AAA", "BBB"),
        universe_file=None,
        membership_windows=(),
        dynamic_universe_size=None,
        max_universe=0,
        interval="1d",
        price_adjustment="full",
        strategy_name=None,
        fundamentals_provider=None,
    )
    panel = build_price_panel(
        inputs,
        fetcher,
        entry_ast=parse("close > 0"),
        exit_ast=None,
        lookback=2,
        start_ts=pd.Timestamp("2024-01-03"),
        end_ts=pd.Timestamp("2024-01-12"),
        warnings=warnings,
    )
    assert panel.bars_by_tv["AAA"].empty is False
    assert panel.bars_by_tv["BBB"].empty is True
    assert any(
        "no price-provider history" in warning and "BBB" in warning
        for warning in warnings
    )


def test_build_price_panel_forwards_fetcher_effective_date_kind() -> None:
    from screener.factors import BarFeatures
    from screener.factors.fundamentals import (
        EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG,
        fundamental_provenance,
    )

    aaa = make_bars(start="2024-01-02", n=10)

    class _Fetcher:
        markets = frozenset({"us"})
        lag_days = 60
        effective_date_kind = EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG

        def fetch(self, tickers, start, end):
            return {
                "AAA": pd.DataFrame(
                    {"roe_ttm": [10.0]}, index=pd.DatetimeIndex(["2024-01-03"])
                )
            }

    inputs = PricePanelInputs(
        market="us",
        benchmark="SPY",
        tickers=("AAA",),
        universe_file=None,
        membership_windows=(),
        dynamic_universe_size=None,
        max_universe=0,
        interval="1d",
        price_adjustment="full",
        strategy_name=None,
        fundamentals_provider=None,
    )
    panel = build_price_panel(
        inputs,
        StubPriceFetcher({"AAA": aaa, "SPY": aaa}),
        entry_ast=parse("close > 0"),
        exit_ast=None,
        lookback=2,
        start_ts=pd.Timestamp("2024-01-03"),
        end_ts=pd.Timestamp("2024-01-12"),
        warnings=[],
        fundamental_fetcher=_Fetcher(),
    )
    stamp = fundamental_provenance(panel.bars_by_tv["AAA"])
    assert stamp is not None
    assert stamp.effective_date_kind == EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG
    features = BarFeatures.from_frame(panel.bars_by_tv["AAA"])
    assert (
        features.fundamental_effective_date_kind
        == EFFECTIVE_DATE_KIND_ESTIMATED_PERIOD_END_LAG
    )


def test_build_price_panel_emits_restated_vintage_warning_for_fmp_filing_timestamps() -> (
    None
):
    from screener.factors.fundamentals import EFFECTIVE_DATE_KIND_FILING_TIMESTAMP

    aaa = make_bars(start="2024-01-02", n=10)

    class _FmpStubFetcher:
        markets = frozenset({"us"})
        lag_days = 1
        effective_date_kind = EFFECTIVE_DATE_KIND_FILING_TIMESTAMP

        def fetch(self, tickers, start, end):
            return {
                "AAA": pd.DataFrame(
                    {"roe_ttm": [15.0]}, index=pd.DatetimeIndex(["2024-01-03"])
                )
            }

    inputs = PricePanelInputs(
        market="us",
        benchmark="SPY",
        tickers=("AAA",),
        universe_file=None,
        membership_windows=(),
        dynamic_universe_size=None,
        max_universe=0,
        interval="1d",
        price_adjustment="full",
        strategy_name=None,
        fundamentals_provider="fmp",
    )
    warnings: list[str] = []
    build_price_panel(
        inputs,
        StubPriceFetcher({"AAA": aaa, "SPY": aaa}),
        entry_ast=parse("close > 0"),
        exit_ast=None,
        lookback=2,
        start_ts=pd.Timestamp("2024-01-03"),
        end_ts=pd.Timestamp("2024-01-12"),
        warnings=warnings,
        fundamental_fetcher=_FmpStubFetcher(),
    )
    assert any("restated" in warning and "vintages" in warning for warning in warnings)
