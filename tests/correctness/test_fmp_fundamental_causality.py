from __future__ import annotations

from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

from screener.backtester import BacktestConfig, fundamentals, run_rolling_backtest
from tests.conftest import StubPriceFetcher, make_bars


def _cfg(**overrides) -> BacktestConfig:
    defaults = dict(
        market="us",
        as_of=date(2024, 2, 2),
        hold=5,
        top=1,
        entry_expr="pe_ttm < 15",
        exit_expr=None,
        stop_loss=None,
        take_profit=None,
        trailing_stop=None,
        slippage_bps=0.0,
        commission_bps=0.0,
        initial_capital=10_000.0,
        benchmark="SPY",
        tickers=("AAA",),
        min_price=None,
        min_avg_dollar_volume=None,
        fundamentals_provider="fmp",
        fundamental_fields=("pe_ttm",),
    )
    defaults.update(overrides)
    return BacktestConfig(**defaults)


def test_fmp_future_quarters_do_not_change_earlier_pe_signals():
    statements = [
        {"date": period, "acceptedDate": accepted, "epsdiluted": 2.0}
        for period, accepted in [
            ("2023-12-31", "2024-02-01"),
            ("2024-03-31", "2024-05-01"),
            ("2024-06-30", "2024-08-01"),
            ("2024-09-30", "2024-11-01"),
        ]
    ]
    ratios = [
        {
            "date": "2023-12-31",
            "acceptedDate": "2024-02-01",
            "priceEarningsRatio": 12.0,
        }
    ]

    def run(count: int) -> tuple[pd.DataFrame, list[tuple[str, date]]]:
        payload = {"income": statements[:count], "ratios": ratios}
        fetcher = fundamentals.FMPFundamentalFetcher(
            api_key="fixture", fields=("pe_ttm",), max_workers=1
        )
        prices = StubPriceFetcher(
            {
                "AAA": make_bars(start="2024-02-02", n=8, open_base=100.0),
                "SPY": make_bars(start="2024-02-02", n=8, open_base=100.0),
            }
        )
        cfg = _cfg()
        with patch(
            "screener.backtester.fundamentals._FMP_PROVIDER.fetch",
            return_value=payload,
        ):
            fetched = fetcher.fetch(["AAA"], date(2024, 2, 2), date(2024, 2, 9))["AAA"]
            result = run_rolling_backtest(
                cfg,
                prices,
                start_date=date(2024, 2, 2),
                end_date=date(2024, 2, 9),
                fundamental_fetcher=fetcher,
            )
        return fetched, [(t.ticker, t.entry_date) for t in result.trades]

    fetched_1, trades_1 = run(1)
    fetched_4, trades_4 = run(4)

    pd.testing.assert_frame_equal(fetched_1, fetched_4)
    assert trades_1 == trades_4 == []


def test_fmp_never_represents_quarterly_pe_or_roe_as_ttm():
    payload = {
        "ratios": [
            {
                "date": "2023-12-31",
                "acceptedDate": "2024-02-01",
                "priceEarningsRatio": 12.0,
                "peRatio": 12.0,
                "returnOnEquity": 0.05,
                "roe": 0.05,
            }
        ],
        "key_metrics": [
            {
                "date": "2023-12-31",
                "acceptedDate": "2024-02-01",
                "peRatio": 12.0,
                "priceEarningsRatio": 12.0,
                "returnOnEquity": 0.05,
                "roe": 0.05,
            }
        ],
    }

    frame = fundamentals._normalize_fmp_payload(
        payload, fields=("pe_ttm", "roe_ttm"), lag_days=1
    )

    assert frame.empty or frame["pe_ttm"].isna().all()
    assert frame.empty or frame["roe_ttm"].isna().all()


def test_fmp_preserves_legitimate_ttm_before_later_reconstruction():
    quarters = [
        {
            "date": "2023-12-31",
            "acceptedDate": "2024-02-01",
            "epsdiluted": 2.0,
            "netIncome": 20.0,
        },
        {
            "date": "2024-03-31",
            "acceptedDate": "2024-05-01",
            "epsdiluted": 2.0,
            "netIncome": 20.0,
        },
        {
            "date": "2024-06-30",
            "acceptedDate": "2024-08-01",
            "epsdiluted": 2.0,
            "netIncome": 20.0,
        },
        {
            "date": "2024-09-30",
            "acceptedDate": "2024-11-01",
            "epsdiluted": 2.0,
            "netIncome": 40.0,
        },
    ]
    ratios = [
        {
            "date": "2023-12-31",
            "acceptedDate": "2024-02-01",
            "priceEarningsRatioTTM": 14.0,
            "returnOnEquityTTM": 0.16,
        }
    ]
    balance = [
        {
            "date": "2024-09-30",
            "acceptedDate": "2024-11-01",
            "totalStockholdersEquity": 500.0,
        }
    ]

    early_only = fundamentals._normalize_fmp_payload(
        {"income": quarters[:1], "ratios": ratios},
        fields=("pe_ttm", "roe_ttm"),
        lag_days=1,
    )
    with_future = fundamentals._normalize_fmp_payload(
        {"income": quarters, "ratios": ratios, "balance": balance},
        fields=("pe_ttm", "roe_ttm"),
        lag_days=1,
    )

    feb = pd.Timestamp("2024-02-02")
    nov = pd.Timestamp("2024-11-02")
    assert early_only.loc[feb, "pe_ttm"] == pytest.approx(14.0)
    assert with_future.loc[feb, "pe_ttm"] == pytest.approx(14.0)
    assert early_only.loc[feb, "roe_ttm"] == pytest.approx(16.0)
    assert with_future.loc[feb, "roe_ttm"] == pytest.approx(16.0)
    assert with_future.loc[nov, "eps_ttm"] == pytest.approx(8.0)
    assert with_future.loc[nov, "roe_ttm"] == pytest.approx(20.0)


def test_fmp_pb_and_market_cap_prior_fallbacks_are_not_erased_by_later_statements():
    base_payload = {
        "income": [
            {"date": "2023-12-31", "acceptedDate": "2024-02-01", "revenue": 100.0}
        ],
        "ratios": [
            {
                "date": "2023-12-31",
                "acceptedDate": "2024-02-01",
                "priceToBookRatio": 3.0,
            }
        ],
        "enterprise_values": [
            {
                "date": "2023-12-31",
                "acceptedDate": "2024-02-01",
                "marketCapitalization": 1_500.0,
            }
        ],
    }
    extended_payload = {
        "income": [
            *base_payload["income"],
            {
                "date": "2024-03-31",
                "acceptedDate": "2024-05-01",
                "revenue": 120.0,
                "weightedAverageShsOutDil": 20.0,
            },
        ],
        "balance": [
            {
                "date": "2024-03-31",
                "acceptedDate": "2024-05-01",
                "totalStockholdersEquity": 500.0,
                "commonStockSharesOutstanding": 20.0,
            }
        ],
        "ratios": base_payload["ratios"],
        "enterprise_values": base_payload["enterprise_values"],
    }

    idx = pd.bdate_range("2024-02-01", "2024-05-10")
    bars = pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1_000.0},
        index=idx,
    )

    def merged(payload: dict) -> pd.DataFrame:
        frame = fundamentals._normalize_fmp_payload(
            payload, fields=("pb_ttm", "market_cap"), lag_days=1
        )
        return fundamentals.merge_fundamentals_into_bars(
            {"AAA": bars},
            {"AAA": frame},
            {"AAA": "AAA"},
            filing_lag_days=1,
            effective_date_kind=fundamentals.EFFECTIVE_DATE_KIND_FILING_TIMESTAMP,
        )["AAA"]

    early = merged(base_payload)
    later = merged(extended_payload)

    cutoff = pd.Timestamp("2024-05-01")
    pd.testing.assert_series_equal(
        early.loc[:cutoff, "pb_ttm"], later.loc[:cutoff, "pb_ttm"]
    )
    pd.testing.assert_series_equal(
        early.loc[:cutoff, "market_cap"], later.loc[:cutoff, "market_cap"]
    )
    assert later.loc[pd.Timestamp("2024-02-05"), "pb_ttm"] == pytest.approx(3.0)
    assert later.loc[pd.Timestamp("2024-02-05"), "market_cap"] == pytest.approx(1_500.0)
    assert later.loc[pd.Timestamp("2024-05-02"), "pb_ttm"] == pytest.approx(4.0)
    assert later.loc[pd.Timestamp("2024-05-02"), "market_cap"] == pytest.approx(2_000.0)


def test_fmp_later_balance_shares_do_not_erase_earlier_income_shares():
    income_only = {
        "income": [
            {
                "date": "2023-12-31",
                "acceptedDate": "2024-02-01",
                "weightedAverageShsOutDil": 100.0,
            }
        ]
    }
    with_later_balance = {
        "income": income_only["income"],
        "balance": [
            {
                "date": "2023-12-31",
                "acceptedDate": "2024-02-20",
                "commonStockSharesOutstanding": 105.0,
                "totalStockholdersEquity": 525.0,
            }
        ],
    }

    idx = pd.bdate_range("2024-02-01", "2024-02-29")
    bars = pd.DataFrame(
        {"open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1_000.0},
        index=idx,
    )

    def run(payload: dict) -> pd.DataFrame:
        frame = fundamentals._normalize_fmp_payload(
            payload, fields=("market_cap", "pb_ttm"), lag_days=1
        )
        return fundamentals.merge_fundamentals_into_bars(
            {"AAA": bars},
            {"AAA": frame},
            {"AAA": "AAA"},
            filing_lag_days=1,
            effective_date_kind=fundamentals.EFFECTIVE_DATE_KIND_FILING_TIMESTAMP,
        )["AAA"]

    before_balance = run(income_only)
    after_balance = run(with_later_balance)

    cutoff = pd.Timestamp("2024-02-20")
    pd.testing.assert_series_equal(
        before_balance.loc[:cutoff, "market_cap"],
        after_balance.loc[:cutoff, "market_cap"],
    )
    assert after_balance.loc[pd.Timestamp("2024-02-02"), "market_cap"] == pytest.approx(
        1_000.0
    )
    assert after_balance.loc[pd.Timestamp("2024-02-21"), "market_cap"] == pytest.approx(
        1_050.0
    )
    assert pd.isna(after_balance.loc[pd.Timestamp("2024-02-20"), "pb_ttm"])
    assert after_balance.loc[pd.Timestamp("2024-02-21"), "pb_ttm"] == pytest.approx(2.0)


def test_fmp_later_income_shares_do_not_overwrite_earlier_balance_shares():
    balance_only = {
        "balance": [
            {
                "date": "2023-12-31",
                "acceptedDate": "2024-02-01",
                "commonStockSharesOutstanding": 105.0,
                "totalStockholdersEquity": 525.0,
            }
        ]
    }
    with_later_income = {
        "balance": balance_only["balance"],
        "income": [
            {
                "date": "2023-12-31",
                "acceptedDate": "2024-02-20",
                "weightedAverageShsOutDil": 100.0,
            }
        ],
    }

    frame_before = fundamentals._normalize_fmp_payload(
        balance_only, fields=("market_cap", "pb_ttm"), lag_days=1
    )
    frame_after = fundamentals._normalize_fmp_payload(
        with_later_income, fields=("market_cap", "pb_ttm"), lag_days=1
    )

    assert frame_before.loc[
        pd.Timestamp("2024-02-02"), "diluted_shares"
    ] == pytest.approx(105.0)
    assert frame_after.loc[
        pd.Timestamp("2024-02-02"), "diluted_shares"
    ] == pytest.approx(105.0)
    assert pd.isna(frame_after.loc[pd.Timestamp("2024-02-21"), "diluted_shares"])
    assert frame_before.loc[
        pd.Timestamp("2024-02-02"), "book_value_per_share"
    ] == pytest.approx(5.0)
    assert frame_after.loc[
        pd.Timestamp("2024-02-02"), "book_value_per_share"
    ] == pytest.approx(5.0)


def test_fmp_never_represents_quarterly_margins_or_roa_as_ttm():
    payload = {
        "ratios": [
            {
                "date": "2023-12-31",
                "acceptedDate": "2024-02-01",
                "grossProfitMargin": 0.4,
                "netProfitMargin": 0.1,
                "returnOnAssets": 0.02,
                "dividendYield": 0.01,
            }
        ],
    }
    fields = ("gross_margin_ttm", "net_margin_ttm", "roa_ttm", "dividend_yield_ttm")

    frame = fundamentals._normalize_fmp_payload(payload, fields=fields, lag_days=1)

    for field in fields:
        assert frame.empty or frame[field].isna().all()


def test_fmp_ttm_margins_and_roa_sum_four_quarters():
    ends = ["2023-12-31", "2023-09-30", "2023-06-30", "2023-03-31"]
    income = [
        {
            "date": end,
            "acceptedDate": f"{end[:4]}-{end[5:7]}-28",
            "revenue": 100.0 * (i + 1),
            "grossProfit": 40.0 * (i + 1),
            "netIncome": 10.0 * (i + 1),
        }
        for i, end in enumerate(ends)
    ]
    income[0]["acceptedDate"] = "2024-02-01"
    balance = [
        {"date": "2023-12-31", "acceptedDate": "2024-02-10", "totalAssets": 2000.0}
    ]

    frame = fundamentals._normalize_fmp_payload(
        {"income": income, "balance": balance},
        fields=("gross_margin_ttm", "net_margin_ttm", "roa_ttm"),
        lag_days=1,
    )

    assert frame.loc["2024-02-02", "gross_margin_ttm"] == pytest.approx(40.0)
    assert frame.loc["2024-02-02", "net_margin_ttm"] == pytest.approx(10.0)
    assert frame["roa_ttm"].first_valid_index() == pd.Timestamp("2024-02-11")
    assert frame.loc["2024-02-11", "roa_ttm"] == pytest.approx(5.0)


def test_fmp_ttm_ratio_keys_are_scaled_to_percent():
    payload = {
        "income": [{"date": "2023-12-31", "acceptedDate": "2024-02-01"}],
        "balance": [{"date": "2023-12-31", "acceptedDate": "2024-02-01"}],
        "ratios": [{"date": "2023-12-31", "grossProfitMarginTTM": 2.5}],
    }

    frame = fundamentals._normalize_fmp_payload(
        payload, fields=("gross_margin_ttm",), lag_days=1
    )

    assert frame["gross_margin_ttm"].dropna().tolist() == [pytest.approx(250.0)]


def test_fmp_asset_growth_matches_prior_year_by_period_window():
    payload = {
        "income": [
            {"date": "2024-03-31", "acceptedDate": "2024-05-01", "revenue": 1.0},
            {"date": "2023-03-30", "acceptedDate": "2023-05-01", "revenue": 1.0},
        ],
        "balance": [
            {"date": "2024-03-31", "acceptedDate": "2024-05-01", "totalAssets": 120},
            {"date": "2023-03-30", "acceptedDate": "2023-05-01", "totalAssets": 100},
        ],
    }

    frame = fundamentals._normalize_fmp_payload(
        payload, fields=("asset_growth",), lag_days=1
    )

    assert frame.loc["2024-05-02", "asset_growth"] == pytest.approx(20.0)
