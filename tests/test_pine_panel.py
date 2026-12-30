from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screener.backtester.pine import (
    PineError,
    PineNameError,
    _group_key,
    _panel_column_names,
    evaluate,
    evaluate_panel,
    evaluate_panel_many,
    panel_index_key,
    parse,
)

EXPRESSIONS = [
    "close",
    "close > sma(close, 5)",
    "crossover(close, sma(close, 10)) and close > sma(close, 5)",
    "crossunder(close, sma(close, 10))",
    "ema(close, 8) > sma(close, 12)",
    "rsi(close, 14) < 70",
    "atr(14) > 0.5",
    "supertrend(10, 3.0) < 0",
    "highest(high, 5) - lowest(low, 5)",
    "not (close < open)",
    "adj_close * 2 - 1 > 0",
    "(high + low) / 2 >= close",
    "volume > 0 or close > 0",
    "-close < 0",
    "1 > 0",
]


def _bars(n: int = 60, seed: int = 0, start: str = "2024-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + rng.uniform(0.2, 1.0, n)
    low = close - rng.uniform(0.2, 1.0, n)
    openp = close + rng.normal(0, 0.3, n)
    vol = rng.integers(1_000, 10_000, n).astype(float)
    idx = pd.date_range(start, periods=n, freq="D")
    return pd.DataFrame(
        {"open": openp, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


def _assert_matches_per_ticker(expr: str, bars_by_ticker: dict) -> dict:
    node = parse(expr)
    panel = evaluate_panel(node, bars_by_ticker)
    for ticker, bars in bars_by_ticker.items():
        if bars is None or bars.empty:
            assert ticker not in panel
            continue
        try:
            expected = evaluate(node, bars)
        except PineError as exc:
            assert isinstance(panel[ticker], PineError)
            assert str(panel[ticker]) == str(exc)
            assert type(panel[ticker]) is type(exc)
            continue
        actual = panel[ticker]
        assert not isinstance(actual, PineError), actual
        pd.testing.assert_series_equal(
            actual, expected, check_names=False, check_dtype=True
        )
    return panel


@pytest.mark.parametrize("expr", EXPRESSIONS)
def test_panel_matches_per_ticker_for_aligned_bars(expr):
    bars_by_ticker = {f"T{i}": _bars(seed=i) for i in range(6)}
    _assert_matches_per_ticker(expr, bars_by_ticker)


@pytest.mark.parametrize("expr", EXPRESSIONS)
def test_panel_matches_per_ticker_for_ragged_bars(expr):
    bars_by_ticker = {
        "ALIGNED_A": _bars(60, seed=1),
        "ALIGNED_B": _bars(60, seed=2),
        "ALIGNED_C": _bars(60, seed=3),
        "SHORT": _bars(25, seed=4, start="2024-02-01"),
        "OFFSET": _bars(60, seed=5, start="2023-06-01"),
        "GAPPED": _bars(60, seed=6).drop(
            index=pd.date_range("2024-01-20", periods=7, freq="D")
        ),
    }
    _assert_matches_per_ticker(expr, bars_by_ticker)


def _poison_rows(bars: pd.DataFrame, rows: list[int]) -> pd.DataFrame:
    poisoned = bars.copy()
    for row in rows:
        poisoned.iloc[row] = np.nan
    return poisoned


def _ragged_bars_with_interior_nans() -> dict[str, pd.DataFrame]:
    return {
        "ALIGNED_A": _bars(60, seed=1),
        "ALIGNED_B": _bars(60, seed=2),
        "ALIGNED_C": _bars(60, seed=3),
        "ALIGNED_D": _poison_rows(_bars(60, seed=7), [4, 19, 38]),
        "SHORT": _poison_rows(_bars(25, seed=4, start="2024-02-01"), [3, 11, 17]),
        "OFFSET": _poison_rows(_bars(60, seed=5, start="2023-06-01"), [5, 20, 41]),
        "GAPPED": _poison_rows(
            _bars(60, seed=6).drop(
                index=pd.date_range("2024-01-20", periods=7, freq="D")
            ),
            [2, 24, 50],
        ),
    }


@pytest.mark.parametrize("expr", EXPRESSIONS)
def test_panel_matches_per_ticker_for_ragged_bars_with_interior_nans(expr):
    bars_by_ticker = _ragged_bars_with_interior_nans()
    panel = _assert_matches_per_ticker(expr, bars_by_ticker)
    assert all(not isinstance(result, PineError) for result in panel.values())


def test_poisoned_aligned_ticker_shares_panel_without_contaminating_clean_peer():
    bars_by_ticker = _ragged_bars_with_interior_nans()
    node = parse("sma(close, 5)")
    cols = _panel_column_names(node)
    assert _group_key(bars_by_ticker["ALIGNED_A"], cols) == _group_key(
        bars_by_ticker["ALIGNED_D"], cols
    )
    sma_panel = evaluate_panel(node, bars_by_ticker)
    long_result = sma_panel["ALIGNED_A"]
    assert not isinstance(long_result, PineError)
    assert long_result.isna().sum() == 4


BOOLEAN_PARITY_EXPRESSIONS = [
    "-(close > open)",
    "(close > open) + (high > close)",
    "(close > open) * (high > close)",
    "sma(close > open, 5)",
    "ema(close > open, 5)",
    "highest(close > open, 5)",
    "(close > open) == 1",
    "(close > open) > 0",
]


@pytest.mark.parametrize("expr", BOOLEAN_PARITY_EXPRESSIONS)
def test_boolean_edge_cases_match_between_solo_and_panel(expr):
    bars_by_ticker = {f"T{i}": _bars(30, seed=i) for i in range(4)}
    _assert_matches_per_ticker(expr, bars_by_ticker)


def test_unary_minus_on_a_comparison_pins_current_logical_not():
    bars = _bars(30, seed=3)
    result = evaluate(parse("-(close > open)"), bars)
    assert result.dtype == bool
    pd.testing.assert_series_equal(
        result, ~(bars["close"] > bars["open"]), check_names=False
    )


@pytest.mark.parametrize(
    ("expr", "combine"),
    [
        ("(close > open) + (high > close)", lambda a, b: a | b),
        ("(close > open) * (high > close)", lambda a, b: a & b),
    ],
)
def test_boolean_addition_is_or_and_multiplication_is_and(expr, combine):
    bars = _bars(30, seed=3)
    result = evaluate(parse(expr), bars)
    assert result.dtype == bool
    expected = combine(bars["close"] > bars["open"], bars["high"] > bars["close"])
    pd.testing.assert_series_equal(result, expected, check_names=False)


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (
            "sma(close > open, 5)",
            lambda truth: truth.astype(float).rolling(5, min_periods=5).mean(),
        ),
        (
            "ema(close > open, 5)",
            lambda truth: (
                truth.astype(float).ewm(span=5, adjust=False, min_periods=5).mean()
            ),
        ),
        (
            "highest(close > open, 5)",
            lambda truth: truth.astype(float).rolling(5, min_periods=5).max(),
        ),
    ],
)
def test_rolling_functions_accept_a_boolean_source(expr, expected):
    bars = _bars(30, seed=3)
    truth = bars["close"] > bars["open"]
    result = evaluate(parse(expr), bars)
    pd.testing.assert_series_equal(result, expected(truth), check_names=False)


def test_boolean_plus_zero_pins_known_solo_panel_dtype_divergence():
    """Phase 0 pins today's behavior; Phase 2 issue #237 owns unifying it.

    Solo evaluation returns pandas' nullable ``Float64`` for
    ``BooleanDtype + 0``, while a panel of clean all-bool columns returns
    ``object``. The values agree; only the dtype differs, so this test records
    the divergence instead of asserting parity that does not yet exist.
    """
    bars = _bars(30, seed=3)
    node = parse("(close > open) + 0")
    solo = evaluate(node, bars)
    panel = evaluate_panel(node, {"A": bars, "B": _bars(30, seed=4)})["A"]
    assert not isinstance(panel, PineError)
    assert str(solo.dtype) == "Float64"
    assert panel.dtype == object
    pd.testing.assert_series_equal(
        panel.astype("Float64"), solo, check_names=False, check_dtype=True
    )


PHASE_2_BOOLEAN_ERRORS = [
    pytest.param("rsi(close > open, 5)", TypeError, id="rsi-boolean-source"),
    pytest.param("(close > open) - (high > close)", TypeError, id="boolean-subtract"),
    pytest.param(
        "(close > open) / (high > close)", NotImplementedError, id="boolean-divide"
    ),
]


@pytest.mark.parametrize(("expr", "error_type"), PHASE_2_BOOLEAN_ERRORS)
def test_boolean_function_and_arithmetic_failures_are_pinned(expr, error_type):
    """Pin issue #237's current failures: Phase 0 must not change the evaluator.

    Neither evaluator path may silently reinterpret a boolean source as
    numeric yet, and both must raise the same exception type and message.
    """
    bars = _bars(30, seed=3)
    node = parse(expr)
    with pytest.raises(error_type) as solo:
        evaluate(node, bars)
    with pytest.raises(error_type) as panel:
        evaluate_panel(node, {"A": bars, "B": _bars(30, seed=4)})
    assert str(solo.value) == str(panel.value)


def test_panel_many_matches_repeated_panel_evaluation():
    bars_by_ticker = {f"T{i}": _bars(seed=i) for i in range(6)}
    nodes = [
        parse("close > sma(close, 5)"),
        parse("crossunder(close, sma(close, 5))"),
    ]

    together = evaluate_panel_many(nodes, bars_by_ticker)

    assert len(together) == len(nodes)
    for position, node in enumerate(nodes):
        separate = evaluate_panel(node, bars_by_ticker)
        assert list(together[position]) == list(separate)
        for ticker, expected in separate.items():
            actual = together[position][ticker]
            assert not isinstance(actual, PineError)
            assert not isinstance(expected, PineError)
            pd.testing.assert_series_equal(actual, expected)


def test_ragged_ticker_is_not_contaminated_by_its_neighbours():
    short = _bars(25, seed=4, start="2024-02-01")
    bars_by_ticker = {
        "LONG_A": _bars(60, seed=1),
        "LONG_B": _bars(60, seed=2),
        "SHORT": short,
    }
    node = parse("sma(close, 10)")
    panel = evaluate_panel(node, bars_by_ticker)
    pd.testing.assert_series_equal(
        panel["SHORT"],
        short["close"].rolling(10, min_periods=10).mean(),
        check_names=False,
    )
    assert panel["SHORT"].index.equals(short.index)


def test_alone_matches_grouped_for_the_same_ticker():
    node = parse("crossover(close, sma(close, 10))")
    target = _bars(60, seed=1)
    alone = evaluate_panel(node, {"T": target})["T"]
    crowded = evaluate_panel(
        node, {"T": target, "U": _bars(60, seed=2), "V": _bars(60, seed=3)}
    )["T"]
    pd.testing.assert_series_equal(alone, crowded, check_names=False)


def test_unknown_identifier_reported_per_ticker():
    bars_by_ticker = {f"T{i}": _bars(seed=i) for i in range(3)}
    result = evaluate_panel(parse("nonexistent > 0"), bars_by_ticker)
    assert set(result) == set(bars_by_ticker)
    for value in result.values():
        assert isinstance(value, PineNameError)


def test_missing_column_isolated_to_the_affected_ticker():
    bars_by_ticker = {
        "GOOD_A": _bars(seed=1),
        "GOOD_B": _bars(seed=2),
        "BROKEN": _bars(seed=3).drop(columns=["volume"]),
    }
    result = evaluate_panel(parse("close > sma(close, 5)"), bars_by_ticker)
    assert isinstance(result["BROKEN"], PineError)
    assert isinstance(result["GOOD_A"], pd.Series)
    assert isinstance(result["GOOD_B"], pd.Series)


def test_column_present_for_some_tickers_only():
    bars_by_ticker = {}
    for i in range(4):
        bars = _bars(seed=i)
        if i % 2 == 0:
            bars = bars.assign(factor_x=np.linspace(0.5, 1.5, len(bars)))
        bars_by_ticker[f"T{i}"] = bars
    _assert_matches_per_ticker("factor_x > 1.0", bars_by_ticker)


def test_non_numeric_extra_column_is_coerced_like_the_solo_path():
    bars_by_ticker = {}
    for i in range(3):
        bars = _bars(20, seed=i)
        values = ["1.5"] * 20
        values[3] = "not-a-number"
        bars_by_ticker[f"T{i}"] = bars.assign(score=values)
    _assert_matches_per_ticker("score > 1.0", bars_by_ticker)


def test_empty_frames_are_skipped():
    bars_by_ticker = {
        "REAL": _bars(seed=1),
        "EMPTY": pd.DataFrame(),
        "NONE": None,
    }
    result = evaluate_panel(parse("close > 0"), bars_by_ticker)
    assert set(result) == {"REAL"}


def test_duplicate_index_labels_fall_back_to_solo():
    dup = _bars(20, seed=9)
    dup = dup.set_axis(dup.index[:19].append(dup.index[18:19]))
    bars_by_ticker = {"A": _bars(20, seed=1), "B": _bars(20, seed=2), "DUP": dup}
    _assert_matches_per_ticker("sma(close, 3) > 0", bars_by_ticker)


@pytest.mark.parametrize(
    "expr", ["sma(close, 5)", "crossover(close, sma(close, 3))", "atr(5) > 0"]
)
@pytest.mark.parametrize(
    "variant",
    ["tz_convert", "tz_naive", "resolution"],
)
def test_equal_instants_with_different_index_dtypes_do_not_group(expr, variant):
    aware = pd.date_range("2024-01-01", periods=40, freq="D", tz="UTC")
    other = {
        "tz_convert": aware.tz_convert("Asia/Kolkata"),
        "tz_naive": aware.tz_localize(None),
        "resolution": aware.tz_localize(None).astype("datetime64[us]"),
    }[variant]
    base = _bars(40, seed=1)
    bars_by_ticker = {
        "AWARE": base.set_axis(aware),
        "OTHER": _bars(40, seed=2).set_axis(other),
    }
    _assert_matches_per_ticker(expr, bars_by_ticker)
    panel = evaluate_panel(parse(expr), bars_by_ticker)
    assert panel["OTHER"].index.equals(other)
    assert panel["AWARE"].index.equals(aware)


def test_uniform_timezone_still_groups():
    idx = pd.date_range("2024-01-01", periods=40, freq="D", tz="UTC")
    names = _panel_column_names(parse("sma(close, 5)"))
    keys = {_group_key(_bars(40, seed=i).set_axis(idx), names) for i in range(4)}
    assert len(keys) == 1 and None not in keys


@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
def test_panel_index_key_byte_hashes_every_naive_datetime64_unit(unit):
    """Pandas 3 defaults many calendars to us; the fast path must not be ns-only.

    ``tuple(index)`` boxes every Timestamp via DatetimeArray.__iter__ and is the
    wall-clock regression seen after the pandas 2.3 -> 3.0 lockfile bump.
    """
    idx = pd.date_range("2024-01-01", periods=40, freq="D").as_unit(unit)
    key = panel_index_key(idx)
    assert key is not None
    assert key[0] == str(idx.dtype)
    assert isinstance(key[1], bytes)
    other = idx.as_unit("ns" if unit != "ns" else "us")
    other_key = panel_index_key(other)
    assert other_key is not None
    assert key != other_key


@pytest.mark.parametrize("unit", ["ns", "us", "ms"])
def test_uniform_naive_datetime_resolution_still_groups(unit):
    idx = pd.date_range("2024-01-01", periods=40, freq="D").as_unit(unit)
    names = _panel_column_names(parse("sma(close, 5)"))
    keys = {_group_key(_bars(40, seed=i).set_axis(idx), names) for i in range(4)}
    assert len(keys) == 1 and None not in keys
    _assert_matches_per_ticker(
        "crossover(close, sma(close, 5))",
        {f"T{i}": _bars(40, seed=i).set_axis(idx) for i in range(4)},
    )


def test_non_datetime_index_still_matches():
    bars_by_ticker = {}
    for i in range(3):
        bars = _bars(20, seed=i)
        bars_by_ticker[f"T{i}"] = bars.set_axis(pd.RangeIndex(len(bars)))
    _assert_matches_per_ticker("close > sma(close, 4)", bars_by_ticker)


def test_evaluate_does_not_mutate_or_alias_into_caller_state():
    bars = _bars(30, seed=3)
    before = bars.copy(deep=True)
    for expr in EXPRESSIONS:
        evaluate(parse(expr), bars)
    pd.testing.assert_frame_equal(bars, before)


def test_panel_does_not_mutate_input_frames():
    bars_by_ticker = {f"T{i}": _bars(seed=i) for i in range(4)}
    before = {t: b.copy(deep=True) for t, b in bars_by_ticker.items()}
    for expr in EXPRESSIONS:
        evaluate_panel(parse(expr), bars_by_ticker)
    for ticker, original in before.items():
        pd.testing.assert_frame_equal(bars_by_ticker[ticker], original)
