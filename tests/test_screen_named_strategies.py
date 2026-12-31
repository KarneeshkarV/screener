from __future__ import annotations

import io
from datetime import date

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from screener import history
from screener.backtester.core import prepare_strategy_bars
from screener.cli import cli
from screener.criteria import CRITERIA
from screener.strategies.expressions import NAMED_STRATEGIES
from tests.conftest import StubPriceFetcher

RANKED = ("nse_momentum_score", "calm_momentum", "calm_momentum_dividend")
NAMES = [f"N{i:02d}.NS" for i in range(20)]
INDEX = pd.bdate_range(end=date.today(), periods=1100)


def _bars(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(INDEX)
    daily = 0.006 + 0.002 * (seed % 5)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0008, daily, n)))
    if seed % 4 == 0:
        close[-1] = close.max() * 1.01
    volume = rng.uniform(1e6, 3e6, n)
    dividend = np.zeros(n)
    dividend[seed::250] = 0.5 * (seed % 3)
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": volume,
            "dollar_volume": close * volume,
            "dividend": dividend,
        },
        index=INDEX,
    )


@pytest.fixture(scope="module")
def frames() -> dict[str, pd.DataFrame]:
    return {name: _bars(i) for i, name in enumerate(NAMES)}


@pytest.fixture
def screen(frames, monkeypatch, tmp_path):
    fetcher = StubPriceFetcher({**frames, "^NSEI": _bars(99)})
    monkeypatch.setattr(
        "screener.backtester.data.build_price_fetcher", lambda **_: fetcher
    )
    monkeypatch.setattr(history, "DB_PATH", tmp_path / "history.db")
    (tmp_path / "members.csv").write_text(
        "effective_date,symbol\n" + "".join(f"2020-01-01,{name}\n" for name in NAMES)
    )
    config = tmp_path / "universes.yaml"
    config.write_text(
        "universes:\n  book_pit:\n    type: snapshots\n    market: india\n"
        '    benchmark: "^NSEI"\n    path: members.csv\n'
    )

    def run(name: str, *extra: str, universe: bool = True):
        args = ["screen", "-m", "india", "-c", name, *extra]
        if universe:
            args += ["--universe", "book_pit", "--universe-config", str(config)]
        return CliRunner().invoke(cli, args)

    return run


def _prepared(name: str, frames) -> dict[str, pd.DataFrame]:
    return prepare_strategy_bars(
        name,
        dict(frames),
        {},
        list(frames),
        INDEX[0].date(),
        INDEX[-1].date(),
        StubPriceFetcher({}),
        [],
        market="india",
        benchmark="^NSEI",
    )


@pytest.mark.parametrize("name", RANKED)
def test_screen_lists_the_top_names_by_the_strategy_rank(name, screen, frames) -> None:
    result = screen(name, "--csv", "-n", "7")
    assert result.exit_code == 0, result.output
    rows = pd.read_csv(io.StringIO(result.stdout))
    score = pd.Series(
        {
            tv: bars["rank_score"].iloc[-1]
            for tv, bars in _prepared(name, frames).items()
        }
    )
    assert list(rows["ticker"]) == list(score.nlargest(7).index)
    assert rows["setup_score"].is_monotonic_decreasing


def test_screen_lists_the_entries_of_the_breakout_with_their_stop(
    screen, frames
) -> None:
    result = screen("ath_atr_trail", "--csv")
    assert result.exit_code == 0, result.output
    rows = pd.read_csv(io.StringIO(result.stdout)).set_index("ticker")
    last = {tv: b.iloc[-1] for tv, b in _prepared("ath_atr_trail", frames).items()}
    entries = {tv for tv, bar in last.items() if bar["ath_entry"] > 0}
    assert len(entries) >= 3
    assert set(rows.index) == entries
    for tv in entries:
        assert rows.at[tv, "ath_stop"] == pytest.approx(last[tv]["ath_stop"])
        assert rows.at[tv, "ath_stop"] < rows.at[tv, "close"]
    turnover = [last[tv]["close"] * last[tv]["volume"] for tv in rows.index]
    assert turnover == sorted(turnover, reverse=True)
    table = screen("ath_atr_trail")
    assert table.exit_code == 0, table.output
    assert "Stop" in table.output


def test_highs_before_a_name_joined_the_universe_do_not_hide_its_entry(
    screen, tmp_path
) -> None:
    listed = screen("ath_atr_trail", "--csv")
    assert "N04.NS" not in listed.stdout
    joined = INDEX[-1].date()
    (tmp_path / "members.csv").write_text(
        "effective_date,symbol\n"
        + "".join(f"2020-01-01,{name}\n" for name in NAMES if name != "N04.NS")
        + "".join(f"{joined},{name}\n" for name in NAMES)
    )
    listed = screen("ath_atr_trail", "--csv")
    assert "N04.NS" in listed.stdout
    capped = screen("ath_atr_trail", "--csv", "--max-universe", "3")
    assert "N04.NS" not in capped.stdout


@pytest.mark.parametrize("name", [*RANKED, "ath_atr_trail", "low_volatility"])
def test_a_strategy_that_is_not_a_criterion_needs_a_universe(
    name, screen, monkeypatch
) -> None:
    def unexpected_scan(**kwargs: object) -> None:
        raise AssertionError("a named strategy must not scan the vendor field")

    monkeypatch.setattr("screener.screen_workflow.scan", unexpected_scan)
    result = screen(name, universe=False)
    assert result.exit_code == 2
    assert "needs --universe" in result.output


def test_every_expression_strategy_is_a_valid_criterion(monkeypatch) -> None:
    for name in sorted(set(NAMED_STRATEGIES) - set(CRITERIA)):
        result = CliRunner().invoke(cli, ["screen", "-c", name])
        assert "is not one of" not in result.output, name
        assert "needs --universe" in result.output, name


def test_help_names_the_criteria_and_not_every_strategy() -> None:
    text = CliRunner().invoke(cli, ["screen", "--help"]).output
    assert "momentum_12_1_ema10" in text and "STRATEGY" in text
    assert "india_mom_s0_52wh" not in text
