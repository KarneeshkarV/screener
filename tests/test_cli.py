from __future__ import annotations

import io
import json
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime

import pandas as pd
import pytest
from click.testing import CliRunner

import screener.backtester.data as backtester_data
from screener import history as history_mod
from screener import scanner as scanner_module
from screener import screen_workflow as workflow_mod
from screener.backtester import historical as historical_cli
from screener.backtester.metrics import SIZING_COMPARISON_COLUMNS
from screener.backtester.models import BacktestResult
from screener.backtester.optimization import cli as optimize_cli
from screener.cli import cli
from screener.cli import cli as package_cli
from tests.conftest import StubPriceFetcher, make_bars

_AS_OF = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)


def test_help_includes_backtest_historical():
    runner = CliRunner()
    res = runner.invoke(cli, ["--help"])
    assert res.exit_code == 0
    assert "--config" in res.output
    assert "backtest-historical" in res.output
    assert "backtest-rolling" in res.output


def test_package_cli_matches_main_wrapper():
    runner = CliRunner()
    main_res = runner.invoke(cli, ["--help"])
    package_res = runner.invoke(package_cli, ["--help"])

    assert main_res.exit_code == 0
    assert package_res.exit_code == 0
    for command in [
        "screen",
        "rs-breakout",
        "garp",
        "promoter-buys",
        "unusual-volume",
        "backtest-historical",
        "backtest-rolling",
        "operator-scan",
        "optimize",
    ]:
        assert command in main_res.output
        assert command in package_res.output


def test_backtest_help_lists_flags():
    runner = CliRunner()
    res = runner.invoke(cli, ["backtest-historical", "--help"])
    assert res.exit_code == 0
    for flag in [
        "--market",
        "--as-of",
        "--hold",
        "--top",
        "--entry",
        "--exit",
        "--stop-loss",
        "--take-profit",
        "--trailing-stop",
        "--slippage-bps",
        "--commission-bps",
        "--initial-capital",
        "--benchmark",
        "--csv",
        "--strategy",
        "--tickers",
        "--open-report",
        "--compounding",
    ]:
        assert flag in res.output, f"missing flag in help: {flag}"


def test_screen_help_lists_earnings_flags():
    res = CliRunner().invoke(cli, ["screen", "--help"])

    assert res.exit_code == 0
    assert "--earnings" in res.output
    assert "--earnings-buffer" in res.output


def test_rolling_backtest_help_lists_core_flags():
    runner = CliRunner()
    res = runner.invoke(cli, ["backtest-rolling", "--help"])
    assert res.exit_code == 0
    for flag in [
        "--market",
        "--start",
        "--end",
        "--years",
        "--strategy",
        "--entry",
        "--universe",
        "--tickers",
        "--hold",
        "--top",
        "--csv",
        "--dashboard",
        "--dashboard-port",
        "--dashboard-dir",
        "--open-report",
        "--compounding",
    ]:
        assert flag in res.output, f"missing flag in help: {flag}"


def _screen_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "name": "AAA",
                "description": "Alpha Corp",
                "close": 100.0,
                "change": 2.5,
                "volume": 1_500_000,
                "market_cap_basic": 10_000_000_000,
                "setup_score": 91.0,
            },
            {
                "name": "BBB",
                "description": "Beta Corp",
                "close": 50.0,
                "change": -1.0,
                "volume": 900_000,
                "market_cap_basic": 5_000_000_000,
                "setup_score": 72.0,
            },
        ]
    )


def test_screen_auto_temp_report(tmp_path, monkeypatch):
    report = tmp_path / "screen.html"
    monkeypatch.setattr(history_mod, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(workflow_mod, "temp_report_path", lambda prefix: report)
    monkeypatch.setattr(
        workflow_mod, "scan", lambda **kwargs: (2, _screen_df(), _AS_OF)
    )

    res = CliRunner().invoke(cli, ["screen", "-m", "us", "-c", "value", "-n", "2"])

    assert res.exit_code == 0, res.output
    assert f"Report: {report}" in res.output
    html = report.read_text(encoding="utf-8")
    assert 'id="screen-summary"' in html
    assert 'id="screen-results"' in html
    assert "Important Metrics" in html
    assert "--surface:" in html
    assert 'data-echart="screen-top-change-spec"' in html
    assert '"token:neg"' in html


def test_screen_prints_the_table_before_it_renders_the_report(tmp_path, monkeypatch):
    import screener.commands.screen as screen_mod

    report = tmp_path / "screen.html"
    monkeypatch.setattr(history_mod, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(workflow_mod, "temp_report_path", lambda prefix: report)
    monkeypatch.setattr(
        workflow_mod, "scan", lambda **kwargs: (2, _screen_df(), _AS_OF)
    )
    printed = screen_mod.print_results
    existed: list[bool] = []

    def record(*args, **kwargs):
        existed.append(report.exists())
        return printed(*args, **kwargs)

    monkeypatch.setattr(screen_mod, "print_results", record)

    res = CliRunner().invoke(cli, ["screen", "-m", "us", "-c", "value", "-n", "2"])

    assert res.exit_code == 0, res.output
    assert existed == [False]
    assert report.exists()


def test_screen_refuses_a_strategy_mixed_with_a_criterion_as_usage_error():
    res = CliRunner().invoke(
        cli, ["screen", "-c", "momentum_12_1", "-c", "value", "-n", "2"]
    )

    assert res.exit_code != 0
    assert "Screen one at a time" in res.output
    assert "Traceback" not in res.output


def test_screen_csv_skips_auto_temp_report(tmp_path, monkeypatch):
    report = tmp_path / "screen.html"
    monkeypatch.setattr(history_mod, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(workflow_mod, "temp_report_path", lambda prefix: report)
    monkeypatch.setattr(
        workflow_mod, "scan", lambda **kwargs: (2, _screen_df(), _AS_OF)
    )

    res = CliRunner().invoke(
        cli, ["screen", "-m", "us", "-c", "value", "-n", "2", "--csv"]
    )

    assert res.exit_code == 0, res.output
    assert "Report:" not in res.output
    assert not report.exists()
    parsed = pd.read_csv(io.StringIO(res.output))
    assert parsed["name"].tolist() == ["AAA", "BBB"]


def test_screen_earnings_flag_enables_enrichment(monkeypatch):
    calls: list[tuple[list[str], str]] = []

    def enrich(df, market):
        calls.append((df["name"].tolist(), market))
        return df.assign(days_to_earnings=[4, None])

    monkeypatch.setattr(
        workflow_mod, "scan", lambda **kwargs: (2, _screen_df(), _AS_OF)
    )
    monkeypatch.setattr(workflow_mod, "enrich_days_to_earnings", enrich)

    res = CliRunner().invoke(cli, ["screen", "-c", "value", "--earnings", "--csv"])

    assert res.exit_code == 0, res.output
    assert calls == [(["AAA", "BBB"], "us")]
    parsed = pd.read_csv(io.StringIO(res.output))
    assert parsed["days_to_earnings"].iloc[0] == 4


def test_screen_price_adjustment_flag_reaches_the_bar_scorer(monkeypatch):
    index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=300)
    close = pd.Series([100.0 * 1.002**i for i in range(300)], index=index)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": 1_000_000.0,
        }
    )
    captured: list[dict[str, object]] = []

    class RecordingFetcher:
        def __init__(self, **kwargs: object) -> None:
            captured.append(kwargs)

        def fetch(self, tickers, start, end):
            return {t: bars for t in tickers}

    monkeypatch.setattr(
        backtester_data,
        "build_price_fetcher",
        lambda **kwargs: RecordingFetcher(**kwargs),
    )

    frame = pd.DataFrame(
        [
            {
                "ticker": "NSE:AAA",
                "name": "AAA",
                "description": "Alpha Corp",
                "close": 100.0,
                "change": 1.0,
                "volume": 1_000_000,
                "market_cap_basic": 10_000_000_000,
            }
        ]
    )
    monkeypatch.setattr(
        scanner_module.TRADINGVIEW_SCANNER,
        "fetch",
        lambda plan, **kwargs: (1, frame, _AS_OF),
    )

    runner = CliRunner()
    splits_only = runner.invoke(
        cli,
        [
            "screen",
            "-m",
            "india",
            "-c",
            "momentum_12_1",
            "-n",
            "2",
            "--csv",
            "--price-adjustment",
            "splits_only",
        ],
    )

    assert splits_only.exit_code == 0, splits_only.output
    assert captured[-1]["auto_adjust"] is False

    default = runner.invoke(
        cli,
        ["screen", "-m", "india", "-c", "momentum_12_1", "-n", "2", "--csv"],
    )

    assert default.exit_code == 0, default.output
    assert captured[-1]["auto_adjust"] is True


def test_rolling_backtest_rejects_csv_with_dashboard():
    res = CliRunner().invoke(
        cli,
        [
            "backtest-rolling",
            "--tickers",
            "AAA",
            "--entry",
            "close > 0",
            "--csv",
            "--dashboard",
        ],
    )

    assert res.exit_code != 0
    assert "--csv and --dashboard cannot be used together" in res.output


def test_rolling_backtest_unknown_strategy_is_usage_error():
    res = CliRunner().invoke(
        cli,
        [
            "backtest-rolling",
            "--tickers",
            "AAA",
            "--strategy",
            "sma_cross",
        ],
    )

    assert res.exit_code != 0
    assert "Unknown strategy 'sma_cross'" in res.output


def _stub_env():
    bars_a = make_bars(n=60, seed=11, open_base=100.0)
    bars_b = make_bars(n=60, seed=12, open_base=50.0)
    spy = make_bars(n=60, seed=99, open_base=400.0)
    return StubPriceFetcher({"AAA": bars_a, "BBB": bars_b, "SPY": spy}), bars_a


def test_offline_run_with_injected_fetcher():
    fetcher, bars_a = _stub_env()
    runner = CliRunner()
    as_of = bars_a.index[39].date()
    res = runner.invoke(
        cli,
        [
            "backtest-historical",
            "--tickers",
            "AAA,BBB",
            "--as-of",
            as_of.isoformat(),
            "--hold",
            "5",
            "--top",
            "2",
            "--entry",
            "close > sma(close, 3)",
            "--initial-capital",
            "10000",
        ],
        obj=fetcher,
    )
    assert res.exit_code == 0, res.output
    assert "Total Return" in res.output
    assert "Performance" in res.output


def _rolling_argv(bars_a, *extra: str) -> list[str]:
    return [
        "backtest-rolling",
        "--tickers",
        "AAA,BBB",
        "--start",
        bars_a.index[0].date().isoformat(),
        "--end",
        bars_a.index[-1].date().isoformat(),
        "--hold",
        "5",
        "--top",
        "2",
        "--entry",
        "close > sma(close, 3)",
        "--initial-capital",
        "10000",
        *extra,
    ]


def test_rolling_compare_flag_prints_fixed_and_reinvested_slot_comparison():
    fetcher, bars_a = _stub_env()
    runner = CliRunner()

    result = runner.invoke(
        cli,
        _rolling_argv(bars_a, "--compare-reinvestment"),
        obj=fetcher,
    )

    assert result.exit_code == 0, result.output
    assert "Performance" in result.output
    assert "Equal slots" in result.output
    assert "Reinvested slots" in result.output


def test_rolling_comparison_covers_every_performance_metric():
    fetcher, bars_a = _stub_env()
    runner = CliRunner()

    result = runner.invoke(cli, _rolling_argv(bars_a), obj=fetcher)

    assert result.exit_code == 0, result.output
    for label in (
        "Sortino (rf hurdle)",
        "Calmar",
        "Avg Slot Occupancy",
        "Profit Factor",
    ):
        assert label in result.output


def test_rolling_compares_sizing_rules_by_default():
    fetcher, bars_a = _stub_env()
    runner = CliRunner()

    result = runner.invoke(cli, _rolling_argv(bars_a), obj=fetcher)

    assert result.exit_code == 0, result.output
    assert "Equal slots" in result.output
    assert "Reinvested slots" in result.output


def test_rolling_report_carries_the_sizing_comparison(tmp_path):
    fetcher, bars_a = _stub_env()
    report = tmp_path / "rolling.html"
    runner = CliRunner()

    result = runner.invoke(
        cli,
        _rolling_argv(bars_a, "--report", str(report)),
        obj=fetcher,
    )

    assert result.exit_code == 0, result.output
    html = report.read_text(encoding="utf-8")
    assert 'id="sizing-comparison-table"' in html
    assert "Equal slots vs reinvested slots" in html
    for column in SIZING_COMPARISON_COLUMNS:
        assert f"<th>{column}</th>" in html


def test_rolling_compounding_is_on_by_default():
    fetcher, bars_a = _stub_env()
    runner = CliRunner()

    result = runner.invoke(
        cli,
        _rolling_argv(bars_a, "--no-compare-reinvestment"),
        obj=fetcher,
    )

    assert result.exit_code == 0, result.output
    assert "compounding=on" in result.output
    assert "compounding=off" not in result.output


def test_rolling_header_says_na_when_the_rule_ignores_compounding():
    fetcher, bars_a = _stub_env()
    runner = CliRunner()

    result = runner.invoke(
        cli,
        _rolling_argv(
            bars_a,
            "--sizing",
            "reinvested_equal_slot",
            "--no-compounding",
            "--no-compare-reinvestment",
        ),
        obj=fetcher,
    )

    assert result.exit_code == 0, result.output
    assert "compounding=n/a" in result.output
    assert "compounding=off" not in result.output


def test_rolling_no_compounding_flag_freezes_slots():
    fetcher, bars_a = _stub_env()
    runner = CliRunner()

    result = runner.invoke(
        cli,
        _rolling_argv(bars_a, "--no-compounding", "--no-compare-reinvestment"),
        obj=fetcher,
    )

    assert result.exit_code == 0, result.output
    assert "compounding=off" in result.output


def test_rolling_no_compare_flag_leaves_the_report_single_column(tmp_path):
    fetcher, bars_a = _stub_env()
    report = tmp_path / "rolling.html"
    runner = CliRunner()

    result = runner.invoke(
        cli,
        _rolling_argv(bars_a, "--no-compare-reinvestment", "--report", str(report)),
        obj=fetcher,
    )

    assert result.exit_code == 0, result.output
    assert 'id="sizing-comparison-table"' not in report.read_text(encoding="utf-8")


def test_rolling_no_compare_flag_runs_one_simulation():
    fetcher, bars_a = _stub_env()
    runner = CliRunner()

    result = runner.invoke(
        cli,
        _rolling_argv(bars_a, "--no-compare-reinvestment"),
        obj=fetcher,
    )

    assert result.exit_code == 0, result.output
    assert "Reinvested slots" not in result.output
    assert "Value" in result.output


def test_csv_flag_emits_trade_ledger():
    fetcher, bars_a = _stub_env()
    runner = CliRunner()
    as_of = bars_a.index[39].date()
    res = runner.invoke(
        cli,
        [
            "backtest-historical",
            "--tickers",
            "AAA,BBB",
            "--as-of",
            as_of.isoformat(),
            "--hold",
            "5",
            "--top",
            "2",
            "--entry",
            "close > sma(close, 3)",
            "--csv",
        ],
        obj=fetcher,
    )
    assert res.exit_code == 0, res.output
    df = pd.read_csv(io.StringIO(res.output))
    for col in [
        "ticker",
        "rank",
        "signal_date",
        "entry_date",
        "entry_price",
        "exit_date",
        "exit_price",
        "exit_reason",
        "shares",
        "pnl",
        "return_pct",
    ]:
        assert col in df.columns
    assert sorted(df["rank"].tolist()) == list(range(1, len(df) + 1))


def _minimal_result(cfg):
    equity = pd.Series([cfg.initial_capital], index=pd.to_datetime([cfg.as_of]))
    return BacktestResult(
        config=cfg,
        trades=[],
        equity_curve=equity,
        benchmark_curve=equity,
        metrics={"total_return": 0.0, "trade_count": 0},
    )


@pytest.mark.parametrize(
    "document", ["false", "0", "[]", '""', "null", "~", "[1]", "!!null", '!!null ""']
)
def test_yaml_requires_a_mapping_even_for_falsey_values(tmp_path, document):
    path = tmp_path / "screener.yaml"
    path.write_text(document)
    result = CliRunner().invoke(cli, ["--config", str(path), "screen", "--help"])
    assert result.exit_code != 0
    assert "top-level mapping" in result.output


@pytest.mark.parametrize("document", ["", "# comment", "---", "--- # empty\n...", "{}"])
def test_empty_yaml_has_no_defaults(tmp_path, document):
    from screener.config import load_config

    path = tmp_path / "screener.yaml"
    path.write_text(document)
    assert load_config(path) == {}


@pytest.mark.parametrize("command", ["grid", "walk-forward", "research-report"])
def test_optimizer_explains_incompatible_register(command, tmp_path):
    db = tmp_path / "trials.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE trials (experiment_id, status, sharpe)")
    before = db.read_bytes()
    args = [
        "optimize",
        command,
        "--tickers",
        "AAA",
        "--entry",
        "close > 0",
        "--start",
        "2023-01-01",
        "--end",
        "2025-01-01",
        "--cache",
        str(tmp_path / "cache.sqlite"),
        "--trial-db",
        str(db),
    ]
    if command == "research-report":
        args.extend(["--out", str(tmp_path / "report")])
    result = CliRunner().invoke(cli, args, obj=StubPriceFetcher({}))
    assert result.exit_code == 1, result.output
    assert "Error: Incompatible trials table" in result.output
    assert "trial_key" in result.output and "--trial-db" in result.output
    assert db.read_bytes() == before


@pytest.mark.parametrize("command", ["grid", "walk-forward"])
def test_optimizer_rejects_empty_hold_grid(command):
    result = CliRunner().invoke(
        cli, ["optimize", command, "--hold", ",", "--years", "1"]
    )
    assert result.exit_code == 2
    assert "--hold" in result.output and "at least one hold period" in result.output


def test_yaml_config_supplies_command_defaults(tmp_path, monkeypatch):
    captured = {}

    def fake_run_backtest(cfg, fetcher):
        captured["cfg"] = cfg
        return _minimal_result(cfg)

    monkeypatch.setattr(historical_cli, "run_backtest", fake_run_backtest)
    path = tmp_path / "screener.yaml"
    path.write_text(
        """
backtest-historical:
  market: us
  as_of: "2026-04-30"
  tickers: AAA,BBB
  entry_expr: close > sma(close, 3)
  hold: 7
  top: 2
  initial_capital: 12345
"""
    )

    res = CliRunner().invoke(cli, ["--config", str(path), "backtest-historical"])

    assert res.exit_code == 0, res.output
    cfg = captured["cfg"]
    assert cfg.as_of == date(2026, 4, 30)
    assert cfg.tickers == ("AAA", "BBB")
    assert cfg.hold == 7
    assert cfg.top == 2
    assert cfg.initial_capital == 12345


def test_json_config_supplies_command_defaults(tmp_path, monkeypatch):
    captured = {}

    def fake_run_backtest(cfg, fetcher):
        captured["cfg"] = cfg
        return _minimal_result(cfg)

    monkeypatch.setattr(historical_cli, "run_backtest", fake_run_backtest)
    path = tmp_path / "screener.json"
    path.write_text(
        json.dumps(
            {
                "backtest-historical": {
                    "market": "india",
                    "as_of": "2026-04-30",
                    "tickers": "AAA,BBB",
                    "entry_expr": "close > sma(close, 3)",
                    "hold": 9,
                    "top": 3,
                }
            }
        )
    )

    res = CliRunner().invoke(cli, ["--config", str(path), "backtest-historical"])

    assert res.exit_code == 0, res.output
    cfg = captured["cfg"]
    assert cfg.market == "india"
    assert cfg.hold == 9
    assert cfg.top == 3


def test_cli_options_override_config_defaults(tmp_path, monkeypatch):
    captured = {}

    def fake_run_backtest(cfg, fetcher):
        captured["cfg"] = cfg
        return _minimal_result(cfg)

    monkeypatch.setattr(historical_cli, "run_backtest", fake_run_backtest)
    path = tmp_path / "screener.yaml"
    path.write_text(
        """
backtest-historical:
  market: us
  as_of: "2026-04-30"
  tickers: AAA
  entry_expr: close > sma(close, 3)
  hold: 7
"""
    )

    res = CliRunner().invoke(
        cli,
        ["--config", str(path), "backtest-historical", "--hold", "5"],
    )

    assert res.exit_code == 0, res.output
    assert captured["cfg"].hold == 5


def test_config_rejects_missing_file():
    res = CliRunner().invoke(
        cli,
        ["--config", "missing.yaml", "backtest-historical"],
    )

    assert res.exit_code != 0
    assert "Config file not found" in res.output


def test_config_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "screener.txt"
    path.write_text("{}")

    res = CliRunner().invoke(
        cli,
        ["--config", str(path), "backtest-historical"],
    )

    assert res.exit_code != 0
    assert "Unsupported config file extension" in res.output


def test_config_rejects_non_mapping_root(tmp_path):
    path = tmp_path / "screener.yaml"
    path.write_text("- backtest-historical")

    res = CliRunner().invoke(
        cli,
        ["--config", str(path), "backtest-historical"],
    )

    assert res.exit_code != 0
    assert "Config file must contain a top-level mapping" in res.output


def test_nested_optimize_config_supplies_defaults(tmp_path, monkeypatch):
    captured = {}

    def fake_grid_search(cfg, fetcher, parameter_grid, **kwargs):
        captured["cfg"] = cfg
        captured["parameter_grid"] = parameter_grid
        captured["kwargs"] = kwargs
        return []

    monkeypatch.setattr(optimize_cli, "grid_search", fake_grid_search)
    path = tmp_path / "screener.yaml"
    path.write_text(
        """
optimize:
  grid:
    market: us
    end_arg: "2026-04-30"
    tickers: AAA,BBB
    entry_expr: close > sma(close, 3)
    hold: "5,10"
    top: 2
    metric: total_return
    top_n: 4
"""
    )

    res = CliRunner().invoke(cli, ["--config", str(path), "optimize", "grid"])

    assert res.exit_code == 0, res.output
    assert captured["cfg"].tickers == ("AAA", "BBB")
    assert captured["parameter_grid"]["hold"] == [5, 10]
    assert captured["kwargs"]["metric"] == "total_return"
    assert captured["kwargs"]["top_n"] == 4


def test_optimize_grid_honours_the_compounding_flag(tmp_path, monkeypatch):
    captured = {}

    def fake_grid_search(cfg, fetcher, parameter_grid, **kwargs):
        captured["cfg"] = cfg
        return []

    monkeypatch.setattr(optimize_cli, "grid_search", fake_grid_search)
    argv = [
        "optimize",
        "grid",
        "--tickers",
        "AAA,BBB",
        "--entry",
        "close > sma(close, 3)",
        "--hold",
        "5",
    ]

    assert CliRunner().invoke(cli, argv).exit_code == 0
    assert captured["cfg"].compounding is True

    assert CliRunner().invoke(cli, [*argv, "--no-compounding"]).exit_code == 0
    assert captured["cfg"].compounding is False


def test_backtest_commands_reject_a_hold_below_one():
    fetcher, bars_a = _stub_env()
    runner = CliRunner()
    as_of = bars_a.index[39].date().isoformat()
    argv_by_command = {
        "backtest-historical": ["backtest-historical", "--as-of", as_of],
        "backtest-rolling": [
            "backtest-rolling",
            "--start",
            bars_a.index[0].date().isoformat(),
            "--end",
            bars_a.index[-1].date().isoformat(),
        ],
    }
    for command, head in argv_by_command.items():
        for value in ("0", "-5"):
            res = runner.invoke(
                cli,
                [
                    *head,
                    "--tickers",
                    "AAA,BBB",
                    "--entry",
                    "close > sma(close, 3)",
                    "--hold",
                    value,
                    "--top",
                    "2",
                ],
                obj=fetcher,
            )
            assert res.exit_code == 2, f"{command} --hold {value}: {res.output}"
            assert (
                f"Invalid value for '--hold': {value} is not in the range x>=1"
                in res.output
            ), f"{command} --hold {value}: {res.output}"


def test_backtest_historical_accepts_the_lowest_valid_hold():
    fetcher, bars_a = _stub_env()
    res = CliRunner().invoke(
        cli,
        [
            "backtest-historical",
            "--tickers",
            "AAA,BBB",
            "--as-of",
            bars_a.index[39].date().isoformat(),
            "--hold",
            "1",
            "--top",
            "2",
            "--entry",
            "close > sma(close, 3)",
            "--initial-capital",
            "10000",
        ],
        obj=fetcher,
    )

    assert res.exit_code == 0, res.output
    assert "Total Return" in res.output


def test_candidates_help_does_not_claim_the_screen_gives_the_same_answer():
    res = CliRunner().invoke(cli, ["backtest-rolling", "--help"])
    assert res.exit_code == 0
    help_text = " ".join(res.output.split())

    assert "same answer" not in help_text
    assert "next bar to fill on" in help_text
    assert "one bar behind the screen" in help_text
