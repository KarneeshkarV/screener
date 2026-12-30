from __future__ import annotations

from collections.abc import Callable, Sequence
import csv
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from screener.backtester.models import SUPPORTED_INTERVALS
from screener.gate_options import ADV_WINDOW_DEFAULT, gate_options
from screener.markets import MARKETS

if TYPE_CHECKING:
    from screener.backtester.slippage import SlippageModel

DEFAULT_BENCHMARK = {name: market.benchmark for name, market in MARKETS.items()}
DEFAULT_MIN_PRICE = {name: market.min_price for name, market in MARKETS.items()}
DEFAULT_MIN_ADV = {name: market.min_adv for name, market in MARKETS.items()}

RANK_EXIT_PRESETS = {"weekly": 5, "monthly": 21}

__all__ = ["ADV_WINDOW_DEFAULT"]


def parse_rank_exit(value: Any) -> tuple[int, bool] | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    preset = RANK_EXIT_PRESETS.get(text)
    if preset is not None:
        return preset, True
    try:
        parsed = int(text)
    except ValueError as exc:
        raise click.BadParameter(
            f"{value!r} is not 'weekly', 'monthly', or a positive integer"
        ) from exc
    if parsed < 1:
        raise click.BadParameter(f"{value!r} must be >= 1")
    return parsed, False


def resolve_strategy_exprs(
    strategy_name: str | None,
    entry_expr: str | None,
    exit_expr: str | None,
) -> tuple[str, str | None]:
    from screener.strategies.expressions import resolve_strategy

    if strategy_name:
        try:
            strategy = resolve_strategy(strategy_name)
        except KeyError as exc:
            raise click.UsageError(str(exc)) from exc
        entry_expr = entry_expr or strategy.entry
        exit_expr = exit_expr or strategy.exit
    if not entry_expr:
        raise click.UsageError("--entry (or --strategy) is required.")
    return entry_expr, exit_expr


def build_slippage_model(
    slippage_model: str,
    slippage_bps: float,
    half_spread_bps: float,
    vol_impact_k: float,
    *,
    spread_proxy: bool = False,
) -> SlippageModel:
    from screener.backtester.slippage import (
        CompositeSlippage,
        EstimatedHalfSpreadSlippage,
        FixedBpsSlippage,
        HalfSpreadSlippage,
        VolumeImpactSlippage,
    )

    model: SlippageModel
    if slippage_model == "fixed":
        model = FixedBpsSlippage(bps=float(slippage_bps))
    elif slippage_model == "half-spread":
        model = HalfSpreadSlippage(half_spread_bps=float(half_spread_bps))
    elif slippage_model == "vol-impact":
        model = VolumeImpactSlippage(k=float(vol_impact_k))
    else:
        model = CompositeSlippage(
            models=(
                FixedBpsSlippage(bps=float(slippage_bps)),
                HalfSpreadSlippage(half_spread_bps=float(half_spread_bps)),
                VolumeImpactSlippage(k=float(vol_impact_k)),
            )
        )
    if spread_proxy:
        return CompositeSlippage(models=(model, EstimatedHalfSpreadSlippage()))
    return model


def parse_partial_exits(partial_exit_args) -> tuple[tuple[float, float], ...]:
    if not partial_exit_args:
        return ()
    parsed: list[tuple[float, float]] = []
    for raw in partial_exit_args:
        try:
            profit_s, shares_s = raw.split(":", 1)
            parsed.append((float(profit_s), float(shares_s)))
        except ValueError as exc:
            raise click.UsageError(
                f"--partial-exit expects PROFIT_FRAC:SHARES_FRAC, got {raw!r}"
            ) from exc
    return tuple(parsed)


def sizing_options(command: Any) -> Any:
    from screener.backtester.sizing import available_sizing_rules

    options = [
        click.option(
            "--sizing",
            "sizing_rule",
            type=click.Choice(available_sizing_rules()),
            default="equal_slot",
            show_default=True,
            help=(
                "Per-entry position sizing. 'equal_slot' = one slot of current "
                "slot capital; 'reinvested_equal_slot' = marked equity divided "
                "by slots; risk rules size down from the current slot budget."
            ),
        ),
        click.option(
            "--compounding/--no-compounding",
            default=True,
            show_default=True,
            help=(
                "Grow the per-slot budget, and the equity the risk rules size "
                "against, with realized equity. Off freezes both at "
                "initial_capital/top and initial_capital, which de-levers a "
                "run that profits and understates its later volatility and "
                "drawdown. No effect under --sizing reinvested_equal_slot, "
                "which always sizes from marked-to-market equity."
            ),
        ),
        click.option(
            "--sizing-risk-pct",
            type=float,
            default=0.01,
            show_default=True,
            help=(
                "Fraction of equity risked per trade (fixed_risk/atr_risk) "
                "or daily volatility target (inverse_vol). Equity is realized "
                "equity, or initial capital under --no-compounding."
            ),
        ),
        click.option(
            "--sizing-position-pct",
            type=float,
            default=0.10,
            show_default=True,
            help=(
                "Fraction of equity per position (fixed_fraction). Equity is "
                "realized equity, or initial capital under --no-compounding."
            ),
        ),
        click.option(
            "--sizing-atr-window",
            type=int,
            default=14,
            show_default=True,
            help="ATR lookback (bars) for atr_risk sizing.",
        ),
        click.option(
            "--sizing-atr-multiple",
            type=float,
            default=2.0,
            show_default=True,
            help="ATR multiple treated as the risk-per-share for atr_risk sizing.",
        ),
        click.option(
            "--sizing-vol-window",
            type=int,
            default=20,
            show_default=True,
            help="Return-volatility lookback (bars) for inverse_vol sizing.",
        ),
        click.option(
            "--max-position-pct",
            type=click.FloatRange(min=0.0, max=1.0, min_open=True),
            default=None,
            help=(
                "Optional per-position cap as a fraction of sizing equity for "
                "risk/fraction rules (0 < x <= 1)."
            ),
        ),
    ]
    for option in reversed(options):
        command = option(command)
    return command


def intraday_options(command: Any) -> Any:
    options = [
        click.option(
            "--intraday-only",
            is_flag=True,
            default=False,
            help=(
                "Force positions flat on the last bar of each trading session "
                "(intraday intervals only; rejects --interval 1d)."
            ),
        ),
    ]
    for option in reversed(options):
        command = option(command)
    return command


def validate_sizing(sizing_rule: str, stop_loss: float | None) -> None:
    if sizing_rule == "fixed_risk" and (stop_loss is None or stop_loss <= 0):
        raise click.UsageError("--sizing fixed_risk requires --stop-loss.")


def resolve_min_filters(
    market: str,
    min_price: float | None,
    min_avg_dollar_volume: float | None,
) -> tuple[float | None, float | None]:
    resolved_min_price = (
        DEFAULT_MIN_PRICE.get(market) if min_price is None else min_price
    )
    if resolved_min_price == 0:
        resolved_min_price = None
    resolved_min_adv = (
        DEFAULT_MIN_ADV.get(market)
        if min_avg_dollar_volume is None
        else min_avg_dollar_volume
    )
    if resolved_min_adv == 0:
        resolved_min_adv = None
    return resolved_min_price, resolved_min_adv


OptionDecorator = Callable[[Any], Any]
OptionBuilder = Callable[[str], OptionDecorator]


def _opt_hold(mode: str) -> OptionDecorator:
    return click.option(
        "--hold",
        type=click.IntRange(min=1),
        default=20,
        help="Holding period (trading days).",
    )


def _opt_top(mode: str) -> OptionDecorator:
    help_text = (
        "Top N tickers to select."
        if mode == "historical"
        else "Concurrent portfolio slots."
    )
    return click.option("--top", type=int, default=10, help=help_text)


def _opt_entry(mode: str) -> OptionDecorator:
    return click.option(
        "--entry", "entry_expr", default=None, help="Pine-like entry expression."
    )


def _opt_exit(mode: str) -> OptionDecorator:
    return click.option(
        "--exit", "exit_expr", default=None, help="Pine-like exit expression."
    )


def _opt_strategy(mode: str) -> OptionDecorator:
    help_text = (
        "Named strategy shortcut. Explicit --entry and --exit expressions override the corresponding strategy expressions."
        if mode == "historical"
        else "Named strategy shortcut."
    )
    return click.option("--strategy", "strategy_name", default=None, help=help_text)


def _opt_stop_loss(mode: str) -> OptionDecorator:
    return click.option(
        "--stop-loss", type=float, default=None, help="Stop loss (fraction, e.g. 0.08)."
    )


def _opt_stop_atr(mode: str) -> OptionDecorator:
    return click.option(
        "--stop-atr",
        type=click.FloatRange(min=0.0, min_open=True),
        default=None,
        help=(
            "Per-ticker stop at N x ATR below the entry fill, replacing the flat "
            "--stop-loss. Measured at the signal bar; falls back to --stop-loss "
            "where ATR is undefined."
        ),
    )


def _opt_stop_atr_window(mode: str) -> OptionDecorator:
    return click.option(
        "--stop-atr-window",
        type=click.IntRange(min=1),
        default=14,
        show_default=True,
        help="ATR lookback for --stop-atr (trading bars).",
    )


def _opt_take_profit(mode: str) -> OptionDecorator:
    return click.option(
        "--take-profit", type=float, default=None, help="Take profit (fraction)."
    )


def _opt_trailing_stop(mode: str) -> OptionDecorator:
    return click.option(
        "--trailing-stop", type=float, default=None, help="Trailing stop (fraction)."
    )


def _opt_slippage_bps(mode: str) -> OptionDecorator:
    return click.option(
        "--slippage-bps", type=float, default=0.0, help="Slippage per fill (bps)."
    )


def _opt_commission_bps(mode: str) -> OptionDecorator:
    return click.option(
        "--commission-bps",
        type=float,
        default=0.0,
        help=(
            "Commission per fill (bps). Under 'india' or 'india_intraday' "
            "cost models, sets the brokerage rate in bps."
        ),
    )


def _opt_cost_model(mode: str) -> OptionDecorator:
    choices = ["flat", "india", "india_intraday", "us_vested"]
    help_text = (
        "Statutory fee model. 'flat' applies --commission-bps on every fill "
        "(legacy). 'india' applies NSE equity delivery fees (STT, stamp duty, "
        "exchange, SEBI, GST, IPFT). 'india_intraday' applies NSE equity "
        "intraday fees (sell-only 0.025% STT, buy-only 0.003% stamp duty). "
        "'us_vested' applies the Vested/DriveWealth US equity fee stack "
        "(brokerage cap, SEC Section 31, FINRA TAF)."
    )
    return click.option(
        "--cost-model",
        type=click.Choice(choices),
        default="flat",
        show_default=True,
        help=help_text,
    )


def _opt_initial_capital(mode: str) -> OptionDecorator:
    return click.option("--initial-capital", type=float, default=100_000.0)


def _opt_risk_free_rate(mode: str) -> OptionDecorator:
    return click.option(
        "--risk-free-rate",
        type=float,
        default=0.0,
        show_default=True,
        help=(
            "Annual risk-free *hurdle* for excess-return Sharpe, Sortino, PSR, "
            "and DSR (fraction, e.g. 0.06 for 6%). Default 0.0 keeps legacy "
            "zero-hurdle metrics. This is not cash interest credited to idle "
            "balances in the backtest."
        ),
    )


def _opt_benchmark(mode: str) -> OptionDecorator:
    return click.option(
        "--benchmark",
        default=None,
        help="Benchmark symbol (default: SPY for US, ^NSEI for India).",
    )


def _opt_tickers(mode: str) -> OptionDecorator:
    return click.option("--tickers", default=None, help="Comma-separated ticker list.")


def _opt_universe_file(mode: str) -> OptionDecorator:
    return click.option(
        "--universe-file", default=None, help="Path to newline-separated ticker file."
    )


def _opt_max_universe(mode: str) -> OptionDecorator:
    if mode == "historical":
        return click.option(
            "--max-universe",
            type=int,
            default=200,
            help="Cap supplied universe size before fetching prices. Pass 0 to disable.",
        )
    return click.option(
        "--max-universe",
        type=int,
        default=0,
        help="Cap universe size before fetching prices. Pass 0 to disable.",
    )


def _opt_min_price(mode: str) -> OptionDecorator:
    if mode != "historical":
        return gate_options("min-price")
    return click.option(
        "--min-price",
        type=float,
        default=None,
        help="Minimum as-of close to admit a ticker. Default: $1 (US) / ₹10 (India). Pass 0 to disable.",
    )


def _opt_min_avg_dollar_volume(mode: str) -> OptionDecorator:
    if mode != "historical":
        return gate_options("min-avg-dollar-volume")
    return click.option(
        "--min-avg-dollar-volume",
        type=float,
        default=None,
        help="Minimum rolling-mean turnover in market currency (INR for India; close*volume) over --adv-window. Default: $1,000 (US) / ₹100,000 (India). Pass 0 to disable.",
    )


def _opt_adv_window(mode: str) -> OptionDecorator:
    if mode != "historical":
        return gate_options("adv-window")
    return click.option(
        "--adv-window",
        type=int,
        default=ADV_WINDOW_DEFAULT,
        help="Lookback (bars) for average dollar-volume filter.",
    )


def _opt_refresh(mode: str) -> OptionDecorator:
    return click.option(
        "--refresh",
        is_flag=True,
        default=False,
        help="Bypass cached bars and re-download the price history.",
    )


def _opt_candidates(mode: str) -> OptionDecorator:
    return click.option(
        "--candidates",
        is_flag=True,
        default=False,
        help=(
            "Print the ranked candidate set for the last bar of the window and "
            "stop, running no trades. Same rule, same code as 'screener screen "
            "--universe', so the two are comparable, but a backtest only admits "
            "a signal bar that has a next bar to fill on, so against live data "
            "it reports one bar behind the screen."
        ),
    )


def _opt_min_score(mode: str) -> OptionDecorator:
    return gate_options("min-score")


def _opt_regime_filter(mode: str) -> OptionDecorator:
    return gate_options("regime-filter")


def _opt_sector_neutral(mode: str) -> OptionDecorator:
    return gate_options("sector-neutral")


def _opt_earnings_blackout(mode: str) -> OptionDecorator:
    return gate_options("earnings-blackout")


def _opt_slippage_model(mode: str) -> OptionDecorator:
    if mode == "historical":
        return click.option(
            "--slippage-model",
            type=click.Choice(["fixed", "half-spread", "vol-impact", "composite"]),
            default="fixed",
            help="Slippage model. 'fixed' = constant bps (legacy); 'half-spread' adds quoted-spread cost; 'vol-impact' adds Almgren-Chriss sqrt-law impact; 'composite' sums all three.",
        )
    return click.option(
        "--slippage-model",
        type=click.Choice(["fixed", "half-spread", "vol-impact", "composite"]),
        default="fixed",
    )


def _opt_half_spread_bps(mode: str) -> OptionDecorator:
    if mode == "historical":
        return click.option(
            "--half-spread-bps",
            type=float,
            default=0.0,
            help="Half-spread charged on every fill (bps). Used by half-spread/composite.",
        )
    return click.option("--half-spread-bps", type=float, default=0.0)


def _opt_vol_impact_k(mode: str) -> OptionDecorator:
    if mode == "historical":
        return click.option(
            "--vol-impact-k",
            type=float,
            default=0.1,
            help="Coefficient for sqrt-law market impact (vol-impact/composite).",
        )
    return click.option("--vol-impact-k", type=float, default=0.1)


def _opt_no_gap_fills(mode: str) -> OptionDecorator:
    if mode == "historical":
        return click.option(
            "--no-gap-fills",
            is_flag=True,
            default=False,
            help="Disable gap-aware stop/target fills (fills always at reference price).",
        )
    return click.option("--no-gap-fills", is_flag=True, default=False)


def _opt_entry_order(mode: str) -> OptionDecorator:
    if mode == "historical":
        return click.option(
            "--entry-order",
            type=click.Choice(["moo", "moc", "limit"]),
            default="moo",
            help="Entry order type. moo=next-bar open (default); moc=next-bar close; limit=limit order at close*(1 - entry_limit_bps/1e4).",
        )
    return click.option(
        "--entry-order", type=click.Choice(["moo", "moc", "limit"]), default="moo"
    )


def _opt_entry_limit_bps(mode: str) -> OptionDecorator:
    if mode == "historical":
        return click.option(
            "--entry-limit-bps",
            type=float,
            default=None,
            help="Discount below signal-bar close for limit entries (bps).",
        )
    return click.option("--entry-limit-bps", type=float, default=None)


def _opt_entry_limit_ttl(mode: str) -> OptionDecorator:
    return click.option(
        "--entry-limit-ttl",
        "entry_limit_ttl_bars",
        type=click.IntRange(min=0),
        default=1,
        show_default=True,
        help="Max ticker bars a limit entry stays open (0 disables expiry).",
    )


def _opt_limit_fill_mode(mode: str) -> OptionDecorator:
    return click.option(
        "--limit-fill-mode",
        type=click.Choice(["trade_through", "touch"]),
        default="trade_through",
        show_default=True,
        help="Limit fill rule: trade_through requires low/open < limit; touch allows <= limit.",
    )


def _opt_max_volume_participation(mode: str) -> OptionDecorator:
    return click.option(
        "--max-volume-participation",
        type=click.FloatRange(min=0.0, max=1.0, min_open=True),
        default=None,
        help="Optional cap on entry shares as a fraction of causal ADV (or bar volume for MOC).",
    )


def _opt_block_circuit_lock_buys(mode: str) -> OptionDecorator:
    return click.option(
        "--block-circuit-lock-buys",
        is_flag=True,
        default=False,
        help="Reject India entry fills on flat upper-circuit locked bars.",
    )


def bootstrap_options(*, research: bool = False) -> OptionDecorator:
    from screener.backtester.bootstrap import DEFAULT_BLOCKS, validate_block_options

    def parse_blocks(
        ctx: click.Context, param: click.Parameter, value: str
    ) -> tuple[int, ...]:
        if value.strip().lower() == "none":
            return ()
        try:
            blocks = tuple(int(text) for text in value.split(","))
        except ValueError as exc:
            raise click.BadParameter(
                "Use comma-separated positive integers or none."
            ) from exc
        try:
            validate_block_options("circular", blocks)
        except ValueError as exc:
            raise click.BadParameter(str(exc)) from exc
        return blocks

    def decorate(command: Any) -> Any:
        command = click.option(
            "--mc-sensitivity-blocks" if research else "--sensitivity-blocks",
            "mc_sensitivity_blocks",
            default=",".join(map(str, DEFAULT_BLOCKS)),
            callback=parse_blocks,
            show_default=True,
            help="Compare these block lengths in bars. Use none to skip the comparison.",
        )(command)
        return click.option(
            "--mc-method" if research else "--bootstrap-method",
            "mc_bootstrap_method",
            type=click.Choice(["circular", "stationary"]),
            default="circular",
            show_default=True,
            help="Use fixed circular blocks or stationary blocks with the given mean length.",
        )(command)

    return decorate


def execution_options(command: Any) -> Any:
    from screener.backtester.execution_evidence import load_execution_evidence

    def _read_evidence(
        ctx: click.Context, param: click.Parameter, value: Path | None
    ) -> Any:
        if value is None:
            return None
        try:
            return load_execution_evidence(value)
        except (ValueError, OSError, csv.Error) as exc:
            raise click.BadParameter(str(exc)) from exc

    command = click.option(
        "--max-exit-volume-participation",
        type=click.FloatRange(min=0.0, max=1.0, min_open=True),
        help="Limit sales to a fraction of both prior average volume and actual bar volume. Carry unsold shares forward.",
    )(command)
    command = click.option(
        "--block-circuit-lock-sells",
        is_flag=True,
        help="Stress Indian exits by blocking flat lower-circuit bars. Dated evidence overrides the proxy.",
    )(command)
    return click.option(
        "--execution-evidence",
        type=click.Path(exists=True, file_okay=False, path_type=Path),
        callback=_read_evidence,
        help="Directory with PIT securities.csv and optional settlements.csv and sell_locks.csv. Enables frozen holdings.",
    )(command)


def missing_quote_option(mode: str) -> OptionDecorator:
    return click.option(
        "--missing-quote-policy",
        type=click.Choice(["assume_delisted", "freeze"]),
        default="assume_delisted",
        show_default=True,
        help="After three missed sessions assume a sale at the last mark, or freeze the holding until trading resumes.",
    )


def _opt_delisting_haircut(mode: str) -> OptionDecorator:
    return click.option(
        "--delisting-haircut",
        type=click.FloatRange(min=0.0, max=1.0),
        default=0.0,
        show_default=True,
        help="Fractional haircut applied to last close when a holding delists mid-run.",
    )


def _opt_partial_exit(mode: str) -> OptionDecorator:
    help_text = (
        "Scale-out tier as 'PROFIT_FRAC:SHARES_FRAC' (e.g. 0.05:0.5 = close half at +5%). Repeat to configure multiple tiers."
        if mode == "historical"
        else "Scale-out tier as PROFIT_FRAC:SHARES_FRAC."
    )
    return click.option(
        "--partial-exit", "partial_exit_args", multiple=True, help=help_text
    )


def _opt_price_adjustment(mode: str) -> OptionDecorator:
    if mode == "historical":
        return click.option(
            "--price-adjustment",
            type=click.Choice(["full", "splits_only", "none"]),
            default="full",
            help="Price-adjustment regime. full=legacy (yfinance auto_adjust=True); splits_only=split-adjust OHLC and credit dividends as cash; none=raw OHLC.",
        )
    return click.option(
        "--price-adjustment",
        type=click.Choice(["full", "splits_only", "none"]),
        default="full",
    )


def _opt_interval(mode: str) -> OptionDecorator:
    return click.option(
        "--interval",
        type=click.Choice(list(SUPPORTED_INTERVALS)),
        default="1d",
        show_default=True,
        help=(
            "Bar interval. Intraday values (1h/30m/15m/5m/1m) fetch from yfinance "
            "and are subject to its history caps (1m ~30d, 15m/30m ~60d, 1h ~730d)."
        ),
    )


def _opt_csv(mode: str) -> OptionDecorator:
    return click.option(
        "--csv", "output_csv", is_flag=True, help="Emit trade ledger as CSV."
    )


def _opt_report(mode: str) -> OptionDecorator:
    from pathlib import Path

    return click.option(
        "--report",
        "report_path",
        type=click.Path(dir_okay=False, path_type=Path),
        default=None,
        help="Write a static, self-contained HTML tear-sheet to this file.",
    )


def _opt_open_report(mode: str) -> OptionDecorator:
    return click.option(
        "--open-report",
        is_flag=True,
        default=False,
        help="Open the generated HTML report in the default browser.",
    )


_OPTION_BUILDERS: dict[str, OptionBuilder] = {
    "hold": _opt_hold,
    "top": _opt_top,
    "entry": _opt_entry,
    "exit": _opt_exit,
    "strategy": _opt_strategy,
    "stop-loss": _opt_stop_loss,
    "stop-atr": _opt_stop_atr,
    "stop-atr-window": _opt_stop_atr_window,
    "take-profit": _opt_take_profit,
    "trailing-stop": _opt_trailing_stop,
    "slippage-bps": _opt_slippage_bps,
    "commission-bps": _opt_commission_bps,
    "cost-model": _opt_cost_model,
    "initial-capital": _opt_initial_capital,
    "risk-free-rate": _opt_risk_free_rate,
    "benchmark": _opt_benchmark,
    "tickers": _opt_tickers,
    "universe-file": _opt_universe_file,
    "max-universe": _opt_max_universe,
    "min-price": _opt_min_price,
    "min-avg-dollar-volume": _opt_min_avg_dollar_volume,
    "adv-window": _opt_adv_window,
    "min-score": _opt_min_score,
    "refresh": _opt_refresh,
    "candidates": _opt_candidates,
    "regime-filter": _opt_regime_filter,
    "sector-neutral": _opt_sector_neutral,
    "earnings-blackout": _opt_earnings_blackout,
    "slippage-model": _opt_slippage_model,
    "half-spread-bps": _opt_half_spread_bps,
    "vol-impact-k": _opt_vol_impact_k,
    "no-gap-fills": _opt_no_gap_fills,
    "entry-order": _opt_entry_order,
    "entry-limit-bps": _opt_entry_limit_bps,
    "entry-limit-ttl": _opt_entry_limit_ttl,
    "limit-fill-mode": _opt_limit_fill_mode,
    "max-volume-participation": _opt_max_volume_participation,
    "block-circuit-lock-buys": _opt_block_circuit_lock_buys,
    "delisting-haircut": _opt_delisting_haircut,
    "missing-quote-policy": missing_quote_option,
    "partial-exit": _opt_partial_exit,
    "price-adjustment": _opt_price_adjustment,
    "interval": _opt_interval,
    "csv": _opt_csv,
    "report": _opt_report,
    "open-report": _opt_open_report,
}


def backtest_options(mode: str, *names: str) -> OptionDecorator:

    def decorator(command: Any) -> Any:
        for name in reversed(names):
            command = _OPTION_BUILDERS[name](mode)(command)
        return command

    return decorator


def parse_ticker_list(tickers: str | None) -> tuple[str, ...] | None:
    if not tickers:
        return None
    return tuple(t.strip() for t in tickers.split(",") if t.strip())


def build_backtest_fetcher(
    ctx_obj: Any, *, price_adjustment: str, interval: str, refresh: bool = False
):
    from screener.backtester.data import build_price_fetcher
    from screener.commands._options import get_price_fetcher

    return get_price_fetcher(
        ctx_obj,
        builder=build_price_fetcher,
        auto_adjust=price_adjustment == "full",
        interval=interval,
        refresh=refresh,
    )


def resolve_report_path(
    report_path: Path | None,
    output_csv: bool,
    prefix: str,
    *,
    open_report: bool = False,
) -> Path | None:
    if report_path is not None:
        return report_path
    if output_csv:
        return None
    from screener import agentio

    if agentio.is_agent_mode() and not open_report:
        return None
    from screener.reporting import temp_report_path

    return temp_report_path(prefix)


def write_tearsheet(
    result: Any,
    path: Path,
    *,
    title: str,
    extra_notes: Sequence[str],
    sizing_comparison: tuple[Any, Any] | None = None,
    monte_carlo: tuple[Any, Any] | None = None,
) -> None:
    from screener.backtester.tearsheet import render_tearsheet

    render_tearsheet(
        result,
        path,
        title=title,
        extra_notes=list(extra_notes),
        sizing_comparison=sizing_comparison,
        monte_carlo=monte_carlo,
    )
