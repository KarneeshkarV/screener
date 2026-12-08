from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal, Union, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from screener.indicators.frames import wilder_atr, wilder_rsi
from screener.indicators.plugins.supertrend import supertrend_dir


class PineError(Exception): ...


class PineSyntaxError(PineError): ...


class PineNameError(PineError): ...


SERIES_NAMES = {"open", "high", "low", "close", "volume", "adj_close"}
ROLLING_FUNCS = {"sma", "ema", "rsi", "highest", "lowest"}
FUNC_NAMES = ROLLING_FUNCS | {"atr", "supertrend", "crossover", "crossunder"}
BOOL_KEYWORDS = {"and", "or", "not", "true", "false"}


class Num(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: float


class Name(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str


class UnaryOp(BaseModel):
    model_config = ConfigDict(frozen=True)

    op: Literal["-", "+"]
    operand: Node


class Not(BaseModel):
    model_config = ConfigDict(frozen=True)

    operand: Node


class BinOp(BaseModel):
    model_config = ConfigDict(frozen=True)

    op: Literal["+", "-", "*", "/"]
    left: Node
    right: Node


class Compare(BaseModel):
    model_config = ConfigDict(frozen=True)

    op: Literal[">", ">=", "<", "<=", "==", "!="]
    left: Node
    right: Node


class BoolOp(BaseModel):
    model_config = ConfigDict(frozen=True)

    op: Literal["and", "or"]
    left: Node
    right: Node


class Call(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    args: list[Node]
    col: int


Node = Union[Num, Name, UnaryOp, Not, BinOp, Compare, BoolOp, Call]

UnaryOp.model_rebuild()
Not.model_rebuild()
BinOp.model_rebuild()
Compare.model_rebuild()
BoolOp.model_rebuild()
Call.model_rebuild()


_TWO_CHAR = {">=", "<=", "==", "!="}
_SINGLE_PUNCT = set("+-*/()><,")


class Token(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["num", "name", "op", "lp", "rp", "comma", "end"]
    value: str
    col: int


def _tokenize(expr: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and expr[i + 1].isdigit()):
            start = i
            saw_dot = ch == "."
            i += 1
            while i < n and (expr[i].isdigit() or (expr[i] == "." and not saw_dot)):
                if expr[i] == ".":
                    saw_dot = True
                i += 1
            tokens.append(Token(kind="num", value=expr[start:i], col=start))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (expr[i].isalnum() or expr[i] == "_"):
                i += 1
            tokens.append(Token(kind="name", value=expr[start:i], col=start))
            continue
        two = expr[i : i + 2]
        if two in _TWO_CHAR:
            tokens.append(Token(kind="op", value=two, col=i))
            i += 2
            continue
        if ch == "(":
            tokens.append(Token(kind="lp", value=ch, col=i))
            i += 1
            continue
        if ch == ")":
            tokens.append(Token(kind="rp", value=ch, col=i))
            i += 1
            continue
        if ch == ",":
            tokens.append(Token(kind="comma", value=ch, col=i))
            i += 1
            continue
        if ch in _SINGLE_PUNCT:
            tokens.append(Token(kind="op", value=ch, col=i))
            i += 1
            continue
        raise PineSyntaxError(f"Unexpected character {ch!r} at column {i}")
    tokens.append(Token(kind="end", value="", col=n))
    return tokens


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def consume(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, kind: str, value: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            expected = value or kind
            raise PineSyntaxError(
                f"Expected {expected!r} at column {tok.col}, got {tok.value!r}"
            )
        return self.consume()

    def parse(self) -> Node:
        node = self.parse_or()
        if self.peek().kind != "end":
            tok = self.peek()
            raise PineSyntaxError(f"Unexpected {tok.value!r} at column {tok.col}")
        return node

    def parse_or(self) -> Node:
        left = self.parse_and()
        while self.peek().kind == "name" and self.peek().value == "or":
            self.consume()
            right = self.parse_and()
            left = BoolOp(op="or", left=left, right=right)
        return left

    def parse_and(self) -> Node:
        left = self.parse_not()
        while self.peek().kind == "name" and self.peek().value == "and":
            self.consume()
            right = self.parse_not()
            left = BoolOp(op="and", left=left, right=right)
        return left

    def parse_not(self) -> Node:
        if self.peek().kind == "name" and self.peek().value == "not":
            self.consume()
            return Not(operand=self.parse_not())
        return self.parse_compare()

    def parse_compare(self) -> Node:
        left = self.parse_add()
        tok = self.peek()
        if tok.kind == "op" and tok.value in {">", ">=", "<", "<=", "==", "!="}:
            self.consume()
            right = self.parse_add()
            return Compare(
                op=cast(Literal[">", ">=", "<", "<=", "==", "!="], tok.value),
                left=left,
                right=right,
            )
        return left

    def parse_add(self) -> Node:
        left = self.parse_mul()
        while self.peek().kind == "op" and self.peek().value in {"+", "-"}:
            op = self.consume().value
            right = self.parse_mul()
            left = BinOp(
                op=cast(Literal["+", "-", "*", "/"], op), left=left, right=right
            )
        return left

    def parse_mul(self) -> Node:
        left = self.parse_unary()
        while self.peek().kind == "op" and self.peek().value in {"*", "/"}:
            op = self.consume().value
            right = self.parse_unary()
            left = BinOp(
                op=cast(Literal["+", "-", "*", "/"], op), left=left, right=right
            )
        return left

    def parse_unary(self) -> Node:
        if self.peek().kind == "op" and self.peek().value in {"+", "-"}:
            op = self.consume().value
            return UnaryOp(op=cast(Literal["-", "+"], op), operand=self.parse_unary())
        return self.parse_primary()

    def parse_primary(self) -> Node:
        tok = self.peek()
        if tok.kind == "num":
            self.consume()
            return Num(value=float(tok.value))
        if tok.kind == "lp":
            self.consume()
            node = self.parse_or()
            self.expect("rp")
            return node
        if tok.kind == "name":
            self.consume()
            if self.peek().kind == "lp":
                self.consume()
                args: list[Node] = []
                if self.peek().kind != "rp":
                    args.append(self.parse_or())
                    while self.peek().kind == "comma":
                        self.consume()
                        args.append(self.parse_or())
                self.expect("rp")
                return Call(name=tok.value, args=args, col=tok.col)
            if tok.value in {"true", "false"}:
                return Num(value=1.0 if tok.value == "true" else 0.0)
            return Name(name=tok.value)
        raise PineSyntaxError(f"Unexpected token {tok.value!r} at column {tok.col}")


def parse(expr: str) -> Node:
    if not expr or not expr.strip():
        raise PineSyntaxError("Empty expression")
    return _Parser(_tokenize(expr)).parse()


Vector = Union[pd.Series, pd.DataFrame]


class PanelBars:
    __slots__ = ("_frames", "columns", "index", "tickers")

    def __init__(
        self,
        frames: dict[str, pd.DataFrame],
        index: pd.Index,
        tickers: tuple[str, ...],
        columns: frozenset[str],
    ) -> None:
        self._frames = frames
        self.index = index
        self.tickers = tickers
        self.columns = columns

    @property
    def empty(self) -> bool:
        return len(self.index) == 0 or not self.tickers

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self._frames[name]


def _as_float(obj: Vector) -> Vector:
    if isinstance(obj, pd.DataFrame):
        if all(dt == np.float64 for dt in obj.dtypes):
            return obj
        return obj.astype(float)
    if obj.dtype == np.float64:
        return obj
    return obj.astype(float)


def _to_numeric(obj: Vector) -> Vector:
    if isinstance(obj, pd.DataFrame):
        if all(dt == np.float64 for dt in obj.dtypes):
            return obj
        coerced: pd.DataFrame = obj.apply(pd.to_numeric, errors="coerce")
        return coerced.astype(float)
    return _as_float(pd.to_numeric(obj, errors="coerce"))


def _broadcast(value, bars: pd.DataFrame | PanelBars) -> Vector:
    if isinstance(value, (pd.Series, pd.DataFrame)):
        return value
    if isinstance(bars, PanelBars):
        return pd.DataFrame(
            float(value), index=bars.index, columns=list(bars.tickers), dtype=float
        )
    return pd.Series(float(value), index=bars.index)


def _as_series(value, index: pd.Index) -> pd.Series:
    if isinstance(value, pd.Series):
        return value
    return pd.Series(float(value), index=index)


def _require_int_literal(node: Node, func: str, arg: str) -> int:
    if not isinstance(node, Num):
        raise PineSyntaxError(f"{func}() argument {arg!r} must be an integer literal")
    n = int(node.value)
    if n != node.value or n <= 0:
        raise PineSyntaxError(
            f"{func}() argument {arg!r} must be a positive integer, got {node.value}"
        )
    return n


def _rsi(source: Vector, length: int) -> Vector:
    return wilder_rsi(source, length, min_periods=length)


def _atr(bars: pd.DataFrame | PanelBars, length: int) -> Vector:
    if isinstance(bars, PanelBars):
        return wilder_atr(
            cast(pd.DataFrame, _as_float(bars["high"])),
            cast(pd.DataFrame, _as_float(bars["low"])),
            cast(pd.DataFrame, _as_float(bars["close"])),
            length,
            min_periods=length,
        )
    return wilder_atr(
        cast(pd.Series, _as_float(bars["high"])),
        cast(pd.Series, _as_float(bars["low"])),
        cast(pd.Series, _as_float(bars["close"])),
        length,
        min_periods=length,
    )


def _require_number_literal(node: Node, func: str, arg: str) -> float:
    if not isinstance(node, Num):
        raise PineSyntaxError(f"{func}() argument {arg!r} must be a numeric literal")
    if node.value <= 0:
        raise PineSyntaxError(
            f"{func}() argument {arg!r} must be positive, got {node.value}"
        )
    return float(node.value)


def _supertrend(bars: pd.DataFrame | PanelBars, period: int, mult: float) -> Vector:
    high = _as_float(bars["high"])
    low = _as_float(bars["low"])
    close = _as_float(bars["close"])
    if isinstance(bars, PanelBars):
        high_f = cast(pd.DataFrame, high)
        low_f = cast(pd.DataFrame, low)
        close_f = cast(pd.DataFrame, close)
        out = supertrend_dir(
            high_f.to_numpy(dtype=np.float64, copy=False),
            low_f.to_numpy(dtype=np.float64, copy=False),
            close_f.to_numpy(dtype=np.float64, copy=False),
            period=period,
            mult=mult,
        )
        return pd.DataFrame(
            np.asarray(out, dtype=np.float64),
            index=high_f.index,
            columns=high_f.columns,
        )
    return pd.Series(
        supertrend_dir(
            cast(pd.Series, high).to_numpy(copy=False),
            cast(pd.Series, low).to_numpy(copy=False),
            cast(pd.Series, close).to_numpy(copy=False),
            period=period,
            mult=mult,
        ).astype(np.float64),
        index=bars.index,
    )


def _crossover(a: Vector, b: Vector) -> Vector:
    a_now = a
    b_now = b
    a_prev = a.shift(1)
    b_prev = b.shift(1)
    known = a_now.notna() & b_now.notna() & a_prev.notna() & b_prev.notna()
    cond = (a_now > b_now) & (a_prev <= b_prev)
    return cond.astype("boolean").where(known.to_numpy())


def _crossunder(a: Vector, b: Vector) -> Vector:
    a_now = a
    b_now = b
    a_prev = a.shift(1)
    b_prev = b.shift(1)
    known = a_now.notna() & b_now.notna() & a_prev.notna() & b_prev.notna()
    cond = (a_now < b_now) & (a_prev >= b_prev)
    return cond.astype("boolean").where(known.to_numpy())


def _finite_expression_values(values: Vector) -> Vector:
    invalid = ~np.isfinite(values.to_numpy(dtype=float))
    return values.mask(invalid) if invalid.any() else values


def _expression_truth(values: Vector) -> Vector:
    if isinstance(values, pd.Series) and str(values.dtype) == "boolean":
        return values
    if isinstance(values, pd.DataFrame) and all(
        str(dt) == "boolean" for dt in values.dtypes
    ):
        return values
    finite = np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))
    return values.ne(0).astype("boolean").where(finite)


def _completed_expression_result(value: Any) -> Any:
    if isinstance(value, pd.Series) and str(value.dtype) == "boolean":
        return value.fillna(False).astype(bool)
    if isinstance(value, pd.DataFrame) and all(
        str(dt) == "boolean" for dt in value.dtypes
    ):
        return value.fillna(False).astype(bool)
    return value


def _series_from_name(name: str, bars: pd.DataFrame | PanelBars) -> Vector:
    if name == "adj_close":
        # with auto_adjust=True, close IS adjusted; alias them
        column = "adj_close" if "adj_close" in bars.columns else "close"
        return _finite_expression_values(_as_float(bars[column]))
    if name in SERIES_NAMES:
        if name not in bars.columns:
            raise PineNameError(f"Series {name!r} not available in bars DataFrame")
        return _finite_expression_values(_as_float(bars[name]))
    if name in bars.columns:
        return _finite_expression_values(_to_numeric(bars[name]))
    raise PineNameError(f"Unknown identifier: {name!r}")


def _node_key(node: Node) -> tuple:
    if isinstance(node, Num):
        return ("num", float(node.value))
    if isinstance(node, Name):
        return ("name", node.name)
    if isinstance(node, UnaryOp):
        return ("unary", node.op, _node_key(node.operand))
    if isinstance(node, Not):
        return ("not", _node_key(node.operand))
    if isinstance(node, BinOp):
        return ("bin", node.op, _node_key(node.left), _node_key(node.right))
    if isinstance(node, Compare):
        return ("compare", node.op, _node_key(node.left), _node_key(node.right))
    if isinstance(node, BoolOp):
        return ("bool", node.op, _node_key(node.left), _node_key(node.right))
    if isinstance(node, Call):
        return ("call", node.name, tuple(_node_key(arg) for arg in node.args))
    raise PineSyntaxError(f"Unknown AST node: {type(node).__name__}")


def _eval(
    node: Node,
    bars: pd.DataFrame | PanelBars,
    cache: dict[tuple, object] | None = None,
):
    if cache is None:
        cache = {}
    key = _node_key(node)
    cached = cache.get(key)
    if cached is not None:
        return cached

    result: object
    if isinstance(node, Num):
        result = float(node.value)
    elif isinstance(node, Name):
        result = _series_from_name(node.name, bars)
    elif isinstance(node, UnaryOp):
        val = _eval(node.operand, bars, cache)
        if node.op == "-":
            result = -val
        else:
            result = val
    elif isinstance(node, Not):
        val = _expression_truth(_broadcast(_eval(node.operand, bars, cache), bars))
        result = ~val
    elif isinstance(node, BinOp):
        left = _eval(node.left, bars, cache)
        right = _eval(node.right, bars, cache)
        if node.op == "+":
            result = left + right
        elif node.op == "-":
            result = left - right
        elif node.op == "*":
            result = left * right
        elif node.op == "/":
            result = left / right
        else:
            raise PineSyntaxError(f"Unknown operator: {node.op!r}")
    elif isinstance(node, Compare):
        left = _eval(node.left, bars, cache)
        right = _eval(node.right, bars, cache)
        ops = {
            ">": lambda a, b: a > b,
            ">=": lambda a, b: a >= b,
            "<": lambda a, b: a < b,
            "<=": lambda a, b: a <= b,
            "==": lambda a, b: a == b,
            "!=": lambda a, b: a != b,
        }
        left = _broadcast(left, bars)
        right = _broadcast(right, bars)
        known = np.isfinite(left.to_numpy(dtype=float, na_value=np.nan)) & np.isfinite(
            right.to_numpy(dtype=float, na_value=np.nan)
        )
        result = ops[node.op](left, right).astype("boolean").where(known)
    elif isinstance(node, BoolOp):
        left = _expression_truth(_broadcast(_eval(node.left, bars, cache), bars))
        right = _expression_truth(_broadcast(_eval(node.right, bars, cache), bars))
        if node.op == "and":
            result = left & right
        else:
            result = left | right
    elif isinstance(node, Call):
        result = _eval_call(node, bars, cache)
    else:
        raise PineSyntaxError(f"Unknown AST node: {type(node).__name__}")
    if isinstance(node, BinOp) and isinstance(result, (pd.Series, pd.DataFrame)):
        result = _finite_expression_values(result)
    cache[key] = result
    return result


def _eval_call(
    node: Call,
    bars: pd.DataFrame | PanelBars,
    cache: dict[tuple, object],
):
    name = node.name
    if name not in FUNC_NAMES:
        raise PineNameError(f"Unknown function: {name!r} at column {node.col}")
    if name in ROLLING_FUNCS:
        if len(node.args) != 2:
            raise PineSyntaxError(
                f"{name}() takes 2 arguments (source, length), got {len(node.args)}"
            )
        source_val = _broadcast(_eval(node.args[0], bars, cache), bars)
        length = _require_int_literal(node.args[1], name, "length")
        if name == "sma":
            return source_val.rolling(length, min_periods=length).mean()
        if name == "ema":
            return source_val.ewm(span=length, adjust=False, min_periods=length).mean()
        if name == "rsi":
            return _rsi(source_val, length)
        if name == "highest":
            return source_val.rolling(length, min_periods=length).max()
        if name == "lowest":
            return source_val.rolling(length, min_periods=length).min()
    if name == "atr":
        if len(node.args) != 1:
            raise PineSyntaxError(
                f"atr() takes 1 argument (length), got {len(node.args)}"
            )
        length = _require_int_literal(node.args[0], "atr", "length")
        return _atr(bars, length)
    if name == "supertrend":
        if len(node.args) != 2:
            raise PineSyntaxError(
                f"supertrend() takes 2 arguments (length, multiplier), "
                f"got {len(node.args)}"
            )
        length = _require_int_literal(node.args[0], "supertrend", "length")
        mult = _require_number_literal(node.args[1], "supertrend", "multiplier")
        return _supertrend(bars, length, mult)
    if name in {"crossover", "crossunder"}:
        if len(node.args) != 2:
            raise PineSyntaxError(f"{name}() takes 2 arguments, got {len(node.args)}")
        a = _broadcast(_eval(node.args[0], bars, cache), bars)
        b = _broadcast(_eval(node.args[1], bars, cache), bars)
        return _crossover(a, b) if name == "crossover" else _crossunder(a, b)
    raise PineNameError(f"Unknown function: {name!r}")


def evaluate(node: Node, bars: pd.DataFrame) -> pd.Series:
    if bars.empty:
        return pd.Series(dtype=float)
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(bars.columns)
    if missing:
        raise PineError(f"bars DataFrame missing columns: {sorted(missing)}")
    result = _completed_expression_result(_eval(node, bars))
    if isinstance(result, pd.Series):
        return result
    return _as_series(result, bars.index)


def evaluate_many(nodes: Iterable[Node], bars: pd.DataFrame) -> list[pd.Series]:
    nodes = list(nodes)
    if bars.empty:
        return [pd.Series(dtype=float) for _node in nodes]
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(bars.columns)
    if missing:
        raise PineError(f"bars DataFrame missing columns: {sorted(missing)}")
    cache: dict[tuple, object] = {}
    out: list[pd.Series] = []
    for node in nodes:
        result = _completed_expression_result(_eval(node, bars, cache))
        out.append(
            result if isinstance(result, pd.Series) else _as_series(result, bars.index)
        )
    return out


_REQUIRED_COLUMNS = frozenset({"open", "high", "low", "close", "volume"})


def _call_names(node: Node) -> set[str]:
    found: set[str] = set()

    def visit(n: Node) -> None:
        if isinstance(n, Call):
            found.add(n.name)
            for arg in n.args:
                visit(arg)
        elif isinstance(n, (BinOp, Compare, BoolOp)):
            visit(n.left)
            visit(n.right)
        elif isinstance(n, (UnaryOp, Not)):
            visit(n.operand)

    visit(node)
    return found


def _panel_column_names(node: Node) -> set[str]:
    names = set(collect_names(node))
    if "adj_close" in names:
        names.add("close")
    if {"atr", "supertrend"} & _call_names(node):
        names |= {"high", "low", "close"}
    return names


def _is_naive_numpy_datetime_index(index: pd.Index) -> bool:
    return (
        isinstance(index, pd.DatetimeIndex)
        and isinstance(index.dtype, np.dtype)
        and bool(np.issubdtype(index.dtype, np.datetime64))
    )


def panel_index_key(index: pd.Index) -> tuple[str, object] | None:
    if not index.is_unique:
        return None
    if _is_naive_numpy_datetime_index(index):
        index_key: object = index.to_numpy().view("i8").tobytes()
    else:
        try:
            index_key = tuple(index)
        except TypeError:
            return None
    return (str(index.dtype), index_key)


def _group_key(bars: pd.DataFrame, names: Iterable[str]) -> tuple | None:
    index_key = panel_index_key(bars.index)
    if index_key is None:
        return None
    columns = frozenset(bars.columns)
    if not _REQUIRED_COLUMNS <= columns:
        return None
    return (*index_key, frozenset(n for n in names if n in columns))


def _build_panel(
    tickers: tuple[str, ...],
    frames: list[pd.DataFrame],
    names: Iterable[str],
) -> PanelBars:
    index = frames[0].index
    columns = frozenset(frames[0].columns)
    labels = list(tickers)
    wide: dict[str, pd.DataFrame] = {}
    for name in names:
        if name not in columns:
            continue
        if name in SERIES_NAMES:
            columns_1d = [frame[name].to_numpy(dtype=float) for frame in frames]
        else:
            columns_1d = [
                pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
                for frame in frames
            ]
        block = np.empty((len(index), len(labels)), dtype=float)
        for position, values in enumerate(columns_1d):
            block[:, position] = values
        wide[name] = pd.DataFrame(block, index=index, columns=labels, copy=False)
    return PanelBars(wide, index, tickers, columns)


def _series_from_panel_column(
    values: np.ndarray, index: pd.Index, position: int
) -> pd.Series:
    return pd.Series(values[:, position], index=index, copy=False)


def _bool_array_from_series(series: pd.Series) -> np.ndarray:
    if series.dtype == bool:
        if not series.hasnans:
            return series.to_numpy(dtype=bool, copy=False)
        return series.fillna(False).to_numpy(dtype=bool)
    return _expression_truth(series).fillna(False).to_numpy(dtype=bool)


def _bool_block_from_frame(frame: pd.DataFrame) -> np.ndarray:
    if len(frame.columns) == 0:
        return np.empty((len(frame.index), 0), dtype=bool)
    if all(dt is bool or dt == np.dtype(bool) for dt in frame.dtypes):
        if not frame.isna().any().any():
            return frame.to_numpy(dtype=bool, copy=False)
        return frame.fillna(False).to_numpy(dtype=bool)
    return _expression_truth(frame).fillna(False).to_numpy(dtype=bool)


def evaluate_panel(
    node: Node,
    bars_by_ticker: dict[str, pd.DataFrame],
) -> dict[str, pd.Series | PineError]:
    return cast(
        dict[str, pd.Series | PineError],
        evaluate_panel_many((node,), bars_by_ticker, as_bool_array=False)[0],
    )


def evaluate_panel_many(
    nodes: Iterable[Node],
    bars_by_ticker: dict[str, pd.DataFrame],
    *,
    as_bool_array: bool = False,
) -> list[dict[str, pd.Series | np.ndarray | PineError]]:
    nodes = list(nodes)
    if not nodes:
        return []
    names: set[str] = set()
    for node in nodes:
        names.update(_panel_column_names(node))
    groups: dict[tuple, list[str]] = {}
    solo: list[str] = []
    for ticker, bars in bars_by_ticker.items():
        if bars is None or bars.empty:
            continue
        key = _group_key(bars, names)
        if key is None:
            solo.append(ticker)
        else:
            groups.setdefault(key, []).append(ticker)

    outputs: list[dict[str, pd.Series | np.ndarray | PineError]] = [
        {} for _node in nodes
    ]

    def _store_series(position: int, ticker: str, series: pd.Series) -> None:
        if as_bool_array:
            outputs[position][ticker] = _bool_array_from_series(series)
        else:
            outputs[position][ticker] = series

    def eval_one(ticker: str) -> None:
        try:
            results = evaluate_many(nodes, bars_by_ticker[ticker])
        except PineError:
            for position, node in enumerate(nodes):
                try:
                    _store_series(
                        position, ticker, evaluate(node, bars_by_ticker[ticker])
                    )
                except PineError as node_exc:
                    outputs[position][ticker] = node_exc
        else:
            for position, result in enumerate(results):
                _store_series(position, ticker, result)

    for ticker in solo:
        eval_one(ticker)

    for members in groups.values():
        if len(members) == 1:
            eval_one(members[0])
            continue
        tickers = tuple(members)
        frames = [bars_by_ticker[t] for t in tickers]
        try:
            panel = _build_panel(tickers, frames, names)
        except (PineError, TypeError, ValueError, OverflowError):
            for ticker in tickers:
                eval_one(ticker)
            continue
        cache: dict[tuple, object] = {}
        for node_position, node in enumerate(nodes):
            try:
                result = _completed_expression_result(
                    _broadcast(_eval(node, panel, cache), panel)
                )
            except (PineError, TypeError, ValueError):
                for ticker in tickers:
                    try:
                        _store_series(
                            node_position,
                            ticker,
                            evaluate(node, bars_by_ticker[ticker]),
                        )
                    except PineError as exc:
                        outputs[node_position][ticker] = exc
                continue
            frame = cast(pd.DataFrame, result)
            if as_bool_array:
                bool_block = _bool_block_from_frame(frame)
                for ticker_position, ticker in enumerate(tickers):
                    outputs[node_position][ticker] = np.array(
                        bool_block[:, ticker_position], copy=True, dtype=bool
                    )
            else:
                values = frame.to_numpy(copy=False)
                index = frame.index
                for ticker_position, ticker in enumerate(tickers):
                    outputs[node_position][ticker] = _series_from_panel_column(
                        values, index, ticker_position
                    )
    return outputs


def required_lookback(node: Node) -> int:

    def need(n: Node) -> int:
        if isinstance(n, Call):
            inner = max((need(arg) for arg in n.args), default=0)
            if (
                n.name in ROLLING_FUNCS
                and len(n.args) == 2
                and isinstance(n.args[1], Num)
            ):
                return need(n.args[0]) + int(n.args[1].value)
            if n.name == "atr" and len(n.args) == 1 and isinstance(n.args[0], Num):
                return max(inner, int(n.args[0].value))
            if (
                n.name == "supertrend"
                and len(n.args) == 2
                and isinstance(n.args[0], Num)
            ):
                return max(inner, int(n.args[0].value))
            if n.name in {"crossover", "crossunder"}:
                return max(inner, 1)
            return inner
        if isinstance(n, (BinOp, Compare, BoolOp)):
            return max(need(n.left), need(n.right))
        if isinstance(n, (UnaryOp, Not)):
            return need(n.operand)
        return 0

    return need(node)


def collect_names(node: Node) -> set[str]:
    names: set[str] = set()

    def visit(n: Node) -> None:
        if isinstance(n, Name):
            names.add(n.name)
        elif isinstance(n, Call):
            for arg in n.args:
                visit(arg)
        elif isinstance(n, (BinOp, Compare, BoolOp)):
            visit(n.left)
            visit(n.right)
        elif isinstance(n, (UnaryOp, Not)):
            visit(n.operand)

    visit(node)
    return names
