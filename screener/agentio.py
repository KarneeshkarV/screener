from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from rich.console import Console
from rich.table import Table

AgentDetail = Literal["summary", "head", "full"]

DETAIL_LEVELS: tuple[AgentDetail, ...] = ("summary", "head", "full")

DEFAULT_DETAIL: AgentDetail = "head"

HEAD_ROWS = 5

#: Harness env vars that imply an agent is driving the CLI.
#:
#: Verified by dumping ``env`` from inside each harness on this machine,
#: except where noted. Do not add a var without checking that the harness
#: *sets* it rather than merely reading it -- ``CODEX_COMPANION_SESSION_ID``
#: looked like a codex marker but is exported by the companion plugin into
#: the surrounding shell, so it would fire outside codex entirely.
_AGENT_ENV_VARS = (
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CODEX_THREAD_ID",
    "OPENCODE",
    "OPENCODE_PID",
    "PI_CODING_AGENT",
    "CURSOR_AGENT",
    "AIDER_CHAT",
    "AI_AGENT",
)

_AGENT_WIDTH = 200


@dataclass
class _State:
    enabled: bool | None = None
    detail: AgentDetail | None = None


_state = _State()


def configure(enabled: bool | None = None, detail: AgentDetail | None = None) -> None:
    _state.enabled = enabled
    _state.detail = detail


def reset() -> None:
    _state.enabled = None
    _state.detail = None


def _env_flag(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return None


def is_agent_mode() -> bool:
    if _state.enabled is not None:
        return _state.enabled
    from_env = _env_flag("SCREENER_AGENT")
    if from_env is not None:
        return from_env
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return any(os.environ.get(name) for name in _AGENT_ENV_VARS)


def detail_level() -> AgentDetail:
    if _state.detail is not None:
        return _state.detail
    raw = (os.environ.get("SCREENER_AGENT_DETAIL") or "").strip().lower()
    for level in DETAIL_LEVELS:
        if raw == level:
            return level
    return DEFAULT_DETAIL


def spill_dir() -> Path:
    override = os.environ.get("SCREENER_AGENT_DIR")
    return Path(override).expanduser() if override else Path.home() / "tmp"


_PRESENTATION_FLAGS = ("--agent-detail", "--agent", "--no-agent")


def run_key() -> str:
    argv: list[str] = []
    skip_next = False
    for token in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if token in _PRESENTATION_FLAGS:
            skip_next = token == "--agent-detail"
            continue
        if token.startswith("--agent-detail="):
            continue
        argv.append(token)
    return hashlib.blake2b(" ".join(argv).encode(), digest_size=3).hexdigest()


def spill(df: pd.DataFrame, slug: str) -> Path:
    target = spill_dir() / f"{slug}-{run_key()}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


def get_console() -> Console:
    if not is_agent_mode():
        return Console()
    return Console(
        width=_AGENT_WIDTH,
        no_color=True,
        highlight=False,
        emoji=False,
        soft_wrap=False,
    )


def _table_rows(table: Table) -> list[list[str]]:
    columns = [list(column.cells) for column in table.columns]
    height = max((len(cells) for cells in columns), default=0)
    return [
        [str(cells[index]) if index < len(cells) else "" for cells in columns]
        for index in range(height)
    ]


def render_table(
    table: Table,
    console: Console,
    *,
    detail: AgentDetail | None = None,
    spill_path: Path | None = None,
) -> None:
    level = detail or detail_level()
    headers = [str(column.header) for column in table.columns]
    rows = _table_rows(table)
    limit = len(rows) if level == "full" else (0 if level == "summary" else HEAD_ROWS)

    title = str(table.title) if table.title else ""
    shown = rows[:limit]
    if title:
        console.print(f"{title}: {len(rows)} rows" if rows else title)

    if shown:
        widths = [
            max(len(headers[i]), *(len(row[i]) for row in shown))
            for i in range(len(headers))
        ]
        console.print("  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
        for row in shown:
            console.print(
                "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
            )

    hidden = len(rows) - len(shown)
    if spill_path is not None:
        suffix = f" ({hidden} more rows)" if hidden else ""
        console.print(f"full: {spill_path}{suffix}")
    elif hidden:
        console.print(f"... {hidden} more rows")


def kv_line(pairs: list[tuple[str, Any]], per_line: int = 4) -> list[str]:
    chunks = [pairs[i : i + per_line] for i in range(0, len(pairs), per_line)]
    return [" ".join(f"{key}={value}" for key, value in chunk) for chunk in chunks]


__all__ = [
    "DEFAULT_DETAIL",
    "DETAIL_LEVELS",
    "HEAD_ROWS",
    "AgentDetail",
    "configure",
    "detail_level",
    "get_console",
    "is_agent_mode",
    "kv_line",
    "render_table",
    "reset",
    "run_key",
    "spill",
    "spill_dir",
]
