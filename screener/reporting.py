from __future__ import annotations

import json
import math
import os
import tempfile
import webbrowser
from collections.abc import Sequence
from datetime import datetime
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import pandas as pd


def json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, Real) and not isinstance(value, bool):
        as_float = float(value)
        if not math.isfinite(as_float):
            return None
        if isinstance(value, Integral):
            return int(value)
        return as_float
    return value


def dump_json_file(payload: Any, path: str | Path, *, allow_nan: bool = True) -> None:
    Path(path).write_text(
        json.dumps(payload, indent=2, default=str, allow_nan=allow_nan)
    )


def markdown_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def temp_report_path(prefix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    directory = Path(tempfile.gettempdir()) / "screener-reports"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{prefix}-{stamp}.html"


def open_report(path: str | Path) -> None:
    webbrowser.open(Path(path).resolve().as_uri())


def _is_wsl() -> bool:
    try:
        release = Path("/proc/sys/kernel/osrelease").read_text()
    except OSError:
        return False
    return "microsoft" in release.lower()


def windows_report_path(path: str | Path) -> str | None:
    if not _is_wsl():
        return None
    resolved = Path(path).resolve()
    parts = resolved.parts
    if len(parts) > 2 and parts[1] == "mnt" and len(parts[2]) == 1:
        drive = f"{parts[2].upper()}:"
        return "\\".join([drive, *parts[3:]]) if len(parts) > 3 else f"{drive}\\"
    distro = os.environ.get("WSL_DISTRO_NAME")
    if not distro:
        return None
    return "\\\\wsl.localhost\\" + distro + "\\" + "\\".join(parts[1:])


def report_path_lines(path: str | Path | None) -> list[str]:
    if path is None:
        return []
    lines = [f"Report: {path}"]
    windows = windows_report_path(path)
    if windows:
        lines.append(f"Windows: {windows}")
    return lines
