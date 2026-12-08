from __future__ import annotations

import importlib
from typing import Any

EXTRA_FOR_MODULE: dict[str, str] = {
    "yfinance": "prices",
    "openscreener": "prices",
    "jugaad_data": "india",
    "libsql_client": "usage",
}


def load(module: str) -> Any:
    root = module.split(".")[0]
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        extra = EXTRA_FOR_MODULE.get(root)
        failed_root = (getattr(exc, "name", None) or "").split(".")[0]
        if extra is None or failed_root != root:
            raise
        raise ImportError(
            f"{module} is not installed. It ships with the optional "
            f"{extra!r} extra: install `screener[{extra}]` (or "
            f"`screener[all]`) to use this feature."
        ) from exc


__all__ = ["EXTRA_FOR_MODULE", "load"]
