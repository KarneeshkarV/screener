from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_TRADE_EXTENSION_MODULES = {
    "screener/backtester/models.py": "screener.backtester",
    "screener/strategies/trades.py": "screener.strategies",
    "screener/earnings_backtest/models.py": "screener.earnings_backtest",
    "screener/earnings_backtest/metrics.py": "screener.earnings_backtest",
    "screener/options/bt_models.py": "screener.options",
    "screener/options/cli.py": "screener.options",
}
_FEATURE_PACKAGES = (
    "screener.backtester",
    "screener.strategies",
    "screener.earnings_backtest",
    "screener.options",
)

_SEAM_MODULES = (
    "screener/config.py",
    "screener/fmp.py",
    "screener/resilience.py",
    "screener/providers.py",
    "screener/cache.py",
    "screener/markets.py",
)

# Every package a seam could reach up into. Wider than _FEATURE_PACKAGES:
# screener/cache.py once imported operator, unusual_volume and universes
# only to list their cache directories.
_SEAM_BANNED_PREFIXES = (
    *_FEATURE_PACKAGES,
    "screener.commands",
    "screener.operator",
    "screener.unusual_volume",
    "screener.universes",
    "screener.cli",
    "click",
)

_SCREEN_MODULES = (
    "screener/conviction.py",
    "screener/garp.py",
    "screener/minervini.py",
    "screener/rs_breakout.py",
)

_STRATEGY_MODULES = sorted(
    str(path.relative_to(_ROOT))
    for path in (_ROOT / "screener" / "strategies").rglob("*.py")
)
_BANNED_STRATEGY_IMPORTS = (
    "screener.backtester.core",
    "screener.backtester.signal_panel",
)


def _from_import_names(path: Path, node: ast.ImportFrom) -> set[str]:
    """Dotted names a ``from`` import can bind, with relative levels resolved.

    ``from screener import universes`` binds ``screener.universes``, so the
    imported names count as modules too, not only ``node.module``.
    """
    base = node.module or ""
    if node.level:
        package = path.relative_to(_ROOT).with_suffix("").parts[: -node.level]
        base = ".".join(part for part in (*package, base) if part)
    names = {base} if base else set()
    names.update(f"{base}.{alias.name}" if base else alias.name for alias in node.names)
    return names


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.update(_from_import_names(path, node))
    return imported


def _module_scope_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    imported: set[str] = set()

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Import):
                imported.update(alias.name for alias in child.names)
            elif isinstance(child, ast.ImportFrom):
                imported.update(_from_import_names(path, child))
            visit(child)

    visit(tree)
    return imported


@pytest.mark.parametrize("relative_path,own_package", _TRADE_EXTENSION_MODULES.items())
def test_trade_extension_modules_do_not_depend_on_other_features(
    relative_path: str, own_package: str
) -> None:
    imports = _imports(_ROOT / relative_path)
    cross_feature_imports = {
        module
        for module in imports
        for feature in _FEATURE_PACKAGES
        if module.startswith(feature) and not module.startswith(own_package)
    }
    assert not cross_feature_imports, (
        f"{relative_path} imports {sorted(cross_feature_imports)}: a trade "
        "extension may depend on screener.ledger, never on another feature. "
        "Move the shared helper down into the neutral layer."
    )


@pytest.mark.parametrize("relative_path", _SEAM_MODULES)
def test_seam_modules_do_not_import_feature_packages(relative_path: str) -> None:
    imports = _imports(_ROOT / relative_path)
    feature_imports = {
        module
        for module in imports
        for banned in _SEAM_BANNED_PREFIXES
        if module == banned or module.startswith(banned + ".")
    }
    assert not feature_imports, (
        f"seam module {relative_path} imports {sorted(feature_imports)}. "
        "Seams are called into, never out of: screener/fmp.py once imported "
        "load_env_file from screener/backtester/data.py, so the transport "
        "depended on its own caller. Move the shared helper down to the seam "
        "layer, and keep Click options in screener/commands/_options.py."
    )


def test_engine_does_not_import_its_click_adapter() -> None:
    imports = _imports(_ROOT / "screener/backtester/historical.py")
    adapters = {module for module in imports if module.endswith("_cli")}
    assert not adapters, (
        f"screener/backtester/historical.py imports {sorted(adapters)}. "
        "The engine once imported historical_cli to re-export the Click "
        "command, so loading the engine pulled in its own adapter. Register "
        "the command from screener/cli.py against historical_cli directly."
    )


def test_screen_candidates_do_not_import_backtest_cli_helpers() -> None:
    imports = _imports(_ROOT / "screener/screen_candidates.py")
    assert "screener.backtester.cli_common" not in imports, (
        "screener/screen_candidates.py once imported referenced_fundamental_fields "
        "from the backtest CLI helpers. It lives in screener.backtester.fundamentals."
    )


@pytest.mark.parametrize("relative_path", _SCREEN_MODULES)
def test_screen_domain_modules_do_not_import_click_adapters(
    relative_path: str,
) -> None:
    imports = _imports(_ROOT / relative_path)
    adapters = {module for module in imports if module.startswith("screener.commands")}
    assert not adapters, (
        f"{relative_path} imports Click adapters {sorted(adapters)}. "
        "screener/minervini.py once reached into screener.commands.rs_breakout "
        "for a universe loader. Move the shared loader into screener/universes.py."
    )


def test_fmp_transport_owns_api_key_resolution() -> None:
    imports = _imports(_ROOT / "screener/fmp.py")
    assert "screener.config" in imports
    assert not any(module.startswith("screener.backtester") for module in imports)


def test_neutral_ledger_has_no_feature_dependency() -> None:
    imports = _imports(_ROOT / "screener/ledger.py")
    feature_imports = {
        module
        for module in imports
        for feature in _FEATURE_PACKAGES
        if module.startswith(feature)
    }
    assert not feature_imports


@pytest.mark.parametrize("relative_path", _STRATEGY_MODULES)
def test_strategies_do_not_import_backtest_engine_at_module_scope(
    relative_path: str,
) -> None:
    imports = _module_scope_imports(_ROOT / relative_path)
    offenders = {
        module for module in imports if module.startswith(_BANNED_STRATEGY_IMPORTS)
    }
    assert not offenders, (
        f"{relative_path} imports {sorted(offenders)} at module scope. "
        "Stage 1 of the screen/backtest unification (420bfec) did this in "
        "screener/strategies/spec.py and pulled the whole rolling engine behind "
        "a strategy declaration. Defer the import into the function that needs it."
    )
