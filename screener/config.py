from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
    field_validator,
    model_validator,
)

ConfigMap = dict[str, Any]

_DOTENV_LOADED = False


def load_env_file() -> None:
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    env_path = Path.cwd() / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip().strip('"').strip("'")
        os.environ[key] = value


class ConfigError(ValueError):
    """A config file is missing, unreadable, or not a valid mapping."""


class CliConfig(BaseModel):
    log_level: str | None = None
    log_json: bool | None = None

    model_config = ConfigDict(extra="allow")

    @model_validator(mode="before")
    @classmethod
    def _validate_payload(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            raise ValueError("Config file must contain a top-level mapping.")
        if not all(isinstance(key, str) for key in value):
            raise ValueError("Config file keys must be strings.")
        return value

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("log_level must not be empty.")
        return normalized

    def to_click_default_map(self) -> ConfigMap:
        return self.model_dump(exclude_none=True, mode="python")


def load_config(path: str | Path) -> ConfigMap:
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")
    if not config_path.is_file():
        raise ConfigError(f"Config path is not a file: {config_path}")

    suffix = config_path.suffix.lower()
    try:
        if suffix in {".yaml", ".yml"}:
            raw = config_path.read_text()
            loaded = yaml.safe_load(raw)
            if loaded is None:
                node = yaml.compose(raw, Loader=yaml.SafeLoader)
                # An empty YAML document has no scalar text, even after "---".
                if node is None or node.start_mark.index == node.end_mark.index:
                    loaded = {}
        elif suffix == ".json":
            loaded = json.loads(config_path.read_text())
        else:
            raise ConfigError(
                "Unsupported config file extension. Use .yaml, .yml, or .json."
            )
    except (OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Could not load config file {config_path}: {exc}") from exc

    try:
        return CliConfig.model_validate(loaded).to_click_default_map()
    except ValidationError as exc:
        message = exc.errors()[0]["msg"] if exc.errors() else str(exc)
        raise ConfigError(message) from exc
