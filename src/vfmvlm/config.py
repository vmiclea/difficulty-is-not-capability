"""YAML configuration loading with ${ENV_VAR} expansion."""

import os
import re
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")
_ENV_DEFAULTS = {"VFMVLM_DATA_ROOT": str(PROJECT_ROOT / "dataset")}


def _expand(value):
    if isinstance(value, str):
        return _ENV_PATTERN.sub(
            lambda m: os.environ.get(m.group(1), _ENV_DEFAULTS.get(m.group(1), m.group(0))),
            value,
        )
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    return value


def load_config(name: str, config_dir: Path | None = None) -> dict:
    """Load configs/<name>.yaml and expand environment variables in string values."""
    path = Path(config_dir or CONFIG_DIR) / f"{name}.yaml"
    with open(path, encoding="utf-8") as file:
        return _expand(yaml.safe_load(file))
