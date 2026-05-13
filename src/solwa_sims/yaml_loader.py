"""YAML loading for SOLWA device definitions."""

from __future__ import annotations

from pathlib import Path

import yaml

from .device import SolwaDevice


def load_device_from_yaml(path: str | Path) -> SolwaDevice:
    """Load and validate a SOLWA device YAML file."""

    yaml_path = Path(path)
    with yaml_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError("device YAML must contain a mapping at the top level")

    device = SolwaDevice.model_validate(data)
    return device.with_base_path(yaml_path.parent)
