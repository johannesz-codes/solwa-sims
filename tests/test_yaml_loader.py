from pathlib import Path

import pytest
from pydantic import ValidationError

from solwa_sims import SolwaDevice, load_device_from_yaml


def test_load_valid_homogeneous_device() -> None:
    device = load_device_from_yaml(Path("examples/homogeneous_slab.yaml"))

    assert device.name == "homogeneous-glass-slab"
    assert device.geometry.L == (300.0, 300.0)
    assert device.simulation.order == (3, 3)
    assert device.layers[0].material is not None
    assert device.layers[0].material.n == 1.5


def test_device_from_yaml_loads_valid_homogeneous_device() -> None:
    device = SolwaDevice.from_yaml(Path("examples/homogeneous_slab.yaml"))

    assert device.name == "homogeneous-glass-slab"
    assert device.geometry.L == (300.0, 300.0)


def test_load_valid_patterned_device() -> None:
    device = load_device_from_yaml(Path("examples/rectangular_meta_atom.yaml"))

    layer = device.layers[0]
    assert layer.shape is not None
    assert layer.shape.kind == "rectangle"
    assert layer.fill is not None
    assert layer.background is not None


def test_invalid_yaml_rejects_patterned_layer_without_fill(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        """
name: bad-device
geometry:
  L: [300, 300]
layers:
  - name: incomplete-pattern
    thickness: 100
    background:
      eps: 1.0
    shape:
      kind: rectangle
      params:
        Wx: 100
        Wy: 100
        Cx: 150
        Cy: 150
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="patterned layers must define background and fill"):
        load_device_from_yaml(path)


def test_invalid_yaml_rejects_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        """
name: bad-device
geometry:
  L: [300, 300]
layers:
  - name: slab
    thickness: 100
    material:
      eps: 2.25
    unsupported: true
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        load_device_from_yaml(path)
