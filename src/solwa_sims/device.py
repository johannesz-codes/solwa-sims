"""Validated representation of a SOLWA device."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MaterialSpec(BaseModel):
    """Permittivity source for homogeneous and patterned layers."""

    model_config = ConfigDict(extra="forbid")

    eps: float | complex | None = None
    n: float | None = None
    nk_file: Path | None = None

    @model_validator(mode="after")
    def exactly_one_source(self) -> "MaterialSpec":
        sources = [self.eps is not None, self.n is not None, self.nk_file is not None]
        if sum(sources) != 1:
            raise ValueError("material must define exactly one of eps, n, or nk_file")
        return self

    def is_wavelength_dependent(self) -> bool:
        return self.nk_file is not None


class ShapeSpec(BaseModel):
    """A geometry mask supported by the initial SOLWA adapter."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["rectangle", "square", "circle", "ellipse"]
    params: dict[str, float] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def params_are_numeric(cls, params: dict[str, float]) -> dict[str, float]:
        return {key: float(value) for key, value in params.items()}


class DeviceLayer(BaseModel):
    """One internal SOLWA layer."""

    model_config = ConfigDict(extra="forbid")

    name: str
    thickness: float = Field(gt=0)
    material: MaterialSpec | None = None
    background: MaterialSpec | None = None
    fill: MaterialSpec | None = None
    shape: ShapeSpec | None = None
    mu: float = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def validate_layer_materials(self) -> "DeviceLayer":
        if self.shape is None:
            if self.material is None:
                raise ValueError("homogeneous layers must define material")
            if self.background is not None or self.fill is not None:
                raise ValueError("homogeneous layers cannot define background or fill")
            return self

        if self.material is not None:
            raise ValueError("patterned layers must use background and fill, not material")
        if self.background is None or self.fill is None:
            raise ValueError("patterned layers must define background and fill")
        return self


class GeometrySettings(BaseModel):
    """Geometry grid and lattice constants used by SOLWA."""

    model_config = ConfigDict(extra="forbid")

    L: tuple[float, float]
    grid: tuple[int, int] = (100, 100)
    edge_sharpness: float = Field(default=1000.0, gt=0)

    @field_validator("L")
    @classmethod
    def lattice_is_positive(cls, value: tuple[float, float]) -> tuple[float, float]:
        if value[0] <= 0 or value[1] <= 0:
            raise ValueError("L values must be positive")
        return value

    @field_validator("grid")
    @classmethod
    def grid_is_positive(cls, value: tuple[int, int]) -> tuple[int, int]:
        if value[0] <= 0 or value[1] <= 0:
            raise ValueError("grid values must be positive")
        return value


class SimulationSettings(BaseModel):
    """SOLWA simulation defaults stored with the device."""

    model_config = ConfigDict(extra="forbid")

    order: tuple[int, int] = (3, 3)
    input: MaterialSpec = Field(default_factory=lambda: MaterialSpec(eps=1.0))
    output: MaterialSpec = Field(default_factory=lambda: MaterialSpec(eps=1.0))
    incident_angle: float = 0.0
    azimuthal_angle: float = 0.0
    dtype: Literal["complex64", "complex128"] = "complex64"
    geometry_dtype: Literal["float32", "float64"] = "float32"
    device: str = "cpu"

    @field_validator("order")
    @classmethod
    def order_is_non_negative(cls, value: tuple[int, int]) -> tuple[int, int]:
        if value[0] < 0 or value[1] < 0:
            raise ValueError("order values must be non-negative")
        return value


class SolwaDevice(BaseModel):
    """Validated physical structure plus SOLWA simulation defaults."""

    model_config = ConfigDict(extra="forbid")

    name: str
    units: str = "nm"
    geometry: GeometrySettings
    simulation: SimulationSettings = Field(default_factory=SimulationSettings)
    layers: list[DeviceLayer] = Field(min_length=1)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SolwaDevice":
        """Load and validate a device definition from YAML."""

        from .yaml_loader import load_device_from_yaml

        device = load_device_from_yaml(path)
        if not isinstance(device, cls):
            return cls.model_validate(device.model_dump())
        return device

    def build_simulation(self, wavelength: float, *, solve: bool = True) -> Any:
        """Create a configured ``solwa.rcwa`` object for one wavelength."""

        from .simulate import build_simulation

        return build_simulation(self, wavelength=wavelength, solve=solve)

    def simulate(
        self,
        wavelengths: float | list[float],
        *,
        orders: list[tuple[int, int]] | None = None,
        direction: str = "forward",
        port: str = "transmission",
        polarization: str = "xx",
        ref_order: tuple[int, int] = (0, 0),
    ) -> list[Any]:
        """Run a basic SOLWA S-parameter simulation for this device."""

        from .simulate import simulate_device

        return simulate_device(
            self,
            wavelengths=wavelengths,
            orders=orders,
            direction=direction,
            port=port,
            polarization=polarization,
            ref_order=ref_order,
        )

    # Future high-level operations, such as optimize(), should live here as
    # small delegating methods backed by dedicated modules rather than by
    # growing this domain model into a workflow implementation.

    def with_base_path(self, base_path: Path) -> "SolwaDevice":
        """Resolve relative material paths against the YAML file directory."""

        data = self.model_dump()
        for layer in data["layers"]:
            for key in ("material", "background", "fill"):
                spec = layer.get(key)
                if spec and spec.get("nk_file") is not None:
                    path = Path(spec["nk_file"])
                    if not path.is_absolute():
                        spec["nk_file"] = base_path / path
        return SolwaDevice.model_validate(data)


class SimulationRequest(BaseModel):
    """Options for one simulation run."""

    model_config = ConfigDict(extra="forbid")

    wavelengths: list[float]
    orders: list[tuple[int, int]] = Field(default_factory=lambda: [(0, 0)])
    direction: str = "forward"
    port: str = "transmission"
    polarization: str = "xx"
    ref_order: tuple[int, int] = (0, 0)

    @field_validator("wavelengths", mode="before")
    @classmethod
    def coerce_wavelengths(cls, value: Any) -> list[float]:
        if isinstance(value, (int, float)):
            return [float(value)]
        return [float(item) for item in value]

    @field_validator("wavelengths")
    @classmethod
    def wavelengths_are_positive(cls, value: list[float]) -> list[float]:
        if not value or any(item <= 0 for item in value):
            raise ValueError("wavelengths must contain positive values")
        return value
