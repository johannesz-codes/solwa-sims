"""Thin adapter from validated devices to SOLWA simulations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .device import DeviceLayer, MaterialSpec, ShapeSpec, SimulationRequest, SolwaDevice


@dataclass(frozen=True)
class SimulationResult:
    """Compact result returned by :func:`simulate_device`."""

    wavelength: float
    simulation: Any
    s_parameters: dict[tuple[int, int], complex]


def build_simulation(device: SolwaDevice, wavelength: float, *, solve: bool = True) -> Any:
    """Create a configured ``solwa.rcwa`` object for one wavelength."""

    import solwa

    torch_device = torch.device(device.simulation.device)
    sim_dtype = _torch_dtype(device.simulation.dtype)
    geo_dtype = _torch_dtype(device.simulation.geometry_dtype)

    sim = solwa.rcwa(
        freq=1 / wavelength,
        order=list(device.simulation.order),
        L=list(device.geometry.L),
        dtype=sim_dtype,
        device=torch_device,
    )
    sim.add_input_layer(eps=_material_eps(device.simulation.input, wavelength, geo_dtype, torch_device))
    sim.add_output_layer(eps=_material_eps(device.simulation.output, wavelength, geo_dtype, torch_device))
    sim.set_incident_angle(
        inc_ang=device.simulation.incident_angle,
        azi_ang=device.simulation.azimuthal_angle,
    )

    geometry = solwa.geometry(
        Lx=device.geometry.L[0],
        Ly=device.geometry.L[1],
        nx=device.geometry.grid[0],
        ny=device.geometry.grid[1],
        edge_sharpness=device.geometry.edge_sharpness,
        dtype=geo_dtype,
        device=torch_device,
    )

    for layer in device.layers:
        sim.add_layer(
            thickness=layer.thickness,
            eps=_layer_eps(layer, geometry, wavelength, geo_dtype, torch_device),
            mu=layer.mu,
        )

    if solve:
        sim.solve_global_smatrix()
    return sim


def simulate_device(
    device: SolwaDevice,
    wavelengths: float | list[float],
    *,
    orders: list[tuple[int, int]] | None = None,
    direction: str = "forward",
    port: str = "transmission",
    polarization: str = "xx",
    ref_order: tuple[int, int] = (0, 0),
) -> list[SimulationResult]:
    """Run a basic SOLWA S-parameter simulation for one or more wavelengths."""

    request = SimulationRequest(
        wavelengths=wavelengths,
        orders=orders or [(0, 0)],
        direction=direction,
        port=port,
        polarization=polarization,
        ref_order=ref_order,
    )

    results: list[SimulationResult] = []
    for wavelength in request.wavelengths:
        sim = build_simulation(device, wavelength=wavelength, solve=True)
        values: dict[tuple[int, int], complex] = {}
        for order in request.orders:
            value = sim.S_parameters(
                orders=[list(order)],
                direction=request.direction,
                port=request.port,
                polarization=request.polarization,
                ref_order=list(request.ref_order),
            )
            values[order] = complex(value.detach().cpu().item())
        results.append(SimulationResult(wavelength=wavelength, simulation=sim, s_parameters=values))
    return results


def _layer_eps(
    layer: DeviceLayer,
    geometry: Any,
    wavelength: float,
    dtype: torch.dtype,
    device: torch.device,
) -> float | complex | torch.Tensor:
    if layer.shape is None:
        assert layer.material is not None
        return _material_eps(layer.material, wavelength, dtype, device)

    assert layer.background is not None
    assert layer.fill is not None
    mask = _shape_mask(layer.shape, geometry)
    fill_eps = _material_eps(layer.fill, wavelength, dtype, device)
    background_eps = _material_eps(layer.background, wavelength, dtype, device)
    return mask * fill_eps + (1.0 - mask) * background_eps


def _shape_mask(shape: ShapeSpec, geometry: Any) -> torch.Tensor:
    method = getattr(geometry, shape.kind)
    return method(**shape.params)


def _material_eps(
    material: MaterialSpec,
    wavelength: float,
    dtype: torch.dtype,
    device: torch.device,
) -> float | complex | torch.Tensor:
    if material.eps is not None:
        return material.eps
    if material.n is not None:
        return material.n**2
    if material.nk_file is not None:
        import solwa

        wavelength_tensor = torch.tensor(wavelength, dtype=dtype, device=device)
        return solwa.materials.Material(material.nk_file).apply(wavelength_tensor) ** 2
    raise ValueError("material has no usable eps source")


def _torch_dtype(name: str) -> torch.dtype:
    if name == "complex64":
        return torch.complex64
    if name == "complex128":
        return torch.complex128
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError(f"unsupported torch dtype: {name}")
