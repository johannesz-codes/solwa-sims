import sys
import types
from pathlib import Path

import torch

from solwa_sims import SolwaDevice, build_simulation, load_device_from_yaml


class FakeGeometry:
    def __init__(self, Lx, Ly, nx, ny, edge_sharpness, dtype, device):
        self.Lx = Lx
        self.Ly = Ly
        self.nx = nx
        self.ny = ny
        self.edge_sharpness = edge_sharpness
        self.dtype = dtype
        self.device = device

    def rectangle(self, Wx, Wy, Cx, Cy, theta=0.0):
        return torch.ones((self.nx, self.ny), dtype=self.dtype, device=self.device)


class FakeRcwa:
    def __init__(self, freq, order, L, dtype, device):
        self.freq = freq
        self.order = order
        self.L = L
        self.dtype = dtype
        self.device = device
        self.layers = []
        self.solved = False

    def add_input_layer(self, eps=1.0, mu=1.0):
        self.input_eps = eps

    def add_output_layer(self, eps=1.0, mu=1.0):
        self.output_eps = eps

    def set_incident_angle(self, inc_ang, azi_ang, angle_layer="input"):
        self.inc_ang = inc_ang
        self.azi_ang = azi_ang

    def add_layer(self, thickness, eps=1.0, mu=1.0):
        self.layers.append((thickness, eps, mu))

    def solve_global_smatrix(self):
        self.solved = True

    def S_parameters(self, orders, direction, port, polarization, ref_order):
        self.s_parameter_args = {
            "orders": orders,
            "direction": direction,
            "port": port,
            "polarization": polarization,
            "ref_order": ref_order,
        }
        return torch.tensor(0.5 + 0.25j, dtype=self.dtype, device=self.device)


def test_build_simulation_maps_device_to_solwa_calls(monkeypatch) -> None:
    fake_solwa = types.SimpleNamespace(rcwa=FakeRcwa, geometry=FakeGeometry)
    monkeypatch.setitem(sys.modules, "solwa", fake_solwa)

    device = load_device_from_yaml(Path("examples/rectangular_meta_atom.yaml"))
    sim = build_simulation(device, wavelength=532.0)

    assert sim.freq == 1 / 532.0
    assert sim.order == [5, 5]
    assert sim.L == [300.0, 300.0]
    assert sim.input_eps == 1.0
    assert sim.output_eps == 1.46**2
    assert len(sim.layers) == 1
    assert sim.layers[0][0] == 300.0
    assert sim.layers[0][1].shape == (100, 100)
    assert sim.solved is True


def test_device_build_simulation_delegates_to_adapter(monkeypatch) -> None:
    fake_solwa = types.SimpleNamespace(rcwa=FakeRcwa, geometry=FakeGeometry)
    monkeypatch.setitem(sys.modules, "solwa", fake_solwa)

    device = SolwaDevice.from_yaml(Path("examples/rectangular_meta_atom.yaml"))
    sim = device.build_simulation(wavelength=532.0)

    assert sim.freq == 1 / 532.0
    assert sim.solved is True


def test_device_simulate_delegates_to_adapter(monkeypatch) -> None:
    fake_solwa = types.SimpleNamespace(rcwa=FakeRcwa, geometry=FakeGeometry)
    monkeypatch.setitem(sys.modules, "solwa", fake_solwa)

    device = SolwaDevice.from_yaml(Path("examples/homogeneous_slab.yaml"))
    results = device.simulate(wavelengths=532.0)

    assert len(results) == 1
    assert results[0].wavelength == 532.0
    assert results[0].s_parameters[(0, 0)] == 0.5 + 0.25j
    assert results[0].simulation.s_parameter_args == {
        "orders": [[0, 0]],
        "direction": "forward",
        "port": "transmission",
        "polarization": "xx",
        "ref_order": [0, 0],
    }
