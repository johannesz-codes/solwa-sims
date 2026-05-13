# solwa-sims

`solwa-sims` is a small companion package for defining SOLWA simulation
structures in YAML and turning them into runnable `solwa.rcwa` setups.

The package is intentionally narrow. It mirrors the current SOLWA examples:
choose a wavelength, lattice `L`, Fourier `order`, input/output media,
incident angles, geometry grid, layer thicknesses, and optional geometry masks
that are mixed into layer permittivity tensors.

## Quickstart

```bash
pip install -e ".[test]"
python examples/run_device.py
pytest
```

Load a device and run a zeroth-order transmission query:

```python
from solwa_sims import SolwaDevice

device = SolwaDevice.from_yaml("examples/homogeneous_slab.yaml")
results = device.simulate(wavelengths=532.0)
print(results[0].s_parameters[(0, 0)])
```

For workflows that need the configured SOLWA object directly:

```python
sim = device.build_simulation(wavelength=532.0)
```

## YAML Schema

Top-level fields:

- `name`: device name.
- `units`: length units, usually `nm`.
- `geometry.L`: SOLWA lattice constants `[Lx, Ly]`.
- `geometry.grid`: geometry sampling `[nx, ny]`.
- `geometry.edge_sharpness`: smooth mask edge parameter passed to SOLWA geometry.
- `simulation.order`: Fourier truncation order `[x_order, y_order]`.
- `simulation.input` and `simulation.output`: material specs.
- `simulation.incident_angle` and `simulation.azimuthal_angle`: radians.
- `layers`: internal SOLWA layers in input-to-output order.

Material specs define exactly one of:

- `eps`: relative permittivity.
- `n`: refractive index, converted to `eps = n**2`.
- `nk_file`: path to SOLWA-compatible wavelength, n, k material data.

Homogeneous layer:

```yaml
- name: glass-slab
  thickness: 200.0
  material:
    n: 1.5
```

Patterned layer:

```yaml
- name: silicon-rectangle-in-air
  thickness: 300.0
  background:
    eps: 1.0
  fill:
    eps: 12.25
  shape:
    kind: rectangle
    params:
      Wx: 180.0
      Wy: 100.0
      Cx: 150.0
      Cy: 150.0
```

Supported initial shapes are `rectangle`, `square`, `circle`, and `ellipse`.
Shape `params` are passed directly to the matching `solwa.geometry` method.

## Examples

- `examples/homogeneous_slab.yaml`: lossless glass slab in air.
- `examples/rectangular_meta_atom.yaml`: one rectangular meta-atom layer in air.
- `examples/run_device.py`: loads YAML and runs `device.simulate(...)`.

## SOLWA Adapter Assumptions

The adapter uses the current SOLWA instance API:

```python
sim = solwa.rcwa(freq=1 / wavelength, order=order, L=L, dtype=..., device=...)
sim.add_input_layer(eps=...)
sim.add_output_layer(eps=...)
sim.set_incident_angle(inc_ang=..., azi_ang=...)
sim.add_layer(thickness=..., eps=...)
sim.solve_global_smatrix()
```

For patterned layers, `solwa_sims` builds a mask with `solwa.geometry` and
constructs `layer_eps = mask * fill_eps + (1 - mask) * background_eps`.

This MVP does not yet model boolean geometry combinations, topology arrays,
parameter sweeps, field plots, or optimization loops. Those should be added
only when they are needed by real workflows.
