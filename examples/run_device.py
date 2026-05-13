"""Run a small SOLWA device simulation from YAML."""

from __future__ import annotations

from pathlib import Path

from solwa_sims import SolwaDevice


def main() -> None:
    device = SolwaDevice.from_yaml(Path(__file__).with_name("homogeneous_slab.yaml"))
    results = device.simulate(wavelengths=532.0)

    for result in results:
        print(f"wavelength: {result.wavelength:g} {device.units}")
        for order, value in result.s_parameters.items():
            print(f"  T{order}: {value}")


if __name__ == "__main__":
    main()
