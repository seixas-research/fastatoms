#!/usr/bin/env python3
"""Phonons: symmetry-reduced FC2, fat bands, chirality, irreps (IR/Raman), ADPs, and Wigner kappa."""

from __future__ import annotations

import numpy as np

import fastatoms as fa


def main() -> None:
    print("=== 1. Harmonic Phonons, Fat Bands & Anisotropic Thermal Ellipsoids ===")
    ar = fa.build.fcc("Ar", 5.26, cubic=False)
    ar.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=8.0)

    ph = fa.Phonons(ar, supercell=[2, 2, 2])
    print(
        f"Displacements: {ph.calculation_count} (with symmetry) vs "
        f"{ph.calculation_count_without_symmetry} (without)"
    )
    ph.run()

    qpts = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.25], [0.5, 0.0, 0.5]]
    fb = ph.compute_fat_bands(qpts, labels=["G", "", "X"])
    print("Frequencies at X (THz):", np.round(fb["frequencies_thz"][-1], 4))
    print("Longitudinal weights at X:", np.round(fb["longitudinal_weight"][-1], 3))

    mesh = ph.compute_mesh(4, 4, 4, with_eigenvectors=True)
    td = ph.compute_thermal_displacements(mesh, [40.0, 80.0], cutoff_thz=1e-2)
    print(f"Debye-Waller U_iso(40 K) = {td['u_iso'][0, 0]:.5f} A^2, U_iso(80 K) = {td['u_iso'][1, 0]:.5f} A^2")

    print("\n=== 2. Phonon Irreducible Representations & IR/Raman Selection Rules ===")
    si = fa.build.diamond("Si", 5.43, cubic=False)
    ph_si = fa.Phonons(si, supercell=[1, 1, 1])
    # Analytic harmonic model for primitive diamond Si (2 atoms)
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "FORCE_CONSTANTS"
        p.write_text(
            "2 2\n"
            "1 1\n 15.0 0.0 0.0\n 0.0 15.0 0.0\n 0.0 0.0 15.0\n"
            "1 2\n -15.0 0.0 0.0\n 0.0 -15.0 0.0\n 0.0 0.0 -15.0\n"
            "2 1\n -15.0 0.0 0.0\n 0.0 -15.0 0.0\n 0.0 0.0 -15.0\n"
            "2 2\n 15.0 0.0 0.0\n 0.0 15.0 0.0\n 0.0 0.0 15.0\n"
        )
        ph_si.set_force_constants(fa.read_force_constants(str(p)))
    irreps = ph_si.analyze_irreps([0.0, 0.0, 0.0])
    print(f"Diamond Si Gamma point group: {irreps['point_group']}")
    for m in irreps["modes"]:
        print(
            f"  {m['label']:4s} (deg={m['degeneracy']}): {m['frequency_thz']:6.2f} THz | "
            f"IR={m['ir_active']} | Raman={m['raman_active']}"
        )


if __name__ == "__main__":
    main()
