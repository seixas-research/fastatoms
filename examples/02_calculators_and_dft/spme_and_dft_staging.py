#!/usr/bin/env python3
"""Smooth Particle Mesh Ewald (SPME), DFT dry-run staging, and Slurm script generation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

import fastatoms as fa


def main() -> None:
    print("=== 1. O(N log N) Smooth Particle Mesh Ewald (SPME) ===")
    nacl = fa.build.rocksalt("Na", "Cl", 5.64, cubic=True)
    nacl.positions[0] += [0.12, -0.08, 0.05]
    charges = [1.0 if z == 11 else -1.0 for z in nacl.get_atomic_numbers()]

    spme = fa.spme_evaluate(
        nacl, charges, cutoff=5.5, alpha=0.52, grid=[16, 16, 16], spline_order=6
    )
    print(f"SPME total energy : {spme['total_energy']:.6f} eV")
    print(f"  real / recip    : {spme['real_energy']:.6f} / {spme['reciprocal_energy']:.6f} eV")
    print(f"  max |F|         : {np.linalg.norm(spme['forces'], axis=1).max():.6f} eV/A")

    print("\n=== 2. Magnetic DFT Input Staging (VASP & Quantum ESPRESSO) ===")
    fe = fa.build.bcc("Fe", 2.86, cubic=True)
    fe.set_magmoms([2.2, -2.2])
    with tempfile.TemporaryDirectory() as tmp:
        vasp_dir = Path(tmp) / "vasp_fe"
        vasp = fa.VASP(xc="pbe", encut=450, kpts=[6, 6, 6], directory=str(vasp_dir))
        vasp.write_inputs(fe, str(vasp_dir))
        incar = (vasp_dir / "INCAR").read_text()
        print("VASP INCAR magnetic tags:")
        for line in incar.splitlines():
            if any(k in line for k in ("ISPIN", "MAGMOM", "ENCUT")):
                print(f"  {line}")

        slurm = fa.SlurmConfig(
            job_name="fe-afm-scf",
            partition="compute",
            nodes=1,
            ntasks_per_node=32,
            walltime="02:00:00",
        )
        script = slurm.render_script("mpirun -np 32 vasp_std", "fe-afm")
        print("\nGenerated Slurm header:")
        for line in script.splitlines()[:6]:
            print(f"  {line}")


if __name__ == "__main__":
    main()
