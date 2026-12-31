#!/usr/bin/env python3
"""Packwood-preconditioned L-BFGS, ExpCellFilter (Frechet), and Solid-State NEB (SS-NEB)."""

from __future__ import annotations

import numpy as np

import fastatoms as fa


def main() -> None:
    print("=== 1. Packwood Exponential-Preconditioned L-BFGS ===")
    ar = fa.build.fcc("Ar", 5.05, cubic=True).repeat(2, 2, 2)
    rng = np.random.default_rng(7)
    ar.positions += rng.normal(0.0, 0.06, size=ar.positions.shape)
    ar.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=7.5)

    opt = fa.LBFGS(fmax=1e-4, preconditioner="exp")
    res = opt.run(ar)
    print(f"Preconditioned L-BFGS: converged={res.converged}, steps={res.steps}, E={res.energy:.6f} eV")

    print("\n=== 2. Exponential Cell Filter (FrechetCellFilter) Relaxation ===")
    cell_ar = fa.build.fcc("Ar", 5.00, cubic=True)
    cell_ar.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=7.5)
    res_cell = fa.LBFGS(fmax=1e-4, relax_cell=True, cell_filter="exp").run(cell_ar)
    print(
        f"ExpCellFilter L-BFGS : converged={res_cell.converged}, steps={res_cell.steps}, "
        f"a={cell_ar.cell.lengths[0]:.4f} A"
    )

    print("\n=== 3. Solid-State NEB (Coupled Cell + Atomic Phase Pathway) ===")
    init = fa.build.fcc("Ar", 5.26, cubic=True)
    init.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.5)
    fin = init.copy()
    fin.set_cell(np.diag([0.96, 0.96, 1.085]) @ fin.cell.array, scale_atoms=True)
    fin.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.5)

    ss = fa.run_ssneb(init, fin, images=5, spring_constant=0.3, climbing=False, max_steps=50)
    print(
        f"SS-NEB: steps={ss['steps']}, path_len={ss['reaction_coordinates'][-1]:.4f} A, "
        f"fwd_barrier={ss['forward_barrier']*1e3:.3f} meV"
    )


if __name__ == "__main__":
    main()
