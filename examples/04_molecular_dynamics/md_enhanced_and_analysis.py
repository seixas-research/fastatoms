#!/usr/bin/env python3
"""Modern MD ensembles (BAOAB, CSVR, C-rescale), enhanced sampling, and trajectory analysis."""

from __future__ import annotations

import numpy as np

import fastatoms as fa


def main() -> None:
    print("=== 1. BAOAB Langevin & CSVR + C-Rescale NPT ===")
    ar_baoab = fa.build.fcc("Ar", 5.30, cubic=True).repeat(2, 2, 2)
    ar_baoab.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.5)

    r_baoab = fa.run_md(ar_baoab, 40, timestep=2.0, temperature=50.0, integrator="baoab", seed=1)
    print(f"BAOAB completed={r_baoab.completed}, final T={r_baoab.history[-1].temperature:.1f} K")

    ar_npt = fa.build.fcc("Ar", 5.30, cubic=True).repeat(2, 2, 2)
    ar_npt.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.5)
    r_npt = fa.run_md(
        ar_npt,
        40,
        timestep=2.0,
        temperature=50.0,
        thermostat="csvr",
        barostat="c_rescale",
        pressure=0.0,
        seed=2,
    )
    print(
        f"CSVR + C-rescale NPT: completed={r_npt.completed}, "
        f"V_final={r_npt.history[-1].volume:.1f} A^3"
    )

    print("\n=== 2. Well-Tempered Metadynamics & Umbrella Bias ===")
    dimer = fa.Atoms("Ar2", [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]], cell=12.0, pbc=True)
    cv = fa.CollectiveVariable.distance(0, 1)
    umb = fa.UmbrellaBias(cv, target=3.85, spring_k=0.5)
    dimer.calc = fa.BiasCalculator(
        fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.0), [umb]
    )
    print(f"Biased dimer energy: {dimer.get_potential_energy():.6f} eV")

    print("\n=== 3. Adaptive CNA, Powder XRD & Steinhardt q6 ===")
    cu = fa.build.fcc("Cu", 3.61, cubic=True).repeat(2, 2, 2)
    cna = fa.analysis.adaptive_cna(cu)
    xrd = fa.analysis.powder_xrd(cu, two_theta_max_deg=70.0)
    q6 = fa.analysis.steinhardt_ql(cu, l=6, cutoff=3.0)
    print(f"Adaptive CNA (Cu FCC): {cna['counts']}")
    print(f"Powder XRD peaks     : {len(xrd['two_theta_deg'])} (first 2theta={xrd['two_theta_deg'][0]:.2f} deg)")
    print(f"Mean Steinhardt q6   : {float(np.mean(q6)):.4f} (ideal FCC = 0.5745)")


if __name__ == "__main__":
    main()
