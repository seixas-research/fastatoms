#!/usr/bin/env python3
"""Live MACE parity & benchmark: FastAtoms (binary-pipe worker) vs ASE.

Runs FastAtoms' Rust driver coupled to ``mace_env``'s MACE-MP-0 small model
and compares energy, forces, stress, relaxation, and short MD wall-clock
times directly against ASE running inside ``mace_env``.

Usage:
    /Users/leseixas/miniconda3/envs/fa_env/bin/python benchmarks/mace_benchmark.py
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

import fastatoms as fa

MACE_PYTHON = "/Users/leseixas/miniconda3/envs/mace_env/bin/python"
MODEL_NAME = "small"
MODEL_PATH = str(Path.home() / ".cache/mace/20231210mace128L0_energy_epoch249model")


def make_si8() -> fa.Atoms:
    a = 5.43
    frac = np.array([
        [0.00, 0.00, 0.00],
        [0.00, 0.50, 0.50],
        [0.50, 0.00, 0.50],
        [0.50, 0.50, 0.00],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ])
    # Slightly perturb atom 0 so forces are non-zero for parity/relaxation.
    frac[0, 0] += 0.015
    pos = frac * a
    return fa.Atoms("Si8", positions=pos, cell=[a, a, a], pbc=True)


def run_fastatoms(atoms: fa.Atoms, relax_steps: int = 15, md_steps: int = 10) -> dict:
    calc = fa.make_calculator("mace", model=MODEL_PATH, python=MACE_PYTHON, dtype="float64")
    a = atoms.copy()
    a.calc = calc

    t0 = time.perf_counter()
    e0 = float(a.get_potential_energy())
    f0 = np.asarray(a.get_forces(), dtype=float)
    s0 = np.asarray(a.get_stress(), dtype=float)
    load_plus_first_s = time.perf_counter() - t0

    # Steady-state single-point timing (5 perturbed evaluations)
    sp_times = []
    for k in range(5):
        p = a.copy()
        p.calc = calc
        p.positions[0, 0] += 0.002 * (k + 1)
        t1 = time.perf_counter()
        _ = p.get_potential_energy()
        _ = p.get_forces()
        sp_times.append((time.perf_counter() - t1) * 1000.0)
    sp_times.sort()

    # L-BFGS relaxation timing
    rel = atoms.copy()
    rel.calc = calc
    opt = fa.LBFGS(fmax=0.01, max_steps=relax_steps)
    t1 = time.perf_counter()
    opt_res = opt.run(rel)
    relax_s = time.perf_counter() - t1

    # Short NVE MD timing
    md_atoms = atoms.copy()
    md_atoms.calc = calc
    md = fa.make_dynamics(ensemble="nve", timestep=1.0, steps=md_steps)
    t1 = time.perf_counter()
    md.run(md_atoms, md_steps)
    md_s = time.perf_counter() - t1

    return {
        "energy_ev": e0,
        "forces": f0.tolist(),
        "stress": s0.tolist(),
        "load_plus_first_s": load_plus_first_s,
        "steady_sp_ms": sp_times[len(sp_times) // 2],
        "relax_steps": int(opt_res.steps),
        "relax_s": relax_s,
        "relax_energy_ev": float(rel.get_potential_energy()),
        "md_steps": md_steps,
        "md_s": md_s,
    }


def run_ase(atoms: fa.Atoms, relax_steps: int = 15, md_steps: int = 10) -> dict:
    payload = {
        "positions": np.asarray(atoms.positions, dtype=float).tolist(),
        "cell": np.asarray(atoms.cell.array, dtype=float).tolist(),
        "model_path": MODEL_PATH,
        "relax_steps": relax_steps,
        "md_steps": md_steps,
    }
    script = r"""
import json, sys, time
import numpy as np
from ase import Atoms, units
from ase.md.verlet import VelocityVerlet
from ase.optimize import BFGS
from mace.calculators import MACECalculator

data = json.loads(sys.stdin.read())
atoms = Atoms("Si8", positions=data["positions"], cell=data["cell"], pbc=True)
calc = MACECalculator(model_paths=data["model_path"], device="cpu", default_dtype="float64")
atoms.calc = calc

t0 = time.perf_counter()
e0 = float(atoms.get_potential_energy())
f0 = np.asarray(atoms.get_forces(), dtype=float)
s0 = np.asarray(atoms.get_stress(), dtype=float)
load_plus_first_s = time.perf_counter() - t0

sp_times = []
for k in range(5):
    p = atoms.copy()
    p.calc = calc
    p.positions[0, 0] += 0.002 * (k + 1)
    t1 = time.perf_counter()
    _ = p.get_potential_energy()
    _ = p.get_forces()
    sp_times.append((time.perf_counter() - t1) * 1000.0)
sp_times.sort()

rel = atoms.copy()
rel.calc = calc
opt = BFGS(rel, logfile=None)
t1 = time.perf_counter()
opt.run(fmax=0.01, steps=data["relax_steps"])
relax_s = time.perf_counter() - t1

md_atoms = atoms.copy()
md_atoms.calc = calc
dyn = VelocityVerlet(md_atoms, timestep=1.0 * units.fs)
t1 = time.perf_counter()
dyn.run(data["md_steps"])
md_s = time.perf_counter() - t1

print("RESULT_JSON:" + json.dumps({
    "energy_ev": e0,
    "forces": f0.tolist(),
    "stress": s0.tolist(),
    "load_plus_first_s": load_plus_first_s,
    "steady_sp_ms": sp_times[len(sp_times) // 2],
    "relax_steps": int(opt.nsteps),
    "relax_s": relax_s,
    "relax_energy_ev": float(rel.get_potential_energy()),
    "md_steps": data["md_steps"],
    "md_s": md_s,
}))
"""
    proc = subprocess.run(
        [MACE_PYTHON, "-c", script],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    raise RuntimeError(f"ASE script did not emit RESULT_JSON. stderr:\n{proc.stderr}")


def main() -> int:
    atoms = make_si8()
    print(f"Benchmarking MACE-MP-0 small on Si8 ({MODEL_PATH})")
    fa_res = run_fastatoms(atoms)
    ase_res = run_ase(atoms)

    de = abs(fa_res["energy_ev"] - ase_res["energy_ev"])
    df = np.max(np.abs(np.array(fa_res["forces"]) - np.array(ase_res["forces"])))
    ds = np.max(np.abs(np.array(fa_res["stress"]) - np.array(ase_res["stress"])))

    print("\n--- Numerical Parity (FastAtoms vs ASE) ---")
    print(f"  |dE|           : {de:.3e} eV")
    print(f"  max |dF|       : {df:.3e} eV/A")
    print(f"  max |dstress|  : {ds:.3e} eV/A^3")

    print("\n--- Timing Comparison ---")
    print(f"  steady SP (ms) : FastAtoms {fa_res['steady_sp_ms']:7.2f}  |  ASE {ase_res['steady_sp_ms']:7.2f}")
    print(f"  relax (s)      : FastAtoms {fa_res['relax_s']:7.3f} ({fa_res['relax_steps']} steps)  |  ASE {ase_res['relax_s']:7.3f} ({ase_res['relax_steps']} steps)")
    print(f"  MD (s)         : FastAtoms {fa_res['md_s']:7.3f} ({fa_res['md_steps']} steps)  |  ASE {ase_res['md_s']:7.3f} ({ase_res['md_steps']} steps)")

    assert de < 1e-8, f"energy mismatch: {de}"
    assert df < 1e-8, f"force mismatch: {df}"
    assert ds < 1e-8, f"stress mismatch: {ds}"
    print("\nParity PASSED (< 1e-8 across energy, forces, stress).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
