#!/usr/bin/env python3
"""Comprehensive FastAtoms vs. ASE benchmark using MACE-MP-0 small (mace_env).

Measures:
  1. Single-point energy/forces/stress scaling across Si8, Si64, Si216
  2. Matched L-BFGS geometry relaxation (fmax=0.01 eV/A) on Si8 and Si64
  3. NVE MD throughput (ms/step) on Si8 (30 steps) and Si64 (10 steps)
  4. FastAtoms native symmetry-reduced phonon workflow + 12x12x12 mesh on Si2

Usage:
    /Users/leseixas/miniconda3/envs/fa_env/bin/python benchmarks/mace_full_benchmark.py
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

import fastatoms as fa

MACE_PYTHON = "/Users/leseixas/miniconda3/envs/mace_env/bin/python"
MODEL_PATH = str(Path.home() / ".cache/mace/20231210mace128L0_energy_epoch249model")


def make_si_supercell(rep: int, perturb: float = 0.015) -> fa.Atoms:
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
    base = fa.Atoms("Si8", positions=frac * a, cell=[a, a, a], pbc=True)
    sc = fa.make_supercell(base, [rep, rep, rep]).atoms if rep > 1 else base
    if perturb > 0:
        rng = np.random.default_rng(42)
        pos = np.asarray(sc.positions, dtype=float).copy()
        pos += rng.normal(0.0, perturb, size=pos.shape)
        sc.set_positions(pos)
    return sc


def make_si2_prim() -> fa.Atoms:
    a = 5.43
    cell = np.array([
        [0.0, a / 2, a / 2],
        [a / 2, 0.0, a / 2],
        [a / 2, a / 2, 0.0],
    ])
    pos = np.array([
        [0.0, 0.0, 0.0],
        [a / 4, a / 4, a / 4],
    ])
    return fa.Atoms("Si2", positions=pos, cell=cell, pbc=True)


def median_ms(fn, repeats: int = 5) -> float:
    vals = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        vals.append((time.perf_counter() - t0) * 1000.0)
    vals.sort()
    return vals[len(vals) // 2]


def run_fastatoms_suite(configs: dict[str, fa.Atoms]) -> dict:
    calc = fa.make_calculator("mace", model=MODEL_PATH, python=MACE_PYTHON, dtype="float64")
    # Warm up worker once
    warm = configs["Si8"].copy()
    warm.calc = calc
    _ = warm.get_potential_energy()

    out = {"sp_ms": {}, "energies": {}, "relax": {}, "md": {}}

    for name, atoms in configs.items():
        reps = 5 if name in ("Si8", "Si64") else 3
        a = atoms.copy()
        a.calc = calc
        e = float(a.get_potential_energy())
        out["energies"][name] = e

        idx = 0

        def step():
            nonlocal idx
            idx += 1
            p = atoms.copy()
            p.calc = calc
            p.positions[0, 0] += 0.001 * idx
            _ = p.get_potential_energy()
            _ = p.get_forces()
            _ = p.get_stress()

        out["sp_ms"][name] = median_ms(step, repeats=reps)

    # Matched L-BFGS relaxation
    for name, max_steps in [("Si8", 25), ("Si64", 15)]:
        rel = configs[name].copy()
        rel.calc = calc
        opt = fa.LBFGS(fmax=0.01, max_steps=max_steps)
        t0 = time.perf_counter()
        res = opt.run(rel)
        dt = time.perf_counter() - t0
        out["relax"][name] = {
            "time_s": dt,
            "steps": int(res.steps),
            "ms_per_step": dt * 1000.0 / max(int(res.steps), 1),
            "final_energy": float(rel.get_potential_energy()),
        }

    # NVE MD throughput
    for name, steps in [("Si8", 30), ("Si64", 10)]:
        a = configs[name].copy()
        a.calc = calc
        md = fa.make_dynamics(ensemble="nve", timestep=1.0, steps=steps)
        t0 = time.perf_counter()
        md.run(a, steps)
        dt = time.perf_counter() - t0
        out["md"][name] = {
            "time_s": dt,
            "steps": steps,
            "ms_per_step": dt * 1000.0 / steps,
        }

    # Native FastAtoms phonon workflow on Si2 primitive (2x2x2 supercell)
    si2 = make_si2_prim()
    ph = fa.make_phonons(si2, supercell=[2, 2, 2], displacement=0.01)
    t0 = time.perf_counter()
    ph.run(calc)
    ph_run_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    mesh = ph.compute_mesh(12, 12, 12, True)
    mesh_ms = (time.perf_counter() - t0) * 1000.0
    dos = mesh.dos(npts=201)
    tp = mesh.thermal_properties([300.0, 600.0])
    post_ms = (time.perf_counter() - t0) * 1000.0

    out["phonon"] = {
        "n_displacements": len(ph.displacements),
        "run_s": ph_run_s,
        "mesh_12x12x12_ms": mesh_ms,
        "mesh_plus_dos_tp_ms": post_ms,
        "cv_300k_j_mol_k": float(tp["heat_capacity_j_mol_k"][0]),
        "max_freq_thz": float(np.max(mesh.frequencies)),
    }
    return out


def run_ase_suite(configs: dict[str, fa.Atoms]) -> dict:
    payload = {
        "model_path": MODEL_PATH,
        "configs": {
            name: {
                "positions": np.asarray(a.positions, dtype=float).tolist(),
                "cell": np.asarray(a.cell.array, dtype=float).tolist(),
                "natoms": len(a),
            }
            for name, a in configs.items()
        },
    }
    script = r"""
import json, sys, time
import numpy as np
from ase import Atoms, units
from ase.md.verlet import VelocityVerlet
from ase.optimize import LBFGS
from mace.calculators import MACECalculator

data = json.loads(sys.stdin.read())
calc = MACECalculator(model_paths=data["model_path"], device="cpu", default_dtype="float64")
configs = {
    k: Atoms(f"Si{v['natoms']}", positions=v["positions"], cell=v["cell"], pbc=True)
    for k, v in data["configs"].items()
}

# Warm up
w = configs["Si8"].copy()
w.calc = calc
_ = w.get_potential_energy()

def median_ms(fn, repeats=5):
    vals = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        vals.append((time.perf_counter() - t0) * 1000.0)
    vals.sort()
    return vals[len(vals) // 2]

out = {"sp_ms": {}, "energies": {}, "relax": {}, "md": {}}

for name, atoms in configs.items():
    reps = 5 if name in ("Si8", "Si64") else 3
    a = atoms.copy()
    a.calc = calc
    out["energies"][name] = float(a.get_potential_energy())
    idx = [0]
    def step():
        idx[0] += 1
        p = atoms.copy()
        p.calc = calc
        p.positions[0, 0] += 0.001 * idx[0]
        _ = p.get_potential_energy()
        _ = p.get_forces()
        _ = p.get_stress()
    out["sp_ms"][name] = median_ms(step, repeats=reps)

for name, max_steps in [("Si8", 25), ("Si64", 15)]:
    rel = configs[name].copy()
    rel.calc = calc
    opt = LBFGS(rel, logfile=None)
    t0 = time.perf_counter()
    opt.run(fmax=0.01, steps=max_steps)
    dt = time.perf_counter() - t0
    out["relax"][name] = {
        "time_s": dt,
        "steps": int(opt.nsteps),
        "ms_per_step": dt * 1000.0 / max(int(opt.nsteps), 1),
        "final_energy": float(rel.get_potential_energy()),
    }

for name, steps in [("Si8", 30), ("Si64", 10)]:
    a = configs[name].copy()
    a.calc = calc
    dyn = VelocityVerlet(a, timestep=1.0 * units.fs)
    t0 = time.perf_counter()
    dyn.run(steps)
    dt = time.perf_counter() - t0
    out["md"][name] = {
        "time_s": dt,
        "steps": steps,
        "ms_per_step": dt * 1000.0 / steps,
    }

print("RESULT_JSON:" + json.dumps(out))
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
    raise RuntimeError(f"ASE benchmark failed:\n{proc.stderr}")


def main() -> int:
    configs = {
        "Si8": make_si_supercell(1),
        "Si64": make_si_supercell(2),
        "Si216": make_si_supercell(3),
    }
    print("Running comprehensive MACE-MP-0 small benchmark (FastAtoms vs. ASE)...")
    fa_out = run_fastatoms_suite(configs)
    ase_out = run_ase_suite(configs)

    print("\n=== 1. Single-Point Scaling (E + F + Stress, median ms) ===")
    for name in ("Si8", "Si64", "Si216"):
        tf = fa_out["sp_ms"][name]
        ta = ase_out["sp_ms"][name]
        de = abs(fa_out["energies"][name] - ase_out["energies"][name])
        print(f"  {name:<6s} | FastAtoms: {tf:8.2f} ms | ASE: {ta:8.2f} ms | speedup: {ta/tf:.2f}x | |dE|={de:.2e}")

    print("\n=== 2. Matched L-BFGS Relaxation (fmax=0.01 eV/A) ===")
    for name in ("Si8", "Si64"):
        rf, ra = fa_out["relax"][name], ase_out["relax"][name]
        print(
            f"  {name:<6s} | FA: {rf['time_s']:6.3f}s ({rf['steps']:2d} steps, {rf['ms_per_step']:6.2f} ms/st) "
            f"| ASE: {ra['time_s']:6.3f}s ({ra['steps']:2d} steps, {ra['ms_per_step']:6.2f} ms/st) "
            f"| total speedup: {ra['time_s']/rf['time_s']:.2f}x"
        )

    print("\n=== 3. NVE MD Throughput (ms/step) ===")
    for name in ("Si8", "Si64"):
        mf, ma = fa_out["md"][name], ase_out["md"][name]
        print(
            f"  {name:<6s} | FA: {mf['time_s']:6.3f}s ({mf['ms_per_step']:6.2f} ms/st) "
            f"| ASE: {ma['time_s']:6.3f}s ({ma['ms_per_step']:6.2f} ms/st) "
            f"| speedup: {ma['time_s']/mf['time_s']:.2f}x"
        )

    ph = fa_out["phonon"]
    print("\n=== 4. FastAtoms Native Phonon Workflow (Si2, 2x2x2 supercell) ===")
    print(f"  Symmetry-reduced displacements : {ph['n_displacements']}")
    print(f"  Force evaluations total        : {ph['run_s']:.3f} s")
    print(f"  12x12x12 mesh (1728 q-points)  : {ph['mesh_12x12x12_ms']:.2f} ms")
    print(f"  Mesh + DOS + thermal props     : {ph['mesh_plus_dos_tp_ms']:.2f} ms")
    print(f"  Max frequency                  : {ph['max_freq_thz']:.3f} THz")
    print(f"  Cv(300 K)                      : {ph['cv_300k_j_mol_k']:.2f} J/(mol·K)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
