#!/usr/bin/env python3
"""Repeatable benchmark regression gate for FastAtoms.

Measures core atomistic and phonon hot paths and compares wall-clock times
against a stored JSON baseline (default: ``benchmarks/baseline.json``).

Usage:
    python scripts/check_benchmarks.py --update   # record a new baseline
    python scripts/check_benchmarks.py            # fail on regressions > tolerance
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import fastatoms as fa


def _bench_median_ms(fn, repeats: int = 5, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


def run_suite() -> dict[str, float]:
    # 1. LJ 256-atom FCC Argon (cold + cached/warm)
    ar_unit = fa.Atoms("Ar", positions=[[0.0, 0.0, 0.0]], cell=[5.26, 5.26, 5.26], pbc=True)
    ar_sc = fa.make_supercell(ar_unit, [4, 4, 4]).atoms
    lj = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=8.0)
    ar_sc.calc = lj

    # 2. Phonon pipeline on FCC Ar
    ph = fa.make_phonons(ar_unit, supercell=[2, 2, 2], displacement=0.01)
    ph.run(lj)

    results = {
        "supercell_4x4x4_ms": _bench_median_ms(lambda: fa.make_supercell(ar_unit, [4, 4, 4]), repeats=7),
        "symmetry_ar_ms": _bench_median_ms(lambda: fa.find_symmetry(ar_unit), repeats=7),
        "lj_single_point_ms": _bench_median_ms(lambda: ar_sc.get_potential_energy(), repeats=7),
        "phonon_mesh_6x6x6_ms": _bench_median_ms(lambda: ph.compute_mesh(6, 6, 6, True), repeats=5),
        "phonon_velocity_matrix_ms": _bench_median_ms(lambda: ph.velocity_matrix([0.25, 0.1, 0.0]), repeats=7),
    }
    return {k: round(v, 4) for k, v in results.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="FastAtoms benchmark regression gate")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("benchmarks/baseline.json"),
        help="Path to JSON baseline file",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.50,
        help="Allowed fractional slowdown before failing (default: 0.50 = +50%%)",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Write current measurements as the new baseline",
    )
    args = parser.parse_args()

    current = run_suite()
    print("FastAtoms benchmark suite (median ms):")
    for k, v in current.items():
        print(f"  {k:<28s} {v:8.4f} ms")

    if args.update or not args.baseline.exists():
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(current, indent=2) + "\n")
        print(f"\nWrote baseline to {args.baseline}")
        return 0

    baseline = json.loads(args.baseline.read_text())
    failed = False
    print(f"\nComparing against {args.baseline} (tolerance: +{args.tolerance*100:.0f}%):")
    for key, cur in current.items():
        if key not in baseline:
            print(f"  [NEW]  {key}: {cur:.4f} ms")
            continue
        base = float(baseline[key])
        ratio = (cur - base) / max(base, 1e-6)
        status = "OK"
        if ratio > args.tolerance and cur - base > 0.05:
            status = "REGRESSION"
            failed = True
        print(f"  [{status:<10s}] {key:<26s} {base:7.4f} -> {cur:7.4f} ms ({ratio*100:+.1f}%)")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
