#!/usr/bin/env python3
"""Structure building, Wulff nanoparticles, Wyckoff random crystals & mCIF/extxyz I/O."""

from __future__ import annotations

import tempfile
from pathlib import Path

import fastatoms as fa


def main() -> None:
    print("=== 1. Bulk, 2D & Nanotube Builders ===")
    si = fa.build.diamond("Si", 5.43, cubic=True)
    graphene = fa.build.graphene(a=2.46, vacuum=18.0, nx=2, ny=2)
    mos2 = fa.build.tmd("Mo", "S", vacuum=18.0)
    cnt = fa.build.nanotube(6, 0, length=2)
    wulff_ag = fa.build.wulff("Ag", "fcc", 4.09, {"111": 1.0, "100": 1.15}, atoms=200)
    print(f"Diamond Si   : {si.get_chemical_formula()} ({len(si)} atoms, SG={si.get_space_group().hermann_mauguin})")
    print(f"Graphene 2x2 : {graphene.get_chemical_formula()} ({len(graphene)} atoms)")
    print(f"1H-MoS2      : {mos2.get_chemical_formula()} ({len(mos2)} atoms)")
    print(f"(6,0) CNT    : {cnt.get_chemical_formula()} ({len(cnt)} atoms)")
    print(f"Wulff Ag     : {len(wulff_ag)} atoms")

    print("\n=== 2. Wyckoff-Driven Random Crystal Generator ===")
    nacl = fa.build.random_crystal(225, [("Na", 4), ("Cl", 4)], seed=7, volume=180.0)
    sg = fa.symmetry.analyse(nacl, 1e-2)
    print(f"Generated Na4Cl4: SG #{sg.number} ({sg.hermann_mauguin}), V={nacl.get_volume():.2f} A^3")

    print("\n=== 3. Multi-Format I/O (extxyz, LAMMPS, CIF, mCIF) ===")
    fe = fa.build.bcc("Fe", 2.86, cubic=True)
    fe.set_magmoms([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2]])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for ext in ("extxyz", "lmp", "cif", "mcif"):
            out = root / f"fe.{ext}"
            fa.write(str(out), fe)
            back = fa.read(str(out))
            print(f"  .{ext:6s} -> {len(back)} atoms, has_magmoms={back.has_magmoms}")


if __name__ == "__main__":
    main()
