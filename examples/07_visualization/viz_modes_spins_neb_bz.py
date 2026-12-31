#!/usr/bin/env python3
"""Scientific visualization: interactive HTML5 3D viewers (modes, NEB, spins, BZ) & exporters."""

from __future__ import annotations

import tempfile
from pathlib import Path

import fastatoms as fa


def main() -> None:
    out_dir = Path(tempfile.mkdtemp(prefix="fastatoms_viz_"))
    print(f"Writing visualization artifacts to: {out_dir}")

    # 1. Interactive 3D Phonon Dispersion + Live Vibrational Mode Viewer + .axsf/.molden/.vtu
    ar = fa.build.fcc("Ar", 5.26, cubic=False)
    ar.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=8.0)
    ph = fa.Phonons(ar, supercell=[2, 2, 2])
    ph.run()

    qpts = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.25], [0.5, 0.0, 0.5]]
    v_modes = fa.viz.show_modes(ph, qpoints=qpts, labels=["G", "", "X"], supercell=(2, 2, 2))
    modes_html = v_modes.save(out_dir / "phonon_modes.html")
    ph.write_mode_axsf(str(out_dir / "mode_X.axsf"), [0.5, 0.0, 0.5], band=2, supercell=[2, 2, 2])
    ph.write_mode_molden(str(out_dir / "modes_gamma.molden"))
    print(f"  Saved interactive phonon viewer : {modes_html.name} ({modes_html.stat().st_size} bytes)")

    # 2. Interactive 3D Magnetic Spin-Texture Viewer + ParaView .vtu
    fe = fa.build.bcc("Fe", 2.86, cubic=True)
    fe.set_magmoms([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2]])
    v_spin = fa.viz.show_structure(fe, title="AFM BCC Fe Spin Texture")
    spin_html = v_spin.save(out_dir / "spin_texture.html")
    fa.write_vtu(str(out_dir / "fe_afm.vtu"), fe)
    print(f"  Saved 3D spin-texture viewer    : {spin_html.name} ({spin_html.stat().st_size} bytes)")

    # 3. Synchronized NEB 3D Reaction Viewer
    a = fa.Atoms("Ar2", [[0.0, 0.0, 0.0], [3.6, 0.0, 0.0]], cell=12.0, pbc=True)
    b = fa.Atoms("Ar2", [[0.0, 0.0, 0.0], [4.2, 0.0, 0.0]], cell=12.0, pbc=True)
    imgs = fa.NEB.interpolate(a, b, 3)
    for i, img in enumerate(imgs):
        img.info["energy"] = -0.01 * (1.0 - 0.3 * abs(i - 2))
    neb_html = fa.viz.show_neb(imgs).save(out_dir / "neb_viewer.html")
    print(f"  Saved synchronized NEB viewer   : {neb_html.name} ({neb_html.stat().st_size} bytes)")

    # 4. Interactive 3D Brillouin Zone & High-Symmetry k-Path Viewer
    si = fa.build.diamond("Si", 5.43, cubic=False)
    bz_html = fa.viz.show_brillouin_zone(si).save(out_dir / "brillouin_zone.html")
    print(f"  Saved 3D Brillouin zone viewer  : {bz_html.name} ({bz_html.stat().st_size} bytes)")

    # 5. Publication-ready 2D Matplotlib figures (optional soft dependency)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fb = ph.compute_fat_bands(qpts, labels=["G", "", "X"])
        fig, _ = fa.viz.plot_phonon_bands(fb, color_by="longitudinal")
        png = out_dir / "phonon_fatbands.png"
        fig.savefig(png, dpi=150)
        plt.close(fig)
        print(f"  Saved 2D matplotlib fat-bands   : {png.name}")
    except ImportError:
        print("  (matplotlib not installed; skipped 2D PNG export)")


if __name__ == "__main__":
    main()
