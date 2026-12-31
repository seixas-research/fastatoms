"""Phase 4 tests: Scientific Visualization Ecosystem (`fastatoms.viz` & Rust exporters)."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

import fastatoms as fa


def _make_ar_phonons() -> fa.Phonons:
    ar = fa.Atoms("Ar", [[0.0, 0.0, 0.0]], cell=5.26, pbc=True)
    ar.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.0)
    ph = fa.Phonons(ar, supercell=[2, 2, 2])
    ph.run()
    return ph


def test_phonon_mode_vectors_animation_and_exporters(tmp_path: pathlib.Path):
    ph = _make_ar_phonons()
    q = [0.5, 0.0, 0.0]

    mv = ph.mode_vectors(q, band=0, supercell=[2, 1, 1], amplitude=0.3)
    assert len(mv["supercell"]) == 2
    assert mv["re_vectors"].shape == (2, 3)
    assert mv["im_vectors"].shape == (2, 3)
    assert mv["chirality_hbar"].shape == (3,)
    # Zone-boundary wave q=(0.5,0,0) flips sign between adjacent unit cells.
    assert np.allclose(mv["re_vectors"][0], -mv["re_vectors"][1], atol=1e-6)
    assert abs(mv["frequency_cm1"] - mv["frequency_thz"] * 33.35641) < 1e-4

    frames = ph.mode_animation(q, band=0, supercell=[2, 1, 1], amplitude=0.25, n_frames=8)
    assert len(frames) == 8
    assert frames[0].get_array("mode_vec").shape == (2, 3)

    axsf = tmp_path / "mode.axsf"
    ph.write_mode_axsf(str(axsf), q, band=0, supercell=[2, 1, 1], amplitude=0.25, n_frames=8)
    axsf_text = axsf.read_text()
    assert "ANIMSTEPS 8" in axsf_text
    assert "PRIMVEC" in axsf_text

    extxyz = tmp_path / "mode.extxyz"
    ph.write_mode_extxyz(str(extxyz), q, band=0, supercell=[2, 1, 1], amplitude=0.25, n_frames=6)
    read_back = fa.read_frames(str(extxyz))
    assert len(read_back) == 6
    assert "mode_vec" in read_back[0].array_names()

    molden = tmp_path / "modes.molden"
    ph.write_mode_molden(str(molden))
    m_text = molden.read_text()
    assert "[Molden Format]" in m_text
    assert "[FR-NORM-COORD]" in m_text

    vsim = tmp_path / "modes.ascii"
    ph.write_mode_vsim(str(vsim), q)
    assert "#metaData: qpt=" in vsim.read_text()

    vtu = tmp_path / "mode.vtu"
    ph.write_mode_vtu(str(vtu), q, band=0, supercell=[2, 1, 1], amplitude=0.25)
    vtu_text = vtu.read_text()
    assert '<VTKFile type="UnstructuredGrid"' in vtu_text
    assert 'Name="mode_vec"' in vtu_text

    payload = json.loads(
        ph.to_phononwebsite_json([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], labels=["G", "X"], name="Ar")
    )
    assert payload["name"] == "Ar"
    assert payload["natoms"] == 1
    assert len(payload["eigenvalues"]) == 2
    assert len(payload["chirality"]) == 2
    assert payload["highsym_qpts"] == [[0, "G"], [1, "X"]]


def test_fat_bands_and_thermal_displacements():
    ph = _make_ar_phonons()
    qpts = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]]
    fb = ph.compute_fat_bands(qpts, labels=["G", "", "X"])
    assert fb["frequencies_thz"].shape == (3, 3)
    assert fb["longitudinal_weight"].shape == (3, 3)
    assert fb["out_of_plane_weight"].shape == (3, 3)
    assert fb["chirality_z_hbar"].shape == (3, 3)
    assert "Ar" in fb["species_weights"]
    assert np.allclose(fb["species_weights"]["Ar"], 1.0, atol=1e-6)
    # Sum of longitudinal weights over 3 polarizations at q=(0.5,0,0) equals 1.0.
    assert np.isclose(np.sum(fb["longitudinal_weight"][2]), 1.0, atol=1e-6)

    mesh = ph.compute_mesh(3, 3, 3, with_eigenvectors=True)
    td = ph.compute_thermal_displacements(mesh, [50.0, 300.0], cutoff_thz=1e-2)
    assert td["u_iso"].shape == (2, 1)
    assert td["u_iso"][1, 0] > td["u_iso"][0, 0] > 0.0
    assert td["u_cart"][1][0].shape == (3, 3)
    assert "_atom_site_aniso_U_11" in td["cif_aniso_block"]


def test_scientific_grid_and_vtu_exporters(tmp_path: pathlib.Path):
    fe = fa.Atoms("Fe2", [[0.0, 0.0, 0.0], [1.43, 1.43, 1.43]], cell=2.86, pbc=True)
    fe.set_magmoms([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2]])

    vtu = tmp_path / "fe.vtu"
    fa.write_vtu(str(vtu), fe, vectors=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]], vector_name="forces")
    vtu_text = vtu.read_text()
    assert 'Name="magmoms"' in vtu_text
    assert 'Name="forces"' in vtu_text

    cube = tmp_path / "rho.cube"
    grid = np.linspace(0.0, 1.0, 2 * 2 * 2)
    fa.write_cube(str(cube), fe, grid, [2, 2, 2], comment="Test charge density")
    cube_text = cube.read_text()
    assert "Test charge density" in cube_text
    assert len(cube_text.splitlines()) >= 10

    bxsf = tmp_path / "fermi.bxsf"
    kpts = [[i / 2, j / 2, k / 2] for i in range(2) for j in range(2) for k in range(2)]
    ek_bxsf = np.ones(8 * 2, dtype=float)
    bs_bxsf = fa.electronic.BandStructure(kpts, ek_bxsf, bands=2, spins=1, fermi_level=5.5)
    fa.write_bxsf(str(bxsf), bs_bxsf, fe.cell, [2, 2, 2], spin=0)
    bxsf_text = bxsf.read_text()
    assert "BEGIN_BLOCK_BANDGRID_3D" in bxsf_text
    assert "Fermi Energy:" in bxsf_text
    assert "BAND:" in bxsf_text


def test_interactive_html5_viewers(tmp_path: pathlib.Path):
    ph = _make_ar_phonons()
    v_modes = fa.viz.show_modes(
        ph,
        qpoints=[[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]],
        labels=["G", "", "X"],
        supercell=[2, 2, 1],
    )
    assert "<canvas id=\"dispCanvas\">" in v_modes.html
    assert "<iframe srcdoc=" in v_modes._repr_html_()
    out_modes = v_modes.save(tmp_path / "modes.html")
    assert out_modes.is_file() and out_modes.stat().st_size > 2000

    # Spin-texture 3D structure viewer
    fe = fa.Atoms("Fe2", [[0.0, 0.0, 0.0], [1.43, 1.43, 1.43]], cell=2.86, pbc=True)
    fe.set_magmoms([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2]])
    v_struct = fa.viz.show_structure(fe)
    assert "Magnetic Spins" in v_struct.html
    assert "<iframe srcdoc=" in v_struct._repr_html_()

    # Synchronized NEB viewer
    a = fa.Atoms("Ar2", [[0.0, 0.0, 0.0], [3.6, 0.0, 0.0]], cell=12.0, pbc=True)
    b = fa.Atoms("Ar2", [[0.0, 0.0, 0.0], [4.2, 0.0, 0.0]], cell=12.0, pbc=True)
    images = fa.NEB.interpolate(a, b, 3)
    for i, img in enumerate(images):
        img.info["energy"] = -0.01 * (1.0 - 0.3 * abs(i - 2))
    v_neb = fa.viz.show_neb(images)
    assert "mepCanvas" in v_neb.html
    assert v_neb.save(tmp_path / "neb.html").is_file()


def test_matplotlib_2d_plots():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    ph = _make_ar_phonons()
    qpts = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]]
    fb = ph.compute_fat_bands(qpts, labels=["G", "", "X"])
    fig, _ = fa.viz.plot_phonon_bands(fb, color_by="longitudinal")
    assert fig is not None
    plt.close(fig)

    # Electronic bands
    kpts_e = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]]
    ek = np.array([-1.0, 0.5, -0.5, 1.0, 0.0, 1.5])
    bs = fa.electronic.BandStructure(kpts_e, ek, bands=2, spins=1, fermi_level=0.0)
    fig2, _ = fa.viz.plot_electronic_bands(bs, labels=["G", "", "X"])
    assert fig2 is not None
    plt.close(fig2)

    # MD dashboard
    ar2 = fa.Atoms("Ar2", [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]], cell=12.0, pbc=True)
    ar2.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.0)
    md_res = fa.run_md(ar2, 10, timestep=2.0, temperature=40.0, seed=1)
    fig3, axes = fa.viz.plot_md_dashboard(md_res)
    assert axes.shape == (2, 2)
    plt.close(fig3)

    # Analysis plot (powder XRD)
    xrd = fa.analysis.powder_xrd(ar2)
    fig4, _ = fa.viz.plot_analysis(xrd=xrd)
    assert fig4 is not None
    plt.close(fig4)
