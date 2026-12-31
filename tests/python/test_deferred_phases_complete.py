"""End-to-end Python tests covering all deferred Phase 2, 3 & 4 capabilities."""

from __future__ import annotations

import numpy as np
import pytest

import fastatoms as fa


def test_subperiodic_layer_rod_groups_and_ita_table():
    g = fa.build.graphene(a=2.46, vacuum=20.0)
    lg = fa.symmetry.find_layer_group(g)
    assert lg["number"] == 80
    assert lg["symbol"] == "p6/mmm"
    assert lg["has_horizontal_mirror"]
    assert lg["has_inversion"]

    chain = fa.Atoms("Cu", [[7.5, 7.5, 0.0]], cell=[15.0, 15.0, 2.5], pbc=[False, False, True])
    rg = fa.symmetry.find_rod_group(chain)
    assert rg["periodic_axis"] == 2
    assert rg["order"] >= 8

    info = fa.symmetry.ita_space_group_info(225)
    assert info["symbol"] == "Fm-3m"
    assert info["general_multiplicity"] == 192
    assert info["centrosymmetric"] is True


def test_random_crystal_generator_and_adsorption_symmetry_orbits():
    nacl = fa.build.random_crystal(225, [("Na", 4), ("Cl", 4)], seed=7, volume=180.0)
    assert len(nacl) == 8
    sg = fa.symmetry.analyse(nacl, 1e-2)
    assert sg.number == 225

    slab = fa.build.fcc100("Cu", (2, 2, 3), a=3.61, vacuum=12.0)
    sites = fa.adsorption.find_sites(slab)
    assert len(sites.unique_sites) >= 1
    assert len(sites.unique_sites) < len(sites.sites)


def test_phonon_irreps_ir_and_raman_activity(tmp_path):
    si = fa.build.diamond("Si", 5.43, cubic=False)
    ph = fa.Phonons(si, supercell=[1, 1, 1])
    fc_file = tmp_path / "FORCE_CONSTANTS"
    fc_file.write_text(
        "2 2\n"
        "1 1\n 15.0 0.0 0.0\n 0.0 15.0 0.0\n 0.0 0.0 15.0\n"
        "1 2\n -15.0 0.0 0.0\n 0.0 -15.0 0.0\n 0.0 0.0 -15.0\n"
        "2 1\n -15.0 0.0 0.0\n 0.0 -15.0 0.0\n 0.0 0.0 -15.0\n"
        "2 2\n 15.0 0.0 0.0\n 0.0 15.0 0.0\n 0.0 0.0 15.0\n"
    )
    fc = fa.read_force_constants(str(fc_file))
    ph.set_force_constants(fc)
    rep = ph.analyze_irreps([0.0, 0.0, 0.0])
    assert rep["point_group"] == "m-3m"
    assert len(rep["modes"]) == 2
    assert rep["modes"][0]["label"] == "T1u"
    assert rep["modes"][0]["ir_active"] is True
    assert rep["modes"][0]["raman_active"] is False
    assert rep["modes"][1]["label"] == "T2g"
    assert rep["modes"][1]["ir_active"] is False
    assert rep["modes"][1]["raman_active"] is True


def test_baoab_spme_and_adaptive_cna():
    # BAOAB Langevin integrator
    ar = fa.Atoms("Ar2", [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]], cell=12.0, pbc=True)
    ar.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.0)
    assert "baoab" in fa.integrator_names()
    md = fa.run_md(ar, 15, timestep=2.0, temperature=40.0, integrator="baoab", seed=1)
    assert md.completed

    # Smooth Particle Mesh Ewald (SPME)
    nacl = fa.build.rocksalt("Na", "Cl", 5.64, cubic=True)
    charges = [1.0 if z == 11 else -1.0 for z in nacl.get_atomic_numbers()]
    spme = fa.spme_evaluate(nacl, charges, cutoff=5.5, alpha=0.52, grid=[16, 16, 16], spline_order=6)
    assert spme["total_energy"] < -20.0
    assert spme["forces"].shape == (8, 3)

    # Adaptive CNA (FCC, BCC, HCP)
    cu = fa.build.fcc("Cu", 3.61, cubic=True).repeat(2, 2, 2)
    fe = fa.build.bcc("Fe", 2.86, cubic=True).repeat(2, 2, 2)
    mg = fa.build.hcp("Mg", 3.21, 5.21).repeat(2, 2, 2)
    assert fa.analysis.adaptive_cna(cu)["counts"]["FCC"] == len(cu)
    assert fa.analysis.adaptive_cna(fe)["counts"]["BCC"] == len(fe)
    assert fa.analysis.adaptive_cna(mg)["counts"]["HCP"] == len(mg)


def test_packwood_lbfgs_dimer_and_ssneb():
    # Packwood exponential preconditioner in LBFGS
    ar = fa.Atoms("Ar2", [[0.0, 0.0, 0.0], [4.4, 0.0, 0.0]], cell=12.0, pbc=True)
    ar.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.0)
    opt = fa.LBFGS(fmax=1e-4, preconditioner="exp")
    res = opt.run(ar)
    assert res.converged
    assert abs(ar.get_distance(0, 1, mic=True) - 3.816) < 0.05

    # Solid-State NEB (coupled cell + atomic)
    init = fa.build.fcc("Ar", 5.26, cubic=True)
    init.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.0)
    fin = init.copy()
    fin.set_cell(np.diag([0.96, 0.96, 1.085]) @ fin.cell.array, scale_atoms=True)
    fin.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.0)
    ss = fa.run_ssneb(init, fin, images=5, climbing=False, max_steps=40)
    assert len(ss["enthalpies"]) == 5
    assert ss["reaction_coordinates"][-1] > 0.05


def test_bns_og_magnetic_metadata_and_coupled_sld():
    # BNS number & OG symbol on BCC Fe FM
    fe = fa.build.bcc("Fe", 2.86, cubic=True)
    fe.set_magmoms([[0.0, 0.0, 2.2], [0.0, 0.0, 2.2]])
    msg = fa.symmetry.find_magnetic_symmetry(fe)
    assert msg["bns_number"] == "139.537"
    assert msg["bns_label"] == "I4/mm'm'"
    assert msg["og_symbol"] == "I4/mm'm'"

    # Coupled Spin-Lattice Dynamics energy conservation at zero damping
    fe2 = fa.Atoms("Fe2", [[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]], cell=15.0, pbc=True)
    fe2.set_magmoms([[1.32, 0.0, 1.76], [-0.88, 1.10, 1.69]])
    fe2.calc = fa.LennardJones(epsilon=0.1, sigma=2.3, cutoff=6.0)
    sld = fa.run_coupled_spin_lattice_dynamics(
        fe2,
        bonds=[(0, 1, 0.08, 1.5, 2.6)],
        timestep_fs=0.5,
        steps=80,
        gilbert_damping=0.0,
        spin_substeps=6,
        external_field_t=[0.0, 0.0, 5.0],
    )
    drift = np.max(np.abs(sld["total_energy_ev"] - sld["total_energy_ev"][0]))
    assert drift < 1e-3
    assert sld["final_spins"].shape == (2, 3)


def test_brillouin_zone_viewer_and_fes_plot():
    si = fa.build.diamond("Si", 5.43, cubic=False)
    bz = fa.viz.show_brillouin_zone(si)
    assert "bzCanvas" in bz.html
    assert "<iframe srcdoc=" in bz._repr_html_()

    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(-2.0, 2.0, 41)
    f = (x**2 - 1.0) ** 2
    fig, _ = fa.viz.plot_fes(x, f)
    assert fig is not None
    plt.close(fig)
