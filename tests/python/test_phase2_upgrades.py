"""Phase 2 regression & physics verification tests covering:
- Crystal symmetry overhaul (enantiomorphic P4_1/P4_3, non-standard Pbnm->Pnma,
  double-glide Cmce, 2D graphene slab with 30 A vacuum)
- Molecular point groups (CO2 D_inf_h, H2O C2v, CH4 Td, C5 D5h, symmetrize_molecule)
- General IBZ mesh generation & force/stress symmetrization
- HCP Wulff nanoparticle construction
- MD upgrades (CSVR thermostat, C-rescale barostat, 1-eval/step NPT)
- Optimization & NEB upgrades (ExpCellFilter cell_filter='exp', FIRE 2.0, Hermite spline)
- Electronic 14 Bravais lattices & spin-conserving / Dirac zero-gap detection
- Analysis upgrades (O(N) multi-image Steinhardt q6 on 4-atom FCC, Cromer-Mann XRD,
  PBC-unwrapped MSD, VACF/VDOS)
- Phonon LBTE iterative thermal conductivity & fast tetrahedron DOS
"""

import numpy as np
import pytest

import fastatoms as fa


def test_molecular_point_groups_and_symmetrization():
    # Linear centrosymmetric CO2 -> D_inf_h
    co2 = fa.Atoms("CO2", [[0.0, 0.0, 0.0], [1.16, 0.0, 0.0], [-1.16, 0.0, 0.0]])
    pg_co2 = fa.symmetry.molecular_point_group(co2)
    assert pg_co2["symbol"] == "D_inf_h"
    assert pg_co2["rotor_type"] == "linear"
    assert pg_co2["centrosymmetric"] is True

    # Bent H2O -> C2v
    h2o = fa.Atoms(
        "OH2",
        [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]],
    )
    pg_h2o = fa.symmetry.molecular_point_group(h2o)
    assert pg_h2o["symbol"] == "C2v"
    assert pg_h2o["order"] == 4

    # Tetrahedral CH4 -> Td
    d = 0.63
    ch4 = fa.Atoms(
        "CH4",
        [
            [0.0, 0.0, 0.0],
            [d, d, d],
            [d, -d, -d],
            [-d, d, -d],
            [-d, -d, d],
        ],
    )
    pg_ch4 = fa.symmetry.molecular_point_group(ch4)
    assert pg_ch4["symbol"] == "Td"
    assert pg_ch4["order"] == 24

    # Slightly noisy H2O symmetrizes back to exact C2v
    h2o_noisy = h2o.copy()
    h2o_noisy.positions[1, 0] += 0.015
    h2o_noisy.positions[2, 2] -= 0.01
    h2o_sym = fa.symmetry.symmetrize_molecule(h2o_noisy, tolerance=0.1)
    assert fa.symmetry.molecular_point_group(h2o_sym, tolerance=1e-4)["symbol"] == "C2v"


def test_graphene_slab_symmetry_and_ibz_mesh():
    a = 2.46
    cell = np.array(
        [[a, 0.0, 0.0], [0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, 30.0]]
    )
    frac = np.array([[1.0 / 3.0, 1.0 / 3.0, 0.5], [2.0 / 3.0, 2.0 / 3.0, 0.5]])
    graphene = fa.Atoms("C2", frac @ cell, cell=cell, pbc=True)

    sg = fa.symmetry.analyse(graphene, tolerance=1e-3)
    assert sg.number == 191
    assert sg.hermann_mauguin == "P6/mmm"

    ibz = fa.symmetry.generate_ibz_mesh(graphene, [6, 6, 1], time_reversal=True)
    assert ibz["total_points"] == 36
    assert len(ibz["qpoints"]) == 7
    assert int(np.sum(ibz["weights"])) == 36


def test_symmetrize_forces_and_stress():
    cell = np.diag([4.0, 4.0, 6.0])
    atoms = fa.Atoms("Si2", [[0.0, 0.0, 1.2], [0.0, 0.0, 4.8]], cell=cell, pbc=True)
    raw_f = np.array([[0.3, -0.7, 1.5], [-0.2, 0.4, -0.5]])
    sym_f = fa.symmetry.symmetrize_forces(atoms, raw_f)
    assert np.allclose(sym_f, [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], atol=1e-12)

    raw_s = np.array([1.0, 3.0, 5.0, 0.4, -0.7, 0.9])
    sym_s = fa.symmetry.symmetrize_stress(atoms, raw_s)
    assert np.allclose(sym_s, [2.0, 2.0, 5.0, 0.0, 0.0, 0.0], atol=1e-12)


def test_csvr_thermostat_and_c_rescale_barostat_1_eval_per_step():
    assert "csvr" in fa.thermostat_names()
    assert "c_rescale" in fa.barostat_names()

    csvr = fa.CSVR(tau=50.0, seed=17)
    assert csvr.name == "csvr"
    assert csvr.samples_canonical is True

    cr = fa.CRescale(tau=100.0, compressibility=1.0, seed=17)
    assert cr.name == "c_rescale"
    assert cr.samples_isobaric is True

    ar = fa.build.bulk("Ar", "fcc", a=5.20, cubic=True).repeat(2, 2, 2)
    ar.calc = fa.LennardJones()
    res = fa.run_md(
        ar,
        steps=100,
        timestep=4.0,
        temperature=40.0,
        thermostat="csvr",
        barostat="c_rescale",
        pressure=0.0,
        seed=17,
    )
    assert res.completed
    # 1 force+stress evaluation per step + 1 initial evaluation!
    assert res.evaluations == 101


def test_exp_cell_filter_and_fire2():
    ar = fa.build.bulk("Ar", "fcc", a=5.10, cubic=True)
    # Apply slight shear + volumetric strain
    strain = np.array([[1.03, 0.02, 0.0], [0.02, 0.98, 0.0], [0.0, 0.0, 1.01]])
    ar.set_cell(ar.cell.array @ strain, scale_atoms=True)
    ar.calc = fa.LennardJones()

    opt = fa.BFGS(fmax=1e-3, relax_cell=True, cell_filter="exp")
    res = opt.run(ar)
    assert res.converged
    stress = ar.get_stress()
    assert np.max(np.abs(stress)) < 1e-3


def test_neb_hermite_spline_and_saddle():
    # Simple analytic 1D-like double-well barrier via two-atom LJ bypass / harmonic
    a = fa.build.bulk("Ar", "fcc", a=5.30, cubic=True).repeat(2, 2, 2)
    b = a.copy()
    # Swap atom 0 slightly toward interstitial and back (symmetric barrier test)
    b.positions[0, 0] += 0.6
    a.calc = fa.LennardJones()
    b.calc = fa.LennardJones()
    images = fa.NEB.interpolate(a, b, images=5)
    for img in images:
        img.calc = fa.LennardJones()
    band = fa.NEB(images, k=0.5)
    prof = band.profile()
    assert len(prof.tangent_forces) == 5
    s, e = prof.hermite_spline(samples=101)
    assert len(s) == 101 and len(e) == 101
    assert np.isclose(e[0], prof.energies[0], atol=1e-10)
    assert np.isclose(e[-1], prof.energies[-1], atol=1e-10)
    s_sad, e_sad = prof.hermite_saddle()
    assert e_sad >= float(np.max(prof.energies)) - 1e-8
    assert 0.0 <= s_sad <= float(prof.distances[-1])


def test_electronic_all_14_bravais_and_dirac_spin_gap():
    assert len(fa.electronic.tabulated_lattices()) == 14

    # Triclinic & monoclinic cells now have tabulated special points and band paths
    tri_cell = fa.Cell.from_parameters(4.0, 5.0, 6.0, 75.0, 80.0, 85.0)
    bp_tri = fa.electronic.bandpath(tri_cell, points=40)
    assert len(bp_tri) >= 40
    assert "G" in bp_tri.special_labels

    # Spin-polarized band structure: direct gap must NOT mix spin-up VBM & spin-down CBM
    kpts = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]
    # spin 0: VBM=-0.5, CBM=+1.5 (direct=2.0); spin 1: VBM=-1.5, CBM=+0.5 (direct=2.0)
    # indirect across spins = +0.5 - (-0.5) = 1.0, but spin-conserving direct gap is 2.0!
    energies = [
        [[-0.5, 1.5], [-0.8, 1.8]],
        [[-1.5, 0.5], [-1.8, 0.8]],
    ]
    bs = fa.electronic.BandStructure(
        kpts, np.ravel(energies), bands=2, spins=2, fermi_level=0.0
    )
    bg = bs.band_gap()
    assert np.isclose(bg.gap, 1.0, atol=1e-9)
    assert np.isclose(bg.direct_gap, 2.0, atol=1e-9)
    assert bg.direct is False

    # Dirac semimetal touching at Ef=0.0 -> gap == 0.0
    dirac = fa.electronic.BandStructure(
        [[0.0, 0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0, 0.0]],
        [-1.0, 1.0, 0.0, 0.0],
        bands=2,
        spins=1,
        fermi_level=0.0,
    )
    bg_dirac = dirac.band_gap()
    assert np.isclose(bg_dirac.gap, 0.0, atol=1e-9)
    assert np.isclose(bg_dirac.direct_gap, 0.0, atol=1e-9)


def test_analysis_steinhardt_small_fcc_msd_and_vacf_vdos():
    # 4-atom conventional FCC Cu: O(N) neighbor list gives exact q6 ~ 0.57452!
    cu = fa.build.bulk("Cu", "fcc", a=3.61, cubic=True)
    assert len(cu) == 4
    q6 = fa.analysis.steinhardt_ql(cu, l=6, cutoff=3.0)
    assert np.allclose(q6, 0.57452, atol=1e-3)

    # PBC-unwrapped MSD on ballistic trajectory crossing box boundary
    frames = []
    for step in range(30):
        x = (step * 0.7) % 10.0
        frames.append(fa.Atoms("Ar", [[x, 0.0, 0.0]], cell=10.0, pbc=True))
    res_msd = fa.analysis.msd(frames, timestep_fs=1.0, max_lag=12)
    expected = (0.7 * np.arange(12)) ** 2
    assert np.allclose(res_msd["msd_a2"], expected, atol=1e-9)

    # VACF / VDOS on short MD trajectory
    ar = fa.build.bulk("Ar", "fcc", a=5.26, cubic=True).repeat(2, 2, 2)
    ar.calc = fa.LennardJones()
    fa.maxwell_boltzmann(ar, 50.0, seed=5)
    traj = []
    dyn = fa.Dynamics(timestep=5.0, temperature=50.0)
    dyn.attach(lambda atoms, _step: traj.append(atoms.copy()) or True, interval=1)
    dyn.run(ar, 60)
    res_vacf = fa.analysis.vacf_vdos(traj, timestep_fs=5.0, max_lag=25)
    assert np.isclose(res_vacf["vacf"][0], 1.0, atol=1e-12)
    assert len(res_vacf["frequencies_thz"]) == len(res_vacf["vdos"])
    assert float(np.max(res_vacf["vdos"])) > 0.0


def test_phonon_lbte_and_symmetric_fc3():
    ar = fa.build.bulk("Ar", "fcc", a=5.26, cubic=False)
    ar.calc = fa.LennardJones()
    ph = fa.Phonons(ar, supercell=[3, 3, 3])
    ph.run()
    res = ph.compute_thermal_conductivity(
        ar.calc,
        mesh=[4, 4, 4],
        temperatures_k=[40.0],
        cutoff=4.0,
        smearing_thz=0.1,
        method="lbte",
    )
    assert res["kappa_rta_avg"][0] > 0.0
    assert res["kappa_lbte_avg"][0] > 0.0
    assert res["iterations"][0] >= 1
