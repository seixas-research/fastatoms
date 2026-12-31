"""Phase 3 magnetism, Magnetic Space Group, Spin Space Group, Altermagnet,
mCIF / DFT magnetic I/O, Magnetic Neutron Diffraction, LLG, and GNEB tests.
"""

import numpy as np
import pytest

import fastatoms as fa


def test_atoms_magmoms_collinear_noncollinear_axial_rotation_and_propagation():
    atoms = fa.Atoms("Fe2", [[0.0, 0.0, 0.0], [1.4, 1.4, 1.4]], cell=2.87, pbc=True)
    assert not atoms.has_magmoms
    assert atoms.magmoms is None

    # Collinear
    atoms.set_magmoms([2.2, -2.2])
    assert atoms.has_magmoms
    assert np.allclose(atoms.magmoms, [2.2, -2.2])

    # Propagates across repeat & supercell
    rep = atoms.repeat(2, 1, 1)
    assert np.allclose(rep.magmoms, [2.2, -2.2, 2.2, -2.2])

    # Non-collinear axial vector rotation
    atoms.set_magmoms([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert atoms.magmoms.shape == (2, 3)
    atoms.rotate(np.pi / 2.0, [0.0, 0.0, 1.0])
    # Under +90 deg rotation about z (row-vector convention or active rotation), norm & orthogonality preserved
    m = atoms.magmoms
    assert np.isclose(np.linalg.norm(m[0]), 1.0, atol=1e-12)
    assert np.isclose(np.linalg.norm(m[1]), 1.0, atol=1e-12)
    assert np.isclose(np.dot(m[0], m[1]), 0.0, atol=1e-12)


def test_mcif_and_extxyz_and_dft_magnetic_io(tmp_path):
    fe = fa.Atoms("Fe2", [[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]], cell=[4.0, 4.0, 6.0], pbc=True)
    fe.set_magmoms([[2.2, 0.3, 1.0], [-2.2, -0.3, -1.0]])

    # mCIF round-trip via auto-dispatched fa.write / fa.read
    mcif_path = tmp_path / "fe_afm.mcif"
    fa.write(str(mcif_path), fe)
    loaded = fa.read(str(mcif_path))
    assert loaded.has_magmoms
    assert np.allclose(loaded.magmoms, fe.magmoms, atol=1e-5)

    # extxyz round-trip
    xyz_path = tmp_path / "fe_afm.extxyz"
    fa.write(str(xyz_path), fe)
    loaded_xyz = fa.read(str(xyz_path))
    assert loaded_xyz.has_magmoms
    assert np.allclose(loaded_xyz.magmoms, fe.magmoms, atol=1e-5)

    # VASP auto-INCAR emits LNONCOLLINEAR & MAGMOM
    vasp_dir = tmp_path / "vasp_run"
    vasp = fa.VASP(xc="pbe", encut=400, write_potcar=False, directory=str(vasp_dir))
    vasp.write_inputs(fe)
    incar = (vasp_dir / "INCAR").read_text()
    assert "LNONCOLLINEAR = .TRUE." in incar
    assert "MAGMOM =" in incar

    # SIESTA auto-FDF emits Spin non-collinear & DM.InitSpin
    siesta = fa.SIESTA(xc="pbe")
    fdf = siesta.fdf_string(fe)
    assert "Spin            non-collinear" in fdf
    assert "%block DM.InitSpin" in fdf


def test_relativistic_msg_and_neumann_tensors():
    # 1. BCC Fe FM -> Type III, order 16, AHE allowed, ME forbidden
    fe = fa.build.bulk("Fe", "bcc", a=2.87, cubic=False)
    fe.set_magmoms([[0.0, 0.0, 2.2]])
    msg_fe = fa.symmetry.find_magnetic_symmetry(fe)
    assert "Type III" in msg_fe["magnetic_type"]
    assert msg_fe["order"] == 16
    assert msg_fe["unitary_order"] == 8

    neu_fe = fa.symmetry.neumann_tensor_constraints(fe)
    assert neu_fe["magnetization_allowed"] is True
    assert neu_fe["ahe_allowed"] is True
    assert neu_fe["magnetoelectric_allowed"] is False

    # 2. PT-symmetric AFM (Cr2O3 prototype) -> AHE forbidden, ME allowed!
    afm_pt = fa.Atoms("Cr2", [[0.0, 0.0, 1.2], [0.0, 0.0, 4.8]], cell=[4.0, 4.0, 6.0], pbc=True)
    afm_pt.set_magmoms([[0.0, 0.0, 3.0], [0.0, 0.0, -3.0]])
    msg_pt = fa.symmetry.find_magnetic_symmetry(afm_pt)
    assert msg_pt["has_pt"] is True
    assert msg_pt["has_inversion"] is False
    neu_pt = fa.symmetry.neumann_tensor_constraints(afm_pt)
    assert neu_pt["ahe_allowed"] is False
    assert neu_pt["magnetoelectric_allowed"] is True
    assert neu_pt["magnetoelectric_mask"][0][0] is True
    assert neu_pt["magnetoelectric_mask"][2][2] is True

    # 3. Magnetic moment symmetrization projects noisy moments cleanly
    noisy = np.array([[0.3, -0.2, 3.1], [-0.4, 0.1, -2.9]])
    sym_m = fa.symmetry.symmetrize_magmoms(afm_pt, noisy)
    assert np.allclose(sym_m, [[0.0, 0.0, 3.0], [0.0, 0.0, -3.0]], atol=1e-12)


def test_spin_space_group_detects_rutile_ruo2_altermagnet():
    a, c, u = 4.49, 3.11, 0.305
    cell = np.diag([a, a, c])
    frac = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [u, u, 0.0],
            [1.0 - u, 1.0 - u, 0.0],
            [0.5 + u, 0.5 - u, 0.5],
            [0.5 - u, 0.5 + u, 0.5],
        ]
    )
    ruo2 = fa.Atoms("Ru2O4", frac @ cell, cell=cell, pbc=True)
    ruo2.set_magmoms([1.2, -1.2, 0.0, 0.0, 0.0, 0.0])

    ssg = fa.symmetry.find_spin_space_group(ruo2)
    assert ssg["spin_order"] == "collinear"
    assert ssg["magnetic_class"] == "altermagnet"
    assert ssg["is_altermagnet"] is True
    assert ssg["altermagnet_wave"] == "d-wave"
    assert ssg["has_pt_symmetry"] is False
    assert ssg["has_t_tau_symmetry"] is False


def test_magnetic_ibz_and_magnetic_neutron_diffraction():
    # Type IV AFM doubled along z: nuclear (001) vanishes, magnetic (001) is strong!
    afm = fa.Atoms("Mn2", [[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]], cell=[4.0, 4.0, 8.0], pbc=True)
    afm.set_magmoms([[4.5, 0.0, 0.0], [-4.5, 0.0, 0.0]])

    mibz = fa.symmetry.generate_magnetic_ibz_mesh(afm, [4, 4, 4])
    assert int(np.sum(mibz["weights"])) == 64
    assert len(mibz["qpoints"]) < 64

    pat = fa.analysis.magnetic_neutron_diffraction(afm, wavelength_a=1.5406, two_theta_max_deg=60.0)
    # First reflection is pure magnetic (001) at d = 8.0 A -> nuclear intensity = 0, magnetic > 0!
    assert np.isclose(pat["d_spacings_a"][0], 8.0, atol=1e-4)
    assert pat["nuclear_intensities"][0] < 1e-8
    assert pat["magnetic_intensities"][0] > 1.0


def test_llg_precession_damping_and_gneb_barrier():
    ham = fa.SpinHamiltonian(
        moments_mub=[2.0],
        anisotropy_ev=[0.05],
        anisotropy_axis=[0.0, 0.0, 1.0],
        external_field_t=[0.0, 0.0, 5.0],
    )
    s0 = np.array([[1.0, 0.0, 1.0]]) / np.sqrt(2.0)
    e_init, _ = ham.energy_and_fields(s0)
    # Undamped precession conserves energy & norm
    e_undamped, s_prec = ham.run_llg(s0, dt_fs=5.0, steps=100, gilbert_alpha=0.0)
    assert np.isclose(np.linalg.norm(s_prec[0]), 1.0, atol=1e-12)
    assert np.isclose(e_undamped, e_init, atol=1e-9)

    # Damped relaxation aligns with +z
    _, s_rel = ham.run_llg(s0, dt_fs=5.0, steps=1500, gilbert_alpha=0.5)
    assert s_rel[0, 2] > 0.99

    # Zero-field Stoner-Wohlfarth GNEB barrier == K = 0.05 eV
    ham_sw = fa.SpinHamiltonian(
        moments_mub=[2.0],
        anisotropy_ev=[0.05],
        anisotropy_axis=[0.0, 0.0, 1.0],
    )
    gneb = ham_sw.run_gneb(
        initial=[[0.0, 0.0, 1.0]],
        final_spins=[[0.0, 0.0, -1.0]],
        n_images=7,
        spring_ev=0.1,
        climbing=True,
    )
    assert gneb["converged"] is True
    assert np.isclose(gneb["forward_barrier_ev"], 0.05, atol=1e-5)


def test_ase_magmoms_round_trip():
    pytest.importorskip("ase")
    fe = fa.Atoms("Fe2", [[0.0, 0.0, 0.0], [1.4, 1.4, 1.4]], cell=2.87, pbc=True)
    fe.set_magmoms([2.2, -2.2])
    ase_atoms = fa.to_ase(fe)
    assert np.allclose(ase_atoms.get_initial_magnetic_moments(), [2.2, -2.2])
    back = fa.from_ase(ase_atoms)
    assert back.has_magmoms
    assert np.allclose(back.magmoms, [2.2, -2.2])
