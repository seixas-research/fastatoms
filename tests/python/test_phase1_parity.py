"""Integration tests for Phase 1 architecture, schema, and Python binding parity."""

from __future__ import annotations

import numpy as np
import pytest

import fastatoms as fa


def test_neighbor_list_cache_and_refresh():
    atoms = fa.Atoms("Ar2", [[0.0, 0.0, 0.0], [3.6, 0.0, 0.0]], cell=12.0, pbc=True)
    cache = fa.NeighborListCache(skin=1.0)
    nl1, rebuilt1 = cache.get_or_update(atoms, 4.5, full=False, store_vectors=True, store_distances=True)
    assert rebuilt1 is True
    assert cache.rebuild_count == 1
    assert nl1.distances[0] == pytest.approx(3.6)

    atoms.positions[1, 0] = 3.8
    nl2, rebuilt2 = cache.get_or_update(atoms, 4.5, full=False, store_vectors=True, store_distances=True)
    assert rebuilt2 is False
    assert nl2.distances[0] == pytest.approx(3.8)


def test_streaming_extxyz_reader_and_writer(tmp_path):
    path = str(tmp_path / "stream.extxyz")
    a = fa.Atoms("Ar2", [[0, 0, 0], [3.8, 0, 0]], cell=12.0, pbc=True)
    b = fa.Atoms("Ar2", [[0, 0, 0], [4.1, 0, 0]], cell=12.0, pbc=True)

    with fa.ExtxyzWriter(path) as w:
        w.write(a)
        w.write(b)
        assert w.frames_written == 2

    reader = fa.ExtxyzReader(path)
    assert len(reader) == 2
    assert reader[-1].positions[1, 0] == pytest.approx(4.1)
    frames = list(reader)
    assert len(frames) == 2
    assert frames[0].positions[1, 0] == pytest.approx(3.8)


def test_validate_workflow_yaml_and_slurm_config():
    valid = """
structure:
  symbols: [Ar, Ar]
  positions: [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]
  cell: 12.0
  pbc: [true, true, true]
simulation:
  task: optimize
  optimizer:
    algorithm: lbfgs
    fmax: 0.01
    max_steps: 50
"""
    normalized = fa.validate_workflow_yaml(valid)
    assert "optimize" in normalized

    with pytest.raises(fa.InputError):
        fa.validate_workflow_yaml(valid.replace("fmax: 0.01", "fmaxx: 0.01"))

    cfg = fa.SlurmConfig(job_name="si-relax", partition="gpu", nodes=2, ntasks_per_node=8)
    script = cfg.render_script("fastatoms run deck.yaml")
    assert "#SBATCH --job-name=si-relax" in script
    assert "#SBATCH --partition=gpu" in script


def test_enhanced_sampling_bias_calculator_and_wham():
    atoms = fa.Atoms("Ar2", [[0.0, 0.0, 0.0], [3.6, 0.0, 0.0]], cell=15.0, pbc=True)
    cv = fa.CollectiveVariable.distance(0, 1)
    val, grad = cv.evaluate(atoms)
    assert val == pytest.approx(3.6)
    assert grad.shape == (2, 3)

    umbrella = fa.UmbrellaBias(cv, target=4.0, spring_k=2.5)
    base = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=8.0)
    atoms.calc = base
    e_base = atoms.get_potential_energy()

    biased = fa.BiasCalculator(base, [umbrella])
    atoms.calc = biased
    e_tot = atoms.get_potential_energy()
    # U_bias = 0.5 * 2.5 * (3.6 - 4.0)^2 = 0.20 eV
    assert e_tot - e_base == pytest.approx(0.20, abs=1e-12)

    # Works directly inside MD driver.
    run = fa.run_md(atoms, 5, timestep=1.0, temperature=40.0, seed=1)
    assert run.completed

    # Metadynamics & WHAM bindings work.
    meta = fa.MetadynamicsBias(cv, 0.05, 0.2, stride=1, temperature_k=300.0, bias_factor=5.0)
    meta.deposit(3.6)
    assert meta.hill_count == 1
    v, dv = meta.potential_and_deriv(3.6)
    assert v == pytest.approx(0.05)
    assert dv == pytest.approx(0.0)

    u1 = fa.UmbrellaBias(cv, target=3.5, spring_k=10.0)
    u2 = fa.UmbrellaBias(cv, target=4.0, spring_k=10.0)
    centers, fes = fa.wham_1d([(u1, [3.4, 3.5, 3.6]), (u2, [3.9, 4.0, 4.1])], 300.0, 10, 3.2, 4.3)
    assert len(centers) == 10 and len(fes) == 10


def test_phonon_nac_fc2_import_mesh_getters_and_qha(tmp_path):
    ar = fa.build.fcc("Ar", 5.26)
    ar.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=8.5)
    ph = fa.Phonons(ar, supercell=[2, 2, 2])
    ph.run()

    fc_path = str(tmp_path / "fc2.fa_fc2")
    ph.write_fc2_binary(fc_path)
    fc_loaded = fa.read_force_constants_binary(fc_path)

    ph2 = fa.Phonons(ar, supercell=[2, 2, 2])
    ph2.set_force_constants(fc_loaded)
    np.testing.assert_allclose(ph2.frequencies([0.25, 0.0, 0.0]), ph.frequencies([0.25, 0.0, 0.0]))

    mesh = ph2.compute_ibz_mesh(4, 4, 4)
    assert mesh.mesh == (4, 4, 4)
    assert mesh.unit_cell_size == 1
    assert mesh.qpoints.shape == (len(mesh.weights), 3)

    # NacParameters binding works.
    nac = fa.NacParameters([np.eye(3)], np.eye(3) * 2.0)
    assert nac.factor > 0.0
    ph2.set_nac(nac)
    ph2.set_nac(None)

    # EOS & QHA bindings work.
    vols = [36.0, 38.0, 40.0, 42.0, 44.0]
    e_el = [0.02 * (v - 40.0) ** 2 - 1.0 for v in vols]
    eos = fa.fit_eos(vols, e_el)
    assert eos["v0"] == pytest.approx(40.0, abs=1e-2)

    qha = fa.compute_qha(
        vols,
        e_el,
        [[0.0, 0.01 * (40.0 - v)] for v in vols],
        [[0.0, 20.0] for _ in vols],
        [0.0, 300.0],
    )
    assert len(qha["equilibrium_volumes"]) == 2


def test_electronic_transport_and_analysis_diffraction_and_symmetry_exports():
    # Electronic transport
    energies = np.linspace(-1.0, 1.0, 401).tolist()
    tdf = [1.0e5] * len(energies)
    tr = fa.electronic.compute_electronic_transport(energies, tdf, [0.0], 300.0, 1.0)
    assert tr["conductivity_s_m"][0] == pytest.approx(1.0e5, rel=1e-2)
    assert tr["zt"] is not None

    # Powder XRD & Steinhardt q_l in fastatoms.analysis
    fcc = fa.build.fcc("Ar", 5.26, cubic=True)
    xrd = fa.analysis.powder_xrd(fcc)
    assert len(xrd["two_theta_deg"]) > 0
    assert np.max(xrd["intensities"]) == pytest.approx(100.0)

    fcc_super = fcc.repeat(2, 2, 2)
    q6 = fa.analysis.steinhardt_ql(fcc_super, l=6, cutoff=4.2)
    assert len(q6) == 32
    np.testing.assert_allclose(q6, 0.5745, atol=1e-3)

    # Stress helpers in fastatoms.analysis & symmetry search in fastatoms.symmetry
    assert hasattr(fa.analysis, "kinetic_stress")
    assert hasattr(fa.analysis, "total_stress")
    assert hasattr(fa.analysis, "instantaneous_pressure")
    assert hasattr(fa.symmetry, "find_symmetry")
    assert hasattr(fa.symmetry, "lattice_point_group")
    assert hasattr(fa.symmetry, "site_symmetry")
    ds = fa.symmetry.find_symmetry(fcc)
    assert ds.order == 192
