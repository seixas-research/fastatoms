"""Regression tests for Phase 0 safety, physics, metadata, and packaging hotfixes."""

from __future__ import annotations

import gc
import numpy as np
import pytest

import fastatoms as fa


def test_positions_view_pins_atoms_against_uaf_resize():
    atoms = fa.Atoms("H2O", [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    view = atoms.positions
    assert view.shape == (3, 3)

    # Resizing while a zero-copy view is live must raise BufferError instead of causing UAF.
    with pytest.raises(BufferError):
        atoms.append("H", [2.0, 0.0, 0.0])
    with pytest.raises(BufferError):
        del atoms[0]

    # Once the view is released, resizing succeeds cleanly.
    del view
    gc.collect()
    atoms.append("H", [2.0, 0.0, 0.0])
    assert len(atoms) == 4


def test_numbers_and_atom_proxy_views_pin_atoms():
    atoms = fa.Atoms("Ar2", [[0, 0, 0], [3.8, 0, 0]])
    nums = atoms.numbers
    with pytest.raises(BufferError):
        atoms.extend(fa.Atoms("Ar", [[7.6, 0, 0]]))
    del nums
    gc.collect()

    p0 = atoms[0].position
    with pytest.raises(BufferError):
        del atoms[1]
    del p0
    gc.collect()

    del atoms[1]
    assert len(atoms) == 1


def test_remove_and_repeat_preserve_info_and_calculator():
    atoms = fa.Atoms("Ar3", [[0, 0, 0], [3.8, 0, 0], [7.6, 0, 0]], cell=12.0, pbc=True)
    atoms.info["label"] = "argon-chain"
    atoms.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.0)

    del atoms[2]
    assert len(atoms) == 2
    assert atoms.info["label"] == "argon-chain"
    assert atoms.calc is not None
    assert np.isfinite(atoms.get_potential_energy())

    rep = atoms.repeat(2, 1, 1)
    assert rep.info["label"] == "argon-chain"


def test_generation_stable_across_in_place_property_evaluation():
    atoms = fa.Atoms("Ar2", [[0, 0, 0], [3.8, 0, 0]], cell=12.0, pbc=True)
    atoms.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.0)
    gen_before = atoms.generation
    _ = atoms.get_potential_energy()
    _ = atoms.get_forces()
    assert atoms.generation == gen_before


def test_write_frames_and_append_refuse_foreign_formats(tmp_path):
    atoms = fa.Atoms("Si2", [[0, 0, 0], [1.35, 1.35, 1.35]], cell=5.43, pbc=True)
    pdb_path = str(tmp_path / "traj.pdb")
    with pytest.raises(fa.ExtxyzError):
        fa.write(pdb_path, [atoms, atoms])
    with pytest.raises(fa.ExtxyzError):
        fa.append(pdb_path, atoms)


def test_ase_bridge_preserves_initial_magmoms():
    ase = pytest.importorskip("ase")
    ase_atoms = ase.Atoms("Fe2", positions=[[0, 0, 0], [1.43, 1.43, 1.43]], cell=[2.87, 2.87, 2.87], pbc=True)
    ase_atoms.set_initial_magnetic_moments([2.2, -2.2])

    fa_atoms = fa.from_ase(ase_atoms)
    assert "initial_magmoms" in fa_atoms.array_names()
    np.testing.assert_allclose(fa_atoms.get_array("initial_magmoms"), [2.2, -2.2])

    back = fa.to_ase(fa_atoms)
    np.testing.assert_allclose(back.get_initial_magnetic_moments(), [2.2, -2.2])


def test_pyproject_and_core_version_match():
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[2]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert m is not None
    assert m.group(1) == fa.__version__
