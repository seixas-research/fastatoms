#!/usr/bin/env python3
"""Crystallographic, subperiodic (Layer/Rod), molecular, magnetic & spin-group symmetry + SLD."""

from __future__ import annotations

import numpy as np

import fastatoms as fa


def main() -> None:
    print("=== 1. Layer Group (2D), Rod Group (1D) & Molecular Point Group ===")
    graphene = fa.build.graphene(a=2.46, vacuum=20.0)
    lg = fa.symmetry.find_layer_group(graphene)
    print(f"Graphene Layer Group: L{lg['number']} ({lg['symbol']}, order={lg['order']})")

    chain = fa.Atoms("Cu", [[7.5, 7.5, 0.0]], cell=[15.0, 15.0, 2.5], pbc=[False, False, True])
    rg = fa.symmetry.find_rod_group(chain)
    print(f"Cu 1D Chain Rod Group: R{rg['number']} ({rg['symbol']}, order={rg['order']})")

    water = fa.Atoms("H2O", [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
    mpg = fa.symmetry.molecular_point_group(water)
    print(f"H2O Molecular Point Group: {mpg['symbol']} (order={mpg['order']})")

    print("\n=== 2. Magnetic Space Group (BNS/OG), Neumann Tensors & Neutron Diffraction ===")
    fe = fa.build.bcc("Fe", 2.86, cubic=True)
    fe.set_magmoms([[0.0, 0.0, 2.2], [0.0, 0.0, 2.2]])
    msg = fa.symmetry.find_magnetic_symmetry(fe)
    tensors = fa.symmetry.neumann_tensor_constraints(fe)
    print(
        f"FM BCC Fe: {msg['magnetic_type']} | BNS={msg['bns_number']} ({msg['bns_label']}) | "
        f"AHE allowed={tensors['ahe_allowed']}, ME allowed={tensors['magnetoelectric_allowed']}"
    )

    fe_afm = fa.build.bcc("Fe", 2.86, cubic=True)
    fe_afm.set_magmoms([[0.0, 0.0, 2.2], [0.0, 0.0, -2.2]])
    neutron = fa.analysis.magnetic_neutron_diffraction(fe_afm, wavelength_a=1.54, two_theta_max_deg=70.0)
    n_mag_peaks = int(np.sum(np.asarray(neutron["magnetic_intensities"]) > 1e-3))
    print(f"AFM BCC Fe neutron diffraction: {n_mag_peaks} magnetic Bragg peaks detected")

    print("\n=== 3. Spin Space Group & Altermagnet Classification (Rutile RuO2) ===")
    a, c, u = 4.49, 3.11, 0.305
    ruo2 = fa.Atoms(
        ["Ru", "Ru", "O", "O", "O", "O"],
        [
            [0.0, 0.0, 0.0],
            [0.5 * a, 0.5 * a, 0.5 * c],
            [u * a, u * a, 0.0],
            [(1 - u) * a, (1 - u) * a, 0.0],
            [(0.5 + u) * a, (0.5 - u) * a, 0.5 * c],
            [(0.5 - u) * a, (0.5 + u) * a, 0.5 * c],
        ],
        cell=[a, a, c],
        pbc=True,
    )
    ruo2.set_magmoms([1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    ssg = fa.symmetry.find_spin_space_group(ruo2)
    print(
        f"Rutile RuO2 spin classification: {ssg['magnetic_class']} "
        f"(altermagnet={ssg['is_altermagnet']}, wave={ssg['altermagnet_wave']})"
    )

    print("\n=== 4. Coupled Spin-Lattice Dynamics (Suzuki-Trotter Velocity Verlet + LLG) ===")
    fe2 = fa.Atoms("Fe2", [[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]], cell=15.0, pbc=True)
    fe2.set_magmoms([[1.32, 0.0, 1.76], [-0.88, 1.10, 1.69]])
    fe2.calc = fa.LennardJones(epsilon=0.1, sigma=2.3, cutoff=6.0)
    sld = fa.run_coupled_spin_lattice_dynamics(
        fe2,
        bonds=[(0, 1, 0.08, 1.5, 2.6)],
        timestep_fs=0.5,
        steps=100,
        gilbert_damping=0.0,
        spin_substeps=6,
        external_field_t=[0.0, 0.0, 5.0],
    )
    drift = float(np.max(np.abs(sld["total_energy_ev"] - sld["total_energy_ev"][0])))
    print(f"Coupled SLD (100 steps, alpha=0): max total-energy drift = {drift:.3e} eV")


if __name__ == "__main__":
    main()
