# Symmetry, Magnetism & Spin Dynamics

FastAtoms ships a complete pure-Rust crystallographic, subperiodic, molecular, magnetic, and spin-space symmetry engine with zero external symmetry dependencies.

## 1. 3D Space Groups & ITA Metadata

- **230 Space Groups (`symmetry.analyse`)**: Krivy–Gruber Type II Niggli reduction, positive-pivot HNF, unimodular LLL/Gauss-reduced `lattice_point_group` (handling high-vacuum 2D slabs), centred cosets (all 5 double-glide groups including `Cmce` #64), handedness-aware rotation classification (all 11 enantiomorphic pairs such as `P4_1`/`P4_3`), non-standard orthorhombic/monoclinic setting canonicalization (`Pbnm -> Pnma`, `P2_1/n -> P2_1/c`), and Wyckoff orbit analysis.
- **ITA Lookup Table (`symmetry.ita_space_group_info(number)`)**: Embedded metadata for all 230 space groups (symbol, Hall symbol, crystal system, centring, point group, centrosymmetry, general multiplicity, and general Wyckoff letter).
- **Wyckoff Random Crystal Generator (`build.random_crystal`)**: Generates symmetry-constrained crystals for any ITA space group `1..=230` and stoichiometry while enforcing crystal-system metrics and minimum interatomic distances.
- **General IBZ Mesh (`symmetry.generate_ibz_mesh`)**: Monkhorst–Pack shifted grids with symmetry folding and optional time-reversal toggle.

## 2. Subperiodic & Molecular Symmetry

- **80 Layer Groups (`symmetry.find_layer_group`)**: International Tables Vol. E classification (`L1`–`L80`, e.g., graphene `L80 p6/mmm`) for 2D monolayers and slabs. Also drives exact symmetry-orbit deduplication in `adsorption.find_sites`.
- **75 Rod Groups (`symmetry.find_rod_group`)**: International Tables Vol. E classification (`R1`–`R75`) for 1D nanotubes, nanowires, and polymers.
- **Molecular Point Groups (`symmetry.molecular_point_group`, `symmetry.symmetrize_molecule`)**: Classifies finite molecules into `Ih`, `Oh`, `Td`, `Dnh`, `Dnd`, `Cnv`, `D_inf_h`, `C_inf_v`, `Sn`, `Ci`, `Cs`, `C1` and projects noisy coordinates onto exact point-group symmetry.

## 3. Relativistic Magnetic Space Groups (1,651 Shubnikov Groups)

```python
import fastatoms as fa

fe = fa.build.bcc("Fe", 2.86, cubic=True)
fe.set_magmoms([[0.0, 0.0, 2.2], [0.0, 0.0, 2.2]])

msg = fa.symmetry.find_magnetic_symmetry(fe)
print(msg["magnetic_type"], msg["bns_number"], msg["bns_label"], msg["og_symbol"])

tensors = fa.symmetry.neumann_tensor_constraints(fe)
print("AHE allowed:", tensors["ahe_allowed"])
print("Magnetoelectric allowed:", tensors["magnetoelectric_allowed"])
```

- Classifies **Type I** (colorless), **Type II** (grey / paramagnetic), **Type III** (translationengleiche B&W), and **Type IV** (klassengleiche B&W with anti-translations) magnetic space groups with canonical **BNS/OG** labels and numbers, magnetic point groups, and magnetic Wyckoff allowed moment subspaces.
- **Neumann's Principle (`neumann_tensor_constraints`)**: Computes exact symmetry-allowed vs. forbidden components for $i$-tensors (symmetric conductivity) and $c$-tensors (net magnetization, pyroelectricity, anomalous Hall conductivity $\sigma_{\alpha\beta}^{\text{AHE}}$, linear magnetoelectricity $\alpha_{ij}$).
- **Magnetic IBZ (`generate_magnetic_ibz_mesh`)**: Uses $\mathbf{q}' = \theta W \mathbf{q}$ so non-reciprocal $\mathbf{q} \neq -\mathbf{q}$ points remain distinct when $\mathcal{P}$ and $\mathcal{T}$ are broken.
- **Magnetic Neutron Diffraction (`analysis.magnetic_neutron_diffraction`)**: Predicts both nuclear and magnetic Bragg peaks (including half-integer Type IV AFM reflections).

## 4. Spin Space Groups (SSGs) & Altermagnets

`symmetry.find_spin_space_group(atoms)` decouples spin rotations $U \in O(3)$ from lattice operations $\{R|\mathbf{t}\}$ via Procrustes SVD and automatically classifies:
- **Ferromagnets** and **Ferrimagnets**
- **Conventional $\mathcal{P}\mathcal{T}$ / $\mathcal{T}\boldsymbol{\tau}$ Antiferromagnets** (spin-degenerate bands everywhere)
- **$d$-, $g$-, and $i$-wave Altermagnets** (zero net magnetization with symmetry-protected spin splitting, e.g., rutile $\text{RuO}_2$ / $\text{MnF}_2$)

## 5. Spin Dynamics (LLG), Geodesic NEB (GNEB) & Coupled Spin-Lattice Dynamics (SLD)

- **`SpinHamiltonian`**: Heisenberg exchange $J_{ij}$, Dzyaloshinskii–Moriya interaction $\mathbf{D}_{ij}$, uniaxial anisotropy $K_i$, and external field $\mathbf{B}_{\text{ext}}$.
- **Depondt–Mertens LLG (`ham.step_llg`)**: Norm-preserving Rodrigues spin precession and Gilbert damping relaxation.
- **Geodesic NEB (`ham.run_gneb`)**: Computes magnetic reversal and skyrmion nucleation barriers on $(S^2)^N$ via great-circle SLERP interpolation and tangent-space projection.
- **Coupled Spin-Lattice Dynamics (`fa.run_coupled_spin_lattice_dynamics`)**: Symplectic Suzuki–Trotter integration coupling atomic Velocity Verlet with LLG spin precession and distance-dependent Heisenberg exchange forces $J(r) = J_0 e^{-\alpha(r-r_0)}$, conserving total $E_{\text{kin}}^{\text{lat}} + E_{\text{pot}}^{\text{lat}} + E_{\text{spin}}$ at $\alpha_{\text{LLG}} = 0$.
