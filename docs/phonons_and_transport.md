# Phonons, Anharmonicity & Electronic Transport

FastAtoms includes a self-contained pure-Rust harmonic and anharmonic lattice-dynamics engine (zero Phonopy/Phono3py dependency) alongside electronic band structure and Boltzmann transport tools.

## 1. Harmonic Phonons

- **Symmetry-Reduced Displacements**: Uses space-group (and magnetic space-group when `atoms.has_magmoms`) symmetry to minimize force evaluations, driven via `BatchCalculator` with no redundant equilibrium SCF call under central differences.
- **Native Complex Hermitian Eigensolver (`phonon::eigen`)**: Reduces $N\times N$ complex Hermitian dynamical matrices directly via native complex Householder tridiagonalization + diagonal phase reduction to real symmetric tridiagonal form, eliminating the $2N\times 2N$ real embedding overhead.
- **Born–Huang Rotational Invariance & Huang Conditions (`ph.enforce_rotational_invariance`)**: Restores exact quadratic flexural ZA dispersion in 2D materials (e.g., graphene, $\text{MoS}_2$) via constrained least squares.
- **Non-Analytical Term Correction (NAC)**: Supports both **3D Wang** ($1/N_{\text{sc}}$ supercell-normalized) and **2D Coulomb-truncated** NAC (`NacParameters`, `ph.set_nac`) with path-inferred $\mathbf{q}\to \Gamma$ LO–TO splitting.
- **Force Constant I/O**: Phonopy-compatible `FORCE_CONSTANTS` text (`read_force_constants` / `write_fc2`) and compact binary `.fa_fc2` (`read_force_constants_binary` / `write_fc2_binary`), plus `ph.set_force_constants(fc)` for post-processing without re-running displacements.

## 2. Mode Character, Irreps, Chirality & Thermal Ellipsoids

- **Irreducible Representations & IR/Raman Selection Rules (`ph.analyze_irreps`)**: Computes exact little-group characters $\chi_\nu(g)$, Mulliken labels (`T1u`, `T2g`, `A1g`, `Eg`, ...), and Schur-orthogonality projections onto $\Gamma_{\text{vec}}$ (IR activity) and $\Gamma_{\text{sym}^2}$ (Raman activity).
- **Fat Bands & Phonon Chirality (`ph.compute_fat_bands`)**: Per-atom, per-species, Cartesian ($x/y/z$ / out-of-plane), longitudinal ($|\hat{\mathbf{q}}\cdot\mathbf{e}|^2$), and phonon angular momentum / chirality $\mathbf{L}_{\mathbf{q}\nu} = \sum_\kappa \hbar\,\operatorname{Im}(\mathbf{e}_\kappa^* \times \mathbf{e}_\kappa)$.
- **Anisotropic Thermal Displacements (`ph.compute_thermal_displacements`)**: Debye–Waller tensors $U_{\alpha\beta}(\kappa, T)$ in Å², isotropic $U_{\text{iso}}$, and ready-to-paste CIF `_atom_site_aniso_U_*` blocks.

## 3. Quasi-Harmonic Approximation (QHA) & Lattice Thermal Conductivity ($\kappa_L$)

- **QHA (`compute_qha`, `fit_eos`, `mode_gruneisen`)**: Birch–Murnaghan, Vinet, and singularity-safe Murnaghan EOS fitting + eigenvector-tracked mode Grüneisen parameters.
- **Symmetry-Reduced Sparse FC3 & 3-Phonon Scattering**: Exploits crystal symmetry for FC3 displacement pairs (`build_fc3_from_calculator_symmetric`), IBZ q-point reduction, and **little-group q-triplet reduction** (`build_irreducible_triplets`) with optional momentum-conserving 6-tetrahedra energy integration, Tamura isotope scattering, and Casimir boundary scattering.
- **RTA, BiCGSTAB Exact LBTE & D-Type Wigner Transport (`ph.compute_thermal_conductivity`)**:
  - `method="rta"`: Relaxation-Time Approximation $\kappa_L(T)$ + cumulative $\kappa_{\text{cum}}(\Lambda)$ and spectral $\kappa(\omega)$.
  - `method="lbte"`: Jacobi-preconditioned **BiCGSTAB** exact linearized BTE solver capturing collective Normal-scattering enhancements.
  - `method="wigner"`: Two-channel **Wigner thermal conductivity** ($\kappa_L = \kappa_p + \kappa_c$) built on the **gauge-consistent D-type velocity operator** $\mathbf{V}^D_{\nu\nu'}(\mathbf{q})$ (invariant under lattice-vector shifts of basis atoms).

## 4. Electronic Structure & BoltzTraP Transport (`fastatoms.electronic`)

- All **14 Setyawan–Curtarolo Bravais lattices** with automatic high-symmetry k-paths (`bandpath`, `special_points`, `default_path`).
- Blöchl linear tetrahedron DOS (`density_of_states_tetrahedron`) and Gaussian / Methfessel–Paxton / Fermi–Dirac smeared DOS (`density_of_states`).
- Spin-conserving & Dirac zero-gap band-gap detection (`BandStructure.band_gap`).
- Constant-relaxation-time **electronic Boltzmann transport** (`compute_electronic_transport`): electrical conductivity $\sigma$, Seebeck coefficient $S$, electronic thermal conductivity $\kappa_e$, power factor $S^2\sigma$, and $ZT$.
