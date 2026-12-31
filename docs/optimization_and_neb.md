# Geometry Optimization, Saddle-Point Search & Reaction Paths

## 1. Local Optimizers & Filters

All optimizers support atomic constraints (`FixAtoms`, `FixLine`, `FixPlane`), coupled cell relaxation, and automatic rollback if a calculator fails mid-step:

- **Algorithms**: `SteepestDescent` (`SD`), `ConjugateGradient` (`CG` — Fletcher–Reeves / Polak–Ribière / Hestenes–Stiefel), `BFGS`, `LBFGS`, and **FIRE 2.0** (`Fire` — with step-1 handling, `dt_min`, uphill half-step rollback, and velocity-synchronized `max_step`).
- **Packwood Exponential Preconditioner (`LBFGS(preconditioner="exp")`)**: Constructs the bond-graph Laplacian preconditioner $L_{ij} = -\mu \exp(-A(r_{ij}/r_{\text{nn}} - 1))$ and solves $(L \otimes I_3) z = q$ via Jacobi-preconditioned Conjugate Gradient, dramatically accelerating convergence on large supercells, slabs, and molecules.
- **Exponential Cell Filter (`cell_filter="exp"`, `ExpCellVariables` / `FrechetCellFilter`)**: Parameterizes lattice deformations via the 6-DOF symmetric strain logarithm $\mathbf{H} = \mathbf{H}_0 \exp(\mathbf{X})$ with exact Daleckii–Krein Fréchet stress derivatives — preventing inverted cells and eliminating unphysical rotations during variable-cell relaxation.
- **Symmetry-Preserving Relaxation (`FixSymmetry` / `symmetry.symmetrize_forces` / `symmetrize_stress` / `symmetrize_magmoms`)**: Projects forces, stresses, and magnetic moments onto the exact space-group / magnetic space-group invariant subspace.

## 2. Single-Ended Saddle-Point Search (`run_dimer`)

`fa.run_dimer(atoms, initial_mode=..., fmax=1e-2)` implements the **Henkelman–Jónsson / Kästner–Sherwood Dimer** method to locate first-order transition states from a single configuration without needing a final product state or explicit Hessian:

```python
res = fa.run_dimer(atoms, initial_mode=trial_vec, fmax=1e-3, max_steps=200)
print(res["converged"], res["energy"], res["curvature"])
```

## 3. Global Optimization (`BasinHopping`)

`BasinHopping` explores the potential energy surface via Metropolis-accepted Monte Carlo moves (`cartesian`, `rattle`, `spherical`, `twist`) followed by local minimization with adaptive step-size control.

## 4. Reaction Paths: NEB, CI-NEB, AutoNEB, IDPP & Solid-State NEB

- **IDPP Interpolation (`fa.idpp_interpolate`)**: Image-Dependent Pair Potential interpolation eliminates atomic clashes in initial reaction pathways.
- **NEB & Climbing-Image NEB (`fa.NEB`)**: Uses `BatchCalculator` for parallel image evaluation (`rayon` / isolated per-image DFT directories), caches fixed endpoints, supports improved/bisect/upwind tangents with flat-plateau fallback, and provides **cubic-Hermite MEP spline interpolation** (`profile.hermite_spline(samples)` and `profile.hermite_saddle()`) using exact tangent forces $-\mathbf{F}\cdot\hat{\boldsymbol{\tau}}$.
- **AutoNEB (`fa.AutoNEB`)**: Progressively inserts images around the saddle region with PBC-aware bisection and cycle guards.
- **Solid-State NEB (`fa.run_ssneb`)**: Couples fractional atomic coordinates and the $3\times 3$ Bravais lattice cell using the Sheppard–Henkelman Jacobian $J = V^{1/3} N^{1/6}$ and exponential cell updates $\mathbf{H}_{\text{new}} = \exp(\Delta\boldsymbol{\epsilon})\mathbf{H}$ for solid-state phase transitions under optional external pressure `pressure_ev_a3`.
