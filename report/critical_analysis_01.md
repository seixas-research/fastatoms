# FastAtoms: Constructive Critical Analysis & Architectural Roadmap

**Report ID:** `critical_analysis_01`  
**Target Codebase:** FastAtoms (`fastatoms-core` / `fastatoms-cli` / `fastatoms-py` / `python/fastatoms`, ~64,000 LOC)  
**Scope:** Full-stack audit of core data structures, calculators, Molecular Dynamics (MD), Optimization, Global Optimization, Force Fields, Nudged Elastic Band (NEB), Phonons (Harmonic, Anharmonic/BTE, QHA), Symmetry, Electronic Structure, Analysis, I/O, CLI, and Python bindings — plus design blueprints for architectural unification, algorithmic upgrades, crystallographic & molecular symmetries, magnetic/spin groups, and scientific data visualization.

---

## Table of Contents

1. [Executive Summary & Overall Assessment](#1-executive-summary--overall-assessment)
2. [Critical Audit: What Needs Improvement in FastAtoms](#2-critical-audit-what-needs-improvement-in-fastatoms)
   - [2.1 Memory Safety, UB & Concurrency Hazards](#21-memory-safety-ub--concurrency-hazards)
   - [2.2 Critical Scientific & Numerical Bugs](#22-critical-scientific--numerical-bugs)
   - [2.3 Architectural, CLI, Schema, Packaging & Binding Debt](#23-architectural-cli-schema-packaging--binding-debt)
3. [Restructuring FastAtoms for MD, NEB, Phonons, and Optimizations](#3-restructuring-fastatoms-for-md-neb-phonons-and-optimizations)
   - [3.1 Unified Layered Architecture](#31-unified-layered-architecture)
   - [3.2 Cross-Cutting Primitives (Batching, Filters, Checkpoints, Observers)](#32-cross-cutting-primitives-batching-filters-checkpoints-observers)
   - [3.3 Domain-Specific Structural Redesigns](#33-domain-specific-structural-redesigns)
   - [3.4 Unified YAML Workflow Engine & CLI Consolidation](#34-unified-yaml-workflow-engine--cli-consolidation)
4. [Algorithmic Improvements Across the Codebase](#4-algorithmic-improvements-across-the-codebase)
   - [4.1 Core Geometry & Neighbor Lists](#41-core-geometry--neighbor-lists)
   - [4.2 Molecular Dynamics & Enhanced Sampling](#42-molecular-dynamics--enhanced-sampling)
   - [4.3 Classical Force Fields & Electrostatics](#43-classical-force-fields--electrostatics)
   - [4.4 Local & Global Geometry Optimization](#44-local--global-geometry-optimization)
   - [4.5 Reaction Paths (NEB, SS-NEB, AutoNEB, Saddle Refinement)](#45-reaction-paths-neb-ss-neb-autoneb-saddle-refinement)
   - [4.6 Harmonic, Anharmonic & QHA Phonons](#46-harmonic-anharmonic--qha-phonons)
   - [4.7 Electronic Structure & Trajectory Analysis](#47-electronic-structure--trajectory-analysis)
5. [Leveraging Crystal & Molecular Symmetries for Quality and Performance](#5-leveraging-crystal--molecular-symmetries-for-quality-and-performance)
   - [5.1 Fixing & Elevating the Core Symmetry Engine](#51-fixing--elevating-the-core-symmetry-engine)
   - [5.2 Adding Molecular (Non-Crystallographic) Point Groups](#52-adding-molecular-non-crystallographic-point-groups)
   - [5.3 Module-by-Module Symmetry Acceleration & Quality Gains](#53-module-by-module-symmetry-acceleration--quality-gains)
6. [Magnetic Space Groups & Spin Space Groups for Magnetic Materials](#6-magnetic-space-groups--spin-space-groups-for-magnetic-materials)
   - [6.1 First-Class Spin & Magnetic Moment Data Model](#61-first-class-spin--magnetic-moment-data-model)
   - [6.2 Relativistic Magnetic Space Groups (1,651 Shubnikov Groups)](#62-relativistic-magnetic-space-groups-1651-shubnikov-groups)
   - [6.3 Spin Space Groups (SSGs) for Weak-SOC & Altermagnets](#63-spin-space-groups-ssgs-for-weak-soc--altermagnets)
   - [6.4 Spin-Aware Workflows Across FastAtoms](#64-spin-aware-workflows-across-fastatoms)
7. [Data Visualization Tools (Vibrational Modes & Beyond)](#7-data-visualization-tools-vibrational-modes--beyond)
   - [7.1 Architecture: Zero-GUI Rust Core + Modular `fastatoms.viz`](#71-architecture-zero-gui-rust-core--modular-fastatomsviz)
   - [7.2 Vibrational Mode Visualization Suite](#72-vibrational-mode-visualization-suite)
   - [7.3 Visualization Across NEB, MD, Electronic, Magnetic & Symmetry Workflows](#73-visualization-across-neb-md-electronic-magnetic--symmetry-workflows)
8. [Prioritized Implementation Roadmap](#8-prioritized-implementation-roadmap)

---

## 1. Executive Summary & Overall Assessment

FastAtoms is an ambitious, impressively broad pure-Rust atomistic simulation engine (`fastatoms-core`) paired with PyO3/NumPy Python bindings (`fastatoms-py`) and a CLI (`fastatoms-cli`). Its core thesis — delivering ASE-like Python ergonomics backed by a self-contained, zero-C-dependency Rust numerical core — is compelling and already yields tangible results:

- **Validated performance advantage:** On 256-atom Lennard-Jones FCC argon, FastAtoms achieves **46×–237× speedups** over ASE 3.30.0 with **2× lower import RSS** and **~11× lower working memory**, while matching single-point energies to `3.7e-16` relative accuracy.
- **Remarkable feature breadth:** In ~64,000 LOC, FastAtoms implements space groups 1–230 from scratch, harmonic + anharmonic BTE/Wigner + QHA phonons, NEB/CI-NEB/AutoNEB/IDPP, NVE/NVT/NPT MD with SHAKE/RATTLE, classical Ewald water force fields, five local optimizers + basin hopping, three DFT interfaces (VASP, Quantum ESPRESSO, SIESTA), MLIP worker integration, electronic DOS/bands/transport, adsorption, Wulff/nanotube/2D builders, and multi-format I/O.
- **Clean foundation to build on:** Explicit ASE unit conventions, `rayon` data parallelism in several inner loops, solid Rust/Python module organization, and genuine reuse of `optimize::Optimizer` inside `NEB` and `IDPP`.

However, rapid feature expansion has outpaced mathematical verification, memory-safety discipline across the FFI boundary, and architectural unification. Our line-level audit uncovered **critical memory-safety bugs (Use-After-Free & aliasing UB in PyO3 zero-copy views)**, **severe numerical/physics bugs that silently corrupt scientific outputs** (including a **1,558× error** in phonon group-velocity-squared thermal conductivity, a **2.26 × 10¹⁴× error** in 3-phonon scattering prefactors, a **4.184× unit bug** in SPC/E water self-energy, silent force scrambling on VASP cache hits, missing centred cosets and enantiomorph collapse in space-group identification, and non-symplectic NPT/PIMD integrators), as well as significant **CLI/schema fragmentation and Rust-vs-Python binding gaps**.

### Module Health Scorecard

| Subsystem | Functional Breadth | Scientific / Algorithmic Rigor | Safety & Performance | Python / CLI Parity | Priority |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Core (`Atoms`, `Cell`, `NeighborList`)** | High | Medium | **Critical** (PyO3 UAF/UB; cache bugs) | High | **P0** |
| **Calculators (DFT & MLIP)** | High | Medium | **Critical** (VASP cache force scramble; QE key leak) | Medium | **P0** |
| **Phonons (Harmonic, BTE, QHA)** | Very High | **Critical** (velocity, BTE, IBZ, NAC, rotational bugs) | Medium | Low–Medium | **P0** |
| **Symmetry (`symmetry/`, `phonon/symmetry`)** | High | **Critical** (cosets, enantiomorphs, Wyckoff, slabs) | Medium | Medium | **P0** |
| **Molecular Dynamics (`md/`)** | High | Low–Medium (NPT, Nose, PIMD, Langevin+SHAKE) | Medium | Low (`enhanced.rs` unbound) | **P1** |
| **ForceField (`forcefield/`)** | Medium | **Critical** (SPC/E kJ/kcal, tail virial) | Low (2× NL, $O(N^2)$ tail, no PME) | Medium | **P1** |
| **Optimization & GlobalOpt** | Medium–High | Medium (`CellVariables`, FIRE step-1, PBC clashes) | Medium | Medium | **P1** |
| **NEB / AutoNEB / IDPP** | High | Medium–High (serial, flat tangent, AutoNEB PBC/loop) | Low (no parallel images; double DFT) | Medium–High | **P1** |
| **Electronic & Analysis** | Medium | Low–Medium (7 missing Bravais, Dirac gap, XRD/QL) | Medium | Low (transport/XRD/QL unbound) | **P2** |
| **I/O, Schema & CLI** | High | Low–Medium (LAMMPS/PDB/XSF/write_frames bugs) | Medium | Low (dead `WorkflowSchema`, 3 CLIs) | **P1** |
| **Visualization** | **Absent** | — | — | None | **P2** |

---

## 2. Critical Audit: What Needs Improvement in FastAtoms

### 2.1 Memory Safety, UB & Concurrency Hazards

1. **Use-After-Free & Rust Aliasing UB in Zero-Copy NumPy Views**  
   *Locations:* `crates/fastatoms-py/src/bind_atoms.rs:210-219, 585-588, 614-617`; `crates/fastatoms-py/src/helpers.rs:204-265`.  
   `PyAtoms::get_positions_prop`, `get_numbers_prop`, and `PyAtomProxy::position` lock `Arc<Mutex<Atoms>>`, extract `a.positions().as_ptr()`, **drop the `MutexGuard`**, and expose the raw pointer as a **writable** NumPy view via `make_view_2d(..., writable = true)`.
   - **UAF:** Keeping `PyAtoms` alive as the NumPy `base` does not stop `Vec<f64>`/`Vec<i32>` reallocation on `atoms.append()`, `extend()`, `del atoms[i]`, or `reserve()`. Existing `pos = atoms.positions` arrays immediately point to freed heap memory.
   - **Unenforced generation counter:** `Atoms::generation()` (`core/atoms.rs:94, 132-138`) is never checked anywhere, and `positions_vec_mut()` (`atoms.rs:222-224`) permits reallocation without incrementing it.
   - **Aliasing UB & invariant bypass:** Writing to `atoms.positions[0, 0] = ...` mutates memory inside `Mutex<Atoms>` without acquiring the lock (data race under `py.detach`), and writing `atoms.numbers[0] = 999` bypasses the `[0, 118]` check in `set_numbers`.
   - **Dangling `NebImage` views:** `AtomsStorage::NebImage { neb, index }` (`bind_atoms.rs:84-88`) becomes dangling whenever `AutoNEB` inserts or prunes images in `neb.images: Vec<Atoms>`.
   - *Fix:* Guard active buffer exports with a borrow-count / pin state (`AtomicUsize` export count that rejects structural reallocation while views are live, or switch writable views to copy-on-write / explicit context manager `with atoms.positions_view() as pos:`), and make `numbers` read-only or validated on write-back.

2. **GIL Deadlocks & Thread-Local Exception Loss**  
   *Locations:* `crates/fastatoms-py/src/bind_phonon.rs` (`compute_thermal_conductivity`, `compute_mesh`, `band_structure`, `dos`), `crates/fastatoms-py/src/bind_neb.rs:612-620` (`PyAutoNEB::{insert_image, prune_image}`), `crates/fastatoms-py/src/helpers.rs:146-168`.  
   Several Rust methods invoke calculators or `rayon` parallel loops while still holding the Python GIL; if a custom Python `Calculator` is attached, calling back into Python from a worker thread deadlocks or loses `STASHED_PY_ERR` on the worker's thread-local storage. Additionally, `PyAtoms` ↔ `PythonCalculatorBridge` (`bind_calculators.rs:314-319`) forms an uncollectable reference cycle when a Python calculator stores `self.atoms` (missing `__traverse__`/`__clear__`).

3. **Hidden Full-Clone Overhead on Every Python Property Call**  
   *Locations:* `crates/fastatoms-py/src/bind_atoms.rs:140-153, 1173-1197`; `bind_calculators.rs:362-518`; `bind_md.rs:747-789`.  
   Every `atoms.get_forces()`, `atoms.get_potential_energy()`, and `dynamics.step(atoms)` deep-clones the entire `Atoms` struct (`to_core_cloned()`), runs detached, and writes back (`sync_from()`). With a Python custom calculator, `Atoms` is cloned a **second** time inside `PythonCalculatorBridge::compute`, and `implemented_properties()` re-acquires the GIL inside the per-property loop!

---

### 2.2 Critical Scientific & Numerical Bugs

The table below catalogs the highest-impact verified correctness bugs discovered during the line-by-line audit.

| Severity | Module & Location | Verified Bug & Quantitative Impact |
| :---: | --- | --- |
| **S1** | `phonon/velocity.rs:186` | **Group velocity off by $(2\pi)^2 \approx 39.48\times$:** `acc * (conv2 / (TAU * f_sum))` divides by `TAU` instead of multiplying by `TAU` (since $\omega = 2\pi\nu$ and $\partial D/\partial k$ differentiates w.r.t. $\text{rad}/\text{Å}$). Propagates as $16\pi^4 \approx 1,558.55\times$ error in all RTA/Wigner $\kappa_L$. Unit test (`velocity.rs:220-260`) passed vacuously because LJ `cutoff=5.0 < a=5.26` yielded all-zero frequencies and velocities! |
| **S1** | `phonon/anharmonic/bte.rs:314-316` | **3-phonon scattering prefactor off by $36 \times 2\pi \times 10^{12} \approx 2.26 \times 10^{14}\times$:** Uses `18*PI*HBAR/(8*nq)` (missing $1/(3!)^2 = 1/36$ for $\Gamma_\lambda$) and divides by `THZ_TO_RAD_S.powi(3)` instead of `powi(4)` (missing $1/(2\pi\cdot 10^{12})$ from $\delta(\omega) = \delta(\nu)/(2\pi\cdot 10^{12})$). |
| **S1** | `phonon/phonons.rs:811`, `bte.rs:248-252` | **Wrong reciprocal rotation matrix in IBZ folding:** Uses `op.rotation.transposed() * qs` ($W^T \mathbf{q}$), whereas row-vector real-space convention $\mathbf{s}' = \mathbf{s}W$ requires $W^{-1}\mathbf{q}$ (or $W\mathbf{q}$ over the group). Breaks isometry on hexagonal, trigonal, monoclinic, triclinic, and primitive FCC/BCC lattices. `bte.rs:233` also uses the **supercell** point group instead of the unit-cell point group. |
| **S1** | `phonon/rotational.rs:124-138` | **Double-counted lattice shifts in rotational invariance:** `rj + lat * A - ri` adds `base * A` twice because `positions_super[j]` already includes `base * A`. Also averaging degenerate Wigner-Seitz pairs (`+R` and `-R`) zeroes their Huang tensor $R_\gamma R_\delta$ contribution, and compact `(np × ns)` FC2 skips transpose symmetrization. |
| **S1** | `phonon/phonons.rs:626-637`, `nac.rs:186-215` | **Broken 3D & 2D NAC:** (1) Unattenuated $q \to 0$ 3D Wang correction added at *all* $q \neq 0$ (even zone boundaries!) without $1/N_{\text{sc}}$ weighting or Gonze dipole subtraction; (2) missing $2\pi$ in `q_cart` for 2D NAC (`Cell::reciprocal()` omits $2\pi$); (3) zero LO-TO splitting at exact $\Gamma$ on band paths because `q_dir = None`; (4) `velocity.rs` ignores NAC completely. |
| **S1** | `phonon/anharmonic/bte.rs:334-356`, `scattering.rs:162, 192` | **Broken 3-phonon tetrahedron & vertex:** Shifts both `q1` and `q2` by `+1` (violating $\mathbf{q}+\mathbf{q}_1+\mathbf{q}_2=\mathbf{G}$), uses only 1 simplex instead of 6 tetrahedra; `three_phonon_vertex` uses raw `lattice_point` instead of Wigner-Seitz vectors; `tamura_isotope_rate` is missing a factor of $\pi$. |
| **S1** | `forcefield/mod.rs:461` | **4.184× unit bug in SPC/E polarization self-energy:** Writes `5.22 * units::kcal_per_mol` instead of `5.22 * units::kJ_per_mol` (Berendsen 1987), introducing $+0.172\text{ eV/molecule}$ ($+16.6\text{ kJ/mol}$) error. |
| **S1** | `forcefield/mod.rs:1542, 1739-1767` | **LJ tail virial pressure off by 2×–4× & shift/tail contradiction:** Enables `shift=true` and `tail=true` simultaneously by default; sets $P_{\text{tail}} = U_{\text{tail}}/V$ instead of Allen–Tildesley virial pressure; recomputes an $O(N^2)$ pair sum on every single force evaluation. |
| **S1** | `calculators/mod.rs:777-788`, `vasp.rs:809, 845` | **VASP cache hit silently scrambles forces:** On `.fastatoms_meta.json` cache hit, `parse_output()` runs before `write_input()`, so `self.order` is empty/stale and forces are returned in POSCAR species-grouped order instead of `atoms` order. |
| **S1** | `calculators/{vasp,quantum_espresso,siesta}.rs` | **Execution/cache keys leak into DFT inputs:** `"execution"`, `"use_cache"`, `"job_name"` are missing from `RESERVED_KEYS`, writing `execution = 'slurm'` into QE `&SYSTEM` (aborting `pw.x`), `EXECUTION = slurm` into `INCAR`, and `use.cache` into SIESTA `.fdf`. |
| **S1** | `symmetry/mod.rs:1577-1595, 1417-1432, 1690` | **Space-group & Wyckoff classification failures:** (1) Centred cosets are never expanded → all 5 double-glide groups (`Aem2`, `Cmce`, etc.) unreachable and centred cells misclassified; (2) rotation handedness ignored → all 11 enantiomorphic pairs (`P4_3`/`P4_1`, `P3_2`/`P3_1`, `P6_5`/`P6_1`, etc.) collapse; (3) non-standard orthorhombic/monoclinic settings (`Pbnm`, `P2_1/n`) return `number = 0`; (4) reverse rhombohedral fails 50% of the time; (5) Wyckoff letters are sequentially fabricated `'a','b','c'...`; (6) `bound > 12` crashes on 2D slabs with $c/a > 10.4$. |
| **S1** | `md/thermostat.rs:185`, `barostat.rs:257-318`, `dynamics.rs:584` | **Non-canonical / non-symplectic MD:** `NoseThermostat` uses $g = N_f + 1$ in real-time equations (biases $T$ hot by $(N_f+1)/N_f$) and overflows `s *= exp(...)`; `ParrinelloRahmanBarostat` uses 1st-order Euler $I \pm \dot\epsilon\Delta t$, asymmetric cell deformation (only before VV, causing 2× force calls/step and $O(\Delta t)$ drift), omits MTK $(1+1/N_f)$ term, omits barostat thermostatting, and omits constraint virial. |
| **S1** | `md/enhanced.rs:417, 497-579` | **Broken PIMD integrator & Hamiltonian:** $\omega_P = \sqrt{P} k_B T/\hbar$ without scaling physical forces by $1/P$, AND `step_with_forces` reuses stale pre-drift forces for the second half-kick. `wham_1d` overflows `exp()` without log-sum-exp. |
| **S1** | `io/{formats,lammps,pdb,xsf}.rs` | **Format corruption bugs:** `write_frames`/`append` catch-all writes extxyz text into `.pdb`/`.xsf`/`.lmp`/`.cif`; `lammps_data_to_string` drops upper-triangular cell entries; `pdb` parses protein alpha-carbon `CA` as Calcium (`Ca`); `xsf` lets `CONVVEC` overwrite `PRIMVEC`. |
| **S2** | `core/neighbor_list.rs:549-592` | **`NeighborListCache` stale geometry & unchecked options:** Cache hits return stale `vectors`/`distances` without recomputing, ignore changes to `self_interaction`/`store_vectors`/`store_distances`, and do raw Cartesian (non-MIC) skin checks. |
| **S2** | `core/atoms.rs:940-1079`, `python/__init__.py:557` | **Silent metadata loss:** `Atoms::remove` (`del atoms[i]`), `subset`, `repeat`, `make_supercell`, and `symmetry::rebuild` drop `info`, `constraints`, `calculator`, and/or `extra` arrays; `from_ase()` puts `"initial_magmoms"` in `_ASE_RESERVED_ARRAYS` and silently discards it. |
| **S2** | `optimize/{variables.rs, algorithms.rs, optimizer.rs}` | **Optimizer pitfalls:** `Optimizer` takes `pressure` in raw `eV/Å³` while `Dynamics` takes `GPa` (and `PyDynamics.pressure` getter returns `eV/Å³`!); `CellVariables` has 3 rotational zero modes, no $\det(S)\le 0$ guard, breaks with `FixAtoms`, and throttles 1000-atom cell steps to $0.02\%$ strain; `Fire` halves `dt` on step 1 (`power == 0`) and desyncs velocity under `max_step`. |
| **S2** | `neb/mod.rs:371-439, 845, 1147` | **NEB/AutoNEB pitfalls:** Double DFT SCF per image (`get_potential_energy` then `get_forces`); endpoints re-evaluated every step due to shared calculator thrashing; zero tangent on flat plateaus; `AutoNEB` ignores PBC during insertion/redistribution and can infinite-loop when `prune=true`. |
| **S2** | `electronic/mod.rs:184-271, 993`, `analysis/{mod,diffraction}.rs` | **Electronic & Analysis bugs:** 7/14 Bravais lattices missing; Dirac semimetals (graphene) report a spurious non-zero band gap; `direct_gap` mixes spin channels; `structure_factor_reciprocal` truncates reciprocal vectors on non-orthogonal cells (`1/|b_i|` vs `|a_i|`); `powder_xrd` uses constant $Z_j$ instead of Cromer–Mann $f_j(q)$; `steinhardt_ql` is $O(N^2)$ and misses multi-image neighbors. |
| **S2** | `build/mod.rs:300, 378, 530, 920, 2074`, `adsorption/mod.rs:222` | **Builder & Adsorption bugs:** `rhombohedral` returns `NaN` for $\alpha \ge 120^\circ$; `bulk(Orthorhombic)` ignores `b`; `wulff` hardcodes cubic $O_h$ symmetry and $i\cdot a$ tiling (corrupts HCP/tetragonal clusters); `orthogonal=True` slabs fail to transform `adsorbate_sites`; `adsorption` crashes on 2D monolayers (`highest - 1` yields 0 surface atoms). |

---

### 2.3 Architectural, CLI, Schema, Packaging & Binding Debt

1. **Dead `WorkflowSchema` vs. Permissive Runtime YAML:** `crates/fastatoms-core/src/io/schema.rs` (500 lines) defines a strict `serde` schema with `deny_unknown_fields`, `slurm`, and full `PhononSchema` (`nac`, `rotational_invariance`, `modulation`, `thermal_conductivity`), yet **nothing in `fastatoms-cli`, `fastatoms-py`, or `read_yaml_file` ever calls it**. Worse, `WorkflowSchema` rejects NEB decks and cannot even parse YAML produced by `fastatoms::write_yaml`.
2. **Three Divergent CLI Binaries:** `fastatoms.rs` (`clap`), `fastatoms-run.rs` (hand-rolled arg parser), and `fastatoms-interpolate.rs` have drifted apart: `fastatoms-run` skips `Task::SinglePoint` and silently exits `0` on calculator errors; `fastatoms run` lacks `AutoNEB`, ignores `output.trajectory` for NEB, and instantiates the calculator twice for phonons; `fastatoms interpolate` drops IDPP tuning flags and clash exit codes.
3. **Version & Dependency Drift:** `Cargo.toml` and `conda/meta.yaml` declare `0.2.5`, while `pyproject.toml` declares **`0.3.1`** and `requires-python = ">=3.13"` (vs. `>=3.9` in `README.md` and `conda/meta.yaml`). `tests/python/test_versioning.py` silently skips when an external script is absent, so CI never catches the mismatch.
4. **Documentation & Stub Drift:** `README.md` still contains C++ API examples (`fastatoms::io::ExtxyzWriter`, `std::from_chars`) and advertises in-process LibTorch MLIP execution even though `torch_available()` is hardcoded `false` (`mlip.rs:235-248`) and `worker_script_path()` fails to locate `worker.py` in installed conda/pip packages.
5. **Large Rust-vs-Python Binding & Stub Gaps:** Major Rust capabilities are completely unbound in `fastatoms-py` (`md/enhanced.rs`, `phonon/nac.rs`, `phonon/qha`, `SparseFC3`, `solve_lbte_single_t`, `electronic/transport.rs`, `analysis/diffraction.rs`, `ExtxyzReader`/`ExtxyzWriter`, `WorkflowSchema`, `ExecutionMode`/`SlurmConfig`, `NeighborListCache`). Meanwhile `python/fastatoms/__init__.pyi` omits ~100 exported symbols behind `__getattr__` and incorrectly types `Cell.lengths`/`angles`/`volume` as methods instead of properties.
6. **Test Coverage Blind Spots:** Zero Rust tests exist in `fastatoms-cli` or `fastatoms-py`. Several core physics tests are vacuous or use synthetic mocks (e.g., `velocity.rs` zero-interaction test; `bte.rs` synthetic hardcoded rates; `bench_lennard_jones_cached` never perturbs atoms between calls).

---

## 3. Restructuring FastAtoms for MD, NEB, Phonons, and Optimizations

Today, each major workflow (`md`, `neb`, `phonon`, `optimize`, `globalopt`) manages its own calculator calls, caching, constraints, logging, and file I/O in slightly different, incompatible ways — leading to code duplication, inconsistent units (`GPa` vs `eV/Å³`), sequential bottlenecks, and inability to compose workflows (such as `relax → phonon` or `relax → NEB` or `MD + metadynamics`).

### 3.1 Unified Layered Architecture

We recommend refactoring `fastatoms-core` (and optionally splitting heavy subsystems into internal workspace crates or clean Cargo feature modules) into **five explicit, acyclic architectural layers**:

```mermaid
flowchart TD
    subgraph L5["Layer 5: Frontends & Ecosystem"]
        PY["fastatoms-py (Safe PyO3 Views + GIL Policy)"]
        CLI["fastatoms-cli (Single Unified clap Binary)"]
        VIZ["fastatoms.viz (Python Plotting / WebGL / Export)"]
    end

    subgraph L4["Layer 4: Simulation Workflows & Drivers"]
        OPT["optimize (L-BFGS, BFGS, CG, FIRE2, Precond)"]
        MD["md (MTK NPT, BAOAB, CSVR, PIMD, Metadynamics)"]
        NEB["neb (CI-NEB, SS-NEB, AutoNEB, IDPP, Dimer)"]
        PH["phonon (Harmonic, NAC, Anharmonic/BTE, QHA)"]
        GO["globalopt (Basin/Minima Hopping, GA)"]
    end

    subgraph L3["Layer 3: Coordinate Filters, Biases & Observers"]
        FLT["CoordinateFilter (FixAtoms, FixSymmetry, ExpCellFilter)"]
        BIAS["BiasCalculator (Umbrella, Metadynamics, Wall)"]
        OBS["Observer / Checkpoint / Streaming Trajectory"]
    end

    subgraph L2["Layer 2: Evaluation & Execution Layer"]
        CALC["Calculator + BatchCalculator Trait"]
        EXEC["ExecutionEngine (Local, Rayon, Slurm/HPC, Content-Addressed Cache)"]
        POT["Engines: LJ, ForceField/SPME, VASP, QE, SIESTA, MLIP, Python"]
    end

    subgraph L1["Layer 1: Foundational Core & Symmetry"]
        ATOMS["Atoms (Positions, Cell, Magmoms, Constraints, Pin/Gen)"]
        NL["NeighborList + SkinCache + Exact Triclinic MIC"]
        SYM["symmetry (32 PG, Molecular PG, 230 SG, 1651 MSG, SSG, IBZ)"]
        IO["io (Unified WorkflowSchema, Streaming ExtXYZ, CIF/mCIF, XSF, VASP)"]
    end

    L5 --> L4
    L4 --> L3
    L3 --> L2
    L4 --> L2
    L2 --> L1
    L3 --> L1
```

**Immediate structural fix:** Un-invert the dependency between `phonon/symmetry.rs` and `symmetry/mod.rs` by moving `PositionIndex`, `SymmetryOperation`, `SymmetryDataset`, `lattice_point_group`, `find_symmetry`, and `site_symmetry` into `crates/fastatoms-core/src/symmetry/` (and moving `make_supercell` out of `phonon/supercell.rs` into `core/supercell.rs`, since `build/` already imports it!).

---

### 3.2 Cross-Cutting Primitives (Batching, Filters, Checkpoints, Observers)

To make MD, NEB, Phonons, and Optimization first-class, scalable, and composable, introduce four shared traits in `fastatoms-core`:

#### 1. `BatchCalculator` & Request-Specific `PropertiesMask`
Currently, `NEB::evaluate_images` and `Phonons::run` serialize evaluations through one `Arc<Mutex<dyn Calculator>>`, thrashing caches, overwriting DFT run directories, and issuing double DFT SCF calls.

```rust
bitflags! {
    pub struct PropertySet: u32 {
        const ENERGY      = 1 << 0;
        const FORCES      = 1 << 1;
        const STRESS      = 1 << 2;
        const MAGMOMS     = 1 << 3;
        const ENERGIES    = 1 << 4; // per-atom energies
        const DIPOLE      = 1 << 5;
        const BORN_CHARGE = 1 << 6;
    }
}

pub trait Calculator: Send + Sync {
    fn calculate(&mut self, atoms: &Atoms, props: PropertySet) -> Result<Results>;
    fn implemented_properties(&self) -> PropertySet;
    /// Clone or spawn an isolated worker instance rooted at `subdir` (for DFT/HPC/rayon).
    fn clone_for_directory(&self, subdir: &Path) -> Result<Box<dyn Calculator>> { ... }
}

pub trait BatchCalculator: Send + Sync {
    /// Evaluate a batch of independent structures (NEB images, phonon displacements,
    /// PIMD beads, GA population) in parallel (rayon / batched GPU MLIP / Slurm array).
    fn calculate_batch(
        &mut self,
        structures: &[&Atoms],
        props: PropertySet,
    ) -> Result<Vec<Results>>;
}
```
- **Why this transforms FastAtoms:**
  - **MLIPs:** A single IPC/GPU call evaluates all 7 NEB images or 16 PIMD beads in one batched PyTorch/JAX forward pass (**3–8× GPU throughput**).
  - **Rust forcefields / LJ:** `rayon` evaluates all images/displacements/beads concurrently with thread-local `NeighborListCache`.
  - **DFT (`VASP`, `QE`, `SIESTA`):** Each image/displacement automatically stages into `work_dir/disp_0001/`, `work_dir/img_02/` with optional Slurm job-array submission (`ExecutionMode::SlurmArray`) and resumable input-hash caching (storing `order` permutation inside `.fastatoms_meta.json` to eliminate the VASP force-scrambling bug!).
  - **No double SCF:** Callers pass `PropertySet::ENERGY | PropertySet::FORCES` in a single atomic call.

#### 2. Composable `CoordinateFilter` / `SystemView` (Unifying Constraints, Cell Relaxation & Symmetry)
Instead of hardcoding `AtomicVariables` vs `CellVariables` in `optimize/` and separately handling `Constraint` vs `DistanceConstraint` in `md/`:
- Define a `Filter` trait wrapping `&mut Atoms` with `pack() -> Vec<f64>`, `unpack(&[f64])`, `transform_gradient(forces, stress) -> Vec<f64>`, `project_velocities()`, and `removed_dof()`.
- Compose filters cleanly: `FixSymmetry(ExpCellFilter(FixAtoms(atoms)))`. Both `Optimizer` and `NEB` (for Solid-State NEB!) consume any `Filter` seamlessly.

#### 3. Composable `BiasCalculator` Decorator
Wrap any `Calculator` with additive bias potentials (`UmbrellaBias`, `MetadynamicsBias`, `ConfiningWall`, `HarmonicRestraint`, `D3Dispersion`):
- Immediately integrates `md/enhanced.rs` into `Dynamics` (and even `Optimizer`/`NEB`!) with zero special-casing inside `Dynamics::step()`.
- Enables `UmbrellaSampling` and `Metadynamics` with VASP, MACE, Lennard-Jones, or SPC/E water identically.

#### 4. Unified `Observer`, `Checkpoint`, and Typed `Units`
- **Unified `Observer` trait** across `Optimizer`, `Dynamics`, `NEB`, and `BasinHopping`, supporting interval-based logging (`BufWriter`), streaming binary/extxyz trajectory output, early-stopping hooks, and live progress callbacks.
- **Serializable `Checkpoint` (`serde`)**: Save and resume `LBFGS` history, `Dynamics` thermostat/barostat extended variables + RNG state, `AutoNEB` image bands, and `Phonons` partial displacement force sets (critical for HPC walltime limits!).
- **Eliminate unit mismatches**: Standardize external API pressure to **GPa** across `Optimizer`, `Dynamics`, `QHA`, and YAML schemas (or accept `Pressure::GPa(f64)` / `Pressure::EvPerA3(f64)` in Rust).

---

### 3.3 Domain-Specific Structural Redesigns

| Workflow | Current Structural Bottleneck | Proposed Structural Redesign |
| --- | --- | --- |
| **Molecular Dynamics (`md/`)** | Fixed hardcoded 6-step sequence in `Dynamics::step()`; `barostat.deform_cell()` runs asymmetrically and invalidates VV force cache; `enhanced.rs` is completely detached; two separate constraint hierarchies. | Replace hardcoded loop with a **composable symmetric Trotter `Propagator` stack** (`O` thermostat, `B` momentum kick, `A` drift + cell exponential, `C` holonomic constraint projection via unified `HolonomicConstraint` trait: `SHAKE`/`RATTLE`/`SETTLE`). Integrate `BiasCalculator` for Umbrella/Metadynamics and add `MultiReplicaDynamics` backed by `BatchCalculator` for **PIMD**, **Parallel Tempering (REMD)**, and **Multiple-Walker Metadynamics**. |
| **Optimization (`optimize/`)** | `Optimizer::minimize()` forces `x.len() % 3 == 0`; `CellVariables` hardcoded to 9-DOF $S$ with $N$-scaling; `Fire` tightly coupled to generic `max_step` scaling; no preconditioning hook. | Generalize `Optimizer` to arbitrary $d$-dimensional `Objective` (`f64` slices + optional `Preconditioner` trait `apply_inv_p(&grad) -> dir`). Move `AtomicCoords`, `ExpCellFilter` (6-DOF), `SymmetryReducedCoords`, and `FixedBondCoords` into `CoordinateFilter`. Give `FIRE2` direct step ownership (so `max_step` scales displacement and velocity consistently). |
| **NEB (`neb/`)** | Sequential single-mutex evaluation; re-evaluates fixed endpoints every step; atomic-only DOFs (no cell NEB); `AutoNEB` duplicates interpolation without PBC; `BandProfile` lacks spline interpolation. | Use `BatchCalculator` over movable images `1..N-1` (caching endpoints once). Parameterize `NEB` over `CoordinateFilter` so **Solid-State NEB (SS-NEB)** shares the exact same tangent/spring/CI machinery as atomic NEB. Separate `BandInterpolator` trait (`Linear`, `IDPP`, `Geodesic` / `ImageDependentPair`) and add `CubicHermiteProfile` using tangent forces $dE/ds = -\mathbf{F}\cdot\hat\tau$. |
| **Phonons (`phonon/`)** | `Phonons` cannot import external `ForceConstants` (`set_force_constants` missing); `SparseFC3` is invisible to Python and recomputed inside `compute_thermal_conductivity`; `Phonons::run` is serial; `LBTE` disconnected from FC3. | Decouple into a **3-stage data pipeline**: (1) `DisplacementPlanner` (symmetry-reduced FC2 & FC3 + resumable `BatchCalculator` runner + `.fa_fc2`/`.fa_fc3` checkpointing), (2) `HarmonicModel` (FC2 + Gonze/Wang NAC + rotational invariance + fast Hermitian eigensolver + `BandStructure`/`PhononMesh`/`Thermal`/`ADPs`), (3) `AnharmonicModel` (FC3 + symmetry-reduced triplets + RTA / exact LBTE / Wigner $\kappa_L$ + QHA). |

---

### 3.4 Unified YAML Workflow Engine & CLI Consolidation

1. **Single Source of Truth for YAML (`WorkflowSchema`):** Merge `io/schema.rs` and `io/mod.rs::yaml_input` into one strict, `serde`-backed `WorkflowSchema` supporting:
   - All structure forms (inline `symbols`/`positions`, row-wise `atoms`, external `file`, `constraints`, `magmoms`, `charges`).
   - All tasks: `single_point`, `optimize`, `md`, `neb`, `autoneb`, `phonon`, `qha`, `globalopt`, `analysis`.
   - **Multi-stage DAG pipelines** (`stages: [...]`), e.g.:
     ```yaml
     stages:
       - id: relax
         task: optimize
         optimizer: { algorithm: lbfgs, fmax: 1e-4, relax_cell: true, preserve_symmetry: true }
       - id: phonons
         task: phonon
         input_from: relax
         phonon: { supercell: [3, 3, 3], nac: auto, rotational_invariance: cls, thermal_conductivity: { mesh: [15, 15, 15] } }
     ```
   - First-class `execution: { mode: local | dry_run | slurm | slurm_array, use_cache: true, slurm: { ... } }` wired into every workflow.
2. **Consolidate CLI Binaries:** Make `fastatoms` (`clap`) the single canonical binary with subcommands `info`, `convert`, `validate`, `run`, `resume`, `slurm`, `interpolate`, `symmetry`, `phonon`, `viz`. Convert legacy `fastatoms-run` and `fastatoms-interpolate` into thin compatibility shims delegating directly to the same library functions so behavior can never diverge again.

---

## 4. Algorithmic Improvements Across the Codebase

### 4.1 Core Geometry & Neighbor Lists

1. **Exact Minimum-Image Search for Arbitrarily Skewed Triclinic Cells (`core/mod.rs:982-1034`)**  
   - *Problem:* Searching `[-1, 1]^3` around `round(s)` fails whenever the cell has acute/obtuse shear angles (common in NPT MD and non-reduced cells).
   - *Upgrade:* Precompute the **Niggli/LLL unimodular reduction matrix** $U \in GL(3, \mathbb{Z})$ inside `Cell` whenever the lattice matrix changes (`cell_reduced = U * cell`). In the reduced basis, the Voronoi/Wigner-Seitz bounding box is guaranteed small (typically `[-1, 1]^3` or exact perpendicular-height bound $\lceil R_{\max} / h_k \rceil$), and exact integer shift maps back via $U^{-1}$. Add overflow-safe fractional reduction (`s - s.floor()`).
2. **High-Throughput `NeighborList` & Bug-Free `NeighborListCache` (`core/neighbor_list.rs`)**
   - Fix `NeighborListCache` to validate *all* `NeighborListOptions`, compute minimum-image atomic displacements against the reference snapshot (so `atoms.wrap()` never causes spurious rebuilds), support `per_atom_cutoffs` skin caching (using `max_i r_i + skin`), and recompute `vectors`/`distances` in $O(N_{\text{pairs}})$ on cache hit when requested.
   - Eliminate the sequential 2×-memory `ChunkBuffer` merge by using a two-pass or lock-free parallel prefix sum over per-cell pair counts, and parallelize bin counting using thread-local histograms.
   - Enable true **SIMD auto-vectorization**: Instead of gathering random `px[j]` inside scalar pair loops, sort atoms by Morton/Z-order cell index during neighbor rebuilds and iterate contiguous cell-pair blocks (or pack per-atom neighbor slices into padded 4/8-wide lanes), unlocking AVX2/NEON vectorization in LJ, Ewald real-space, and classical force fields.

### 4.2 Molecular Dynamics & Enhanced Sampling

| Component | Current Implementation | Recommended Algorithmic Upgrade |
| --- | --- | --- |
| **NVT Deterministic** | Single-step ($n_c=1, n_{ys}=1$) NHC; broken real-time `NoseThermostat` ($g=N_f+1$). | **Yoshida–Suzuki ($n_{ys}=3$ or $5$) multi-timestep NHC** (`Q_0 = N_f Q_{j\ge 1}`), plus **CSVR (Canonical Sampling through Velocity Rescaling, Bussi–Donadio–Parrinello 2007)** — exact canonical ensemble, zero thermostat ringing, 1-line analytical conserved-energy drift diagnostic. Remove or fix `NoseThermostat` to $g=N_f$ with $\eta = \ln s$. |
| **NVT Stochastic** | OBABO Langevin (`md/thermostat.rs:451`), incompatible with SHAKE/RATTLE. | **BAOAB Langevin** (Leimkuhler & Matthews 2013): 1 RNG draw/step instead of 2, exact configurational sampling up to $O(\Delta t^2)$ even at large $\gamma\Delta t$. For rigid constraints, implement **g-BAOAB** (projecting both drift and Ornstein–Uhlenbeck noise via RATTLE so temperature is never cooled). |
| **NPT Barostat** | Asymmetric 1st-order Euler Parrinello–Rahman; missing MTK $(1+1/N_f)$, no barostat thermostat, 2× force calls/step. | **Symmetric Martyna–Tuckerman–Klein (MTK) NPT** (Tuckerman et al. 2006) using exact $3\times 3$ matrix exponential $\exp(\pm \mathbf{v}_g \Delta t/2)$ (via Padé/eigendecomposition) split symmetrically around Velocity Verlet (1 force call/step!), coupled barostat NHC chain, $(1+1/N_f)$ Jacobian correction, and **holonomic constraint virial** (or molecular-COM barostatting). Add **C-rescale stochastic cell rescaling** (Bernetti & Bussi 2020) as a rock-solid, ringing-free alternative to Berendsen. |
| **Rigid Water Constraints** | Iterative SHAKE/RATTLE (`md/constraints.rs`), broken on mixed PBC, ignores `FixAtoms`. | Fix per-axis PBC masking and add **analytic SETTLE** (Miyamoto & Kollman 1992) for 3-site rigid water molecules — exact to machine precision in $O(1)$ operations with zero iteration overhead (~5–10× faster than SHAKE/RATTLE). Add angular-momentum removal for non-periodic clusters (`pbc=[F,F,F]`). |
| **PIMD (`md/enhanced.rs`)** | Broken $\omega_P$ vs force scaling; stale forces on 2nd kick; $O(P^2)$ naive DFT; no thermostat. | Fix force scaling ($\mathbf{F}_k / P$ or $T_P = P T$ consistently), split into genuine B-O-B / OBABO with **PILE-L / PILE-G** normal-mode Langevin thermostat (Ceriotti et al. 2010), precompute orthogonal DFT matrix (or `rustfft` for $O(P\log P)$), add **centroid virial kinetic energy estimator** ($O(1)$ variance vs primitive $O(P)$), and wire into `BatchCalculator`. |
| **Free Energy (`md/enhanced.rs`)** | Linear-space `wham_1d` (overflows); unbound Metadynamics/Umbrella. | Rewrite `wham_1d` in **log-sum-exp** form with convergence diagnostics and bootstrap error bars; add **MBAR** (Shirts & Chodera 2008), **2D/N-D Well-Tempered Metadynamics** with adaptive Gaussians, and **Steered MD / Jarzynski**. |

### 4.3 Classical Force Fields & Electrostatics

1. **Immediate correctness fixes (`forcefield/mod.rs`):**
   - Change SPC/E `self_energy` to `5.22 * units::kJ_per_mol` (line 461).
   - Default `shift = false` when `tail = true` (mutually exclusive modes), implement exact Allen–Tildesley virial tail pressure $P_{\text{tail}} = \frac{16\pi}{3V^2}\sum_{i,j} \epsilon_{ij}\sigma_{ij}^3 \left[\frac{2}{3}(\sigma_{ij}/r_c)^9 - (\sigma_{ij}/r_c)^3\right]$, and precompute the $O(N^2)$ pair sum once in `prepare()` so `compute()` is $O(1)$.
   - Add the **uniform neutralizing background term** $-\frac{\pi k_e}{2\alpha^2 V} Q_{\text{tot}}^2$ (energy & stress) for charged cells, fix `Ewald::estimated_error()` units, and dynamically update `Ewald::prepare()` when cell dimensions change in NPT.
   - Switch to **half neighbor lists (`full: false`) + `NeighborListCache`**, halving memory and neighbor-loop cost immediately.
2. **Algorithmic scaling & model upgrades:**
   - **Smooth Particle Mesh Ewald (SPME):** Replace $O(N \cdot N_k)$ direct reciprocal summation with $O(N \log N)$ cardinal B-spline charge spreading + 3D FFT (`rustfft`) + analytical virial stress. This is essential for scaling classical MD beyond ~1,000 atoms.
   - **2D / Slab Electrostatics:** Add the **Yeh–Berkowitz (1999) EW3DC dipole correction** for `pbc = [true, true, false]` slabs so aqueous interfaces work out of the box.
   - **General Molecular Mechanics:** Add harmonic/Morse bonds, harmonic/Urey-Bradley angles, periodic/Ryckaert–Bellemans dihedrals, 1-4 scaling factors, geometric mixing rules (OPLS), and **4-site virtual sites (TIP4P/2005, OPC)** — making `ForcefieldCalculator` genuinely general beyond rigid 3-site water.

### 4.4 Local & Global Geometry Optimization

1. **6-DOF Exponential Cell Filter (`ExpCellFilter` / `FrechetCellFilter`)**:  
   Replace the 9-DOF general deformation $S = h_0^{-1}h$ in `CellVariables` with symmetric logarithmic strain $S = \exp(E)$ ($E = E^T$, 6 DOFs), exact Fréchet derivative of the matrix exponential (as in ASE's `FrechetCellFilter`), guaranteed $\det(S) = e^{\text{Tr}(E)} > 0$ (no cell inversion!), no 3 rotational zero modes, and $V^{1/3}$-based preconditioning instead of `cell_factor = N` so large supercells aren't throttled. Add optional periodic **Niggli reduction** during large-strain relaxations.
2. **Preconditioned L-BFGS (Packwood et al. 2016)**:  
   Use an exponentially-decaying connectivity/pair preconditioner $P$ (or Lindh model Hessian for molecules) in the two-loop L-BFGS recursion (`z = P^{-1} q`). On slabs, interfaces, and large supercells, this routinely reduces DFT/MLIP force evaluations by **2–5×**.
3. **FIRE 2.0 (Guénolé et al. 2020)**:  
   Fix the step-1 `power == 0` `dt`-halving bug (`algorithms.rs:614`), add half-step uphill rollback (`x -= 0.5 * dt * v`), `dt_min` floor, `N_neg_max` safeguard, semi-implicit Euler integration, and unified velocity/displacement scaling under `max_step`.
4. **Strict Line Search & Packed Memory:** Never set `result.ok = true` in `line_search.rs` when Armijo/Wolfe conditions fail (return an explicit `PartialDescent` status so CG/BFGS know to reset curvature). Switch `SymmetricMatrix` to packed storage or delegate dense linear algebra to `nalgebra`.
5. **Global Optimization Expansion (`globalopt/`):**
   - Fix `closest_pair()` and `Move::Twist` for PBC, use isotropic Gaussian unit vectors on $S^2$, respect `FixAtoms` in `Move::Exchange`, forward full `OptimizerParameters` (including `relax_cell`), and add confining walls for clusters.
   - Add **Minima Hopping** (Goedecker 2004 — directly reusing `md::Dynamics` for soft-mode MD escapes), a **`rayon`-parallel Evolutionary / Genetic Algorithm (GA)** with cut-and-splice mating, and **symmetry/fingerprint basin deduplication** (SOAP/RDF + space-group matching) so equivalent minima are never re-relaxed.

### 4.5 Reaction Paths (NEB, SS-NEB, AutoNEB, Saddle Refinement)

1. **Core NEB Fixes & Speedups:**
   - Fix flat-energy zero tangent (`neb/mod.rs:423`) with fallback to `forward + backward`.
   - Evaluate movable images `1..N-1` in parallel via `BatchCalculator`, caching fixed endpoints once (40% immediate speedup on 5-image bands; up to $N_{\text{img}}\times$ wall-time speedup on DFT/MLIP).
   - Apply `fixed_atoms` *before* computing tangents and parallel projections.
   - Fix `AutoNEB` to honor `minimum_image` in `distance_between`/`blend`, add a hard cycle cap / hysteresis when `prune = true` to prevent infinite loops, and normalize pruning error by `max(|forward|, |reverse|)`.
2. **Next-Generation Transition-State Algorithms:**
   - **Solid-State NEB (SS-NEB, Sheppard et al. 2012):** Couple atomic positions and cell strain into a generalized $3N+9$ (or $3N+6$) tangent and spring metric for solid-solid phase transitions (e.g., zincblende $\leftrightarrow$ rocksalt, diamond $\leftrightarrow$ $\beta$-Sn).
   - **Geodesic Interpolation & Preconditioned NEB:** Add Zhu et al. (2019) geodesic path interpolation (superior to IDPP for complex organic/surface reactions) and **ODE-NEB / L-BFGS-NEB with Makri–Ortner preconditioning**.
   - **Single-Ended Saddle Refinement (Dimer / Lanczos):** Add the Henkelman–Jónsson **Improved Dimer Method** to refine a CI-NEB peak to tight $f_{\max} < 10^{-3}\text{ eV/Å}$ at $1/N_{\text{img}}$ the cost per step, or find escape saddles without knowing the final state.
   - **Exact Cubic-Hermite Barrier Profile:** Fit piecewise cubic Hermite splines using both image energies $E_i$ and tangent-projected forces $-\mathbf{F}_i \cdot \hat{\tau}_i$ for accurate barrier height and transition-state reaction coordinate extraction.

### 4.6 Harmonic, Anharmonic & QHA Phonons

1. **P0 Physics & Math Corrections:**
   - Fix `velocity.rs:186` (`TAU * conv2 / f_sum`) and replace the vacuous Ar test with a validated finite-difference test (`cutoff > a`) verifying analytical vs numerical $\partial\omega/\partial k$ to `< 1e-7`.
   - Fix `bte.rs:314-316` (`PI * HBAR_SI / (16.0 * nq)` and `THZ_TO_RAD_S.powi(4)`) and add an end-to-end silicon/argon $\kappa_L(300\text{ K})$ integration test against reference Phono3py values!
   - Fix reciprocal IBZ rotation to $W^{-1}\mathbf{q}$ (using unit-cell symmetry, rejecting off-grid rotations) in both `phonons.rs` and `bte.rs`.
   - Fix `rotational.rs:124-138` (`lat` double counting, weighted $\sum_w w R_{w,\gamma} R_{w,\delta}$ Huang tensor, crystal-transpose symmetry for compact FC2).
   - Fix `nac.rs`/`phonons.rs`: implement **Gonze–Lee (1997) Ewald dipole-dipole subtraction/addition** (and exact Wang $1/N_{\text{sc}}$ interpolation), multiply `q_cart` by $2\pi$ in 2D NAC, infer $\hat{\mathbf{q}} \to 0$ direction from adjacent band-path segments at $\Gamma$, and include $\partial D^{\text{NA}}/\partial \mathbf{k}$ in `dynamical_matrix_gradient`.
   - Fix `bte.rs:334-356` 3-phonon tetrahedron integration (shift `q2` by `-1`, decompose microcell into all 6 tetrahedra with Blöchl weights), use Wigner-Seitz minimum-image vectors in `three_phonon_vertex`, and fix the missing $\pi$ in `tamura_isotope_rate`.
2. **High-Impact Algorithmic Upgrades:**
   - **Native Complex Hermitian Eigensolver (`phonon/eigen.rs`):** Replace the $2N \times 2N$ real embedding ($8\times$ flop overhead + degenerate-block clobbering bug) with native complex Householder tridiagonalization + implicit symmetric QR (or `faer` / optional LAPACK `zheevd`). This speeds up dense BTE q-meshes and large supercells by **4–8×** while eliminating near-degenerate acoustic-mode clobbering.
   - **Gauge-Consistent Wigner Velocity Operator:** Implement the **D-type** (atomic-position phase $e^{i\mathbf{k}\cdot(\mathbf{R}_l + \mathbf{r}_b - \mathbf{r}_a)}$) velocity operator and degenerate-subspace diagonalization of $\partial D/\partial k_\gamma$ (Simoncelli et al. 2022, PRX 12, 041011) so off-diagonal coherence thermal conductivity $\kappa_c$ is strictly gauge-invariant.
   - **Fast Anharmonic BTE Engine:**
     - **Symmetry-reduced FC3 pair displacements** (10–50× fewer DFT/MLIP evaluations!) + eliminate `(a,j,\alpha,\beta)`/`(a,j,\beta,\alpha)` and equilibrium force duplicates + full translational-permutation symmetrization coupled with ASR via constrained least squares.
     - **Little-group / star-of-$\mathbf{q}$ q-triplet reduction** (up to 48× fewer triplets per IBZ q-point!).
     - **Pre-contracted 3-phonon vertex:** Separate Fourier phase factors and eigenvector contractions into a two-stage tensor contraction instead of looping over all `fc3.blocks` inside the `(b, b1, b2)` innermost loop (10–30× faster inner loop).
     - **Exact Iterative / Conjugate-Gradient LBTE Solver:** Wire `SparseFC3` directly to an exact linearized BTE solver (using damped/CG iteration so Normal-dominated materials like graphene/diamond never diverge) and expose it to Python.
   - **Fast Tetrahedron DOS (`phonon/dos.rs`):** Invert loop order (iterate over tetrahedra once, binary-search frequency bins in `[v[0], v[3]]`) for a **10–50× speedup**, and add Blöchl curvature corrections + tetrahedron PDOS.
   - **QHA Mode Tracking (`qha/mod.rs`):** Match phonon branches across volumes using maximum eigenvector overlap $|\langle \mathbf{e}_{\mathbf{q}\nu}(V_1) | \mathbf{e}_{\mathbf{q}\nu'}(V_2)\rangle|$ (Hungarian/greedy assignment) or analytical $\gamma_{\mathbf{q}\nu} = -\frac{V}{2\omega^2}\mathbf{e}^\dagger \frac{\partial D}{\partial V}\mathbf{e}$ so band crossings never corrupt mode Grüneisen parameters. Fix `Murnaghan` $B_0' \to 1$ singularity.

### 4.7 Electronic Structure & Trajectory Analysis

- **Electronic Structure (`electronic/`):**
  - Tabulate all **14 Bravais lattices** (adding `BCT1/2`, `ORCF1/2/3`, `ORCI`, `ORCC`, `MCL`, `MCLC1-5`, `TRI1a/b`, `TRI2a/b`) with canonical SeeK-path cell transformation so `gamma = 60°` hexagonal and non-standard primitive cells always receive exact k-points.
  - Fix `BandStructure::band_gap()` for **Dirac/Weyl zero-gap semimetals**, add per-spin gaps and half-metal reporting, prevent spin-flip mixing in `direct_gap`, and support SOC/non-collinear spin degeneracy (`degeneracy = 1`).
  - Add DFT eigenvalue/PROCAR/EIGENVAL/xml parsers to `VASP`, `QE`, and `SIESTA` so `BandStructure.from_calculator()` works end-to-end.
  - Upgrade `electronic/transport.rs` with **BoltzTraP2-style star-function Fourier interpolation** to compute exact band velocities $\mathbf{v}_{n\mathbf{k}} = \frac{1}{\hbar}\nabla_{\mathbf{k}}\varepsilon_{n\mathbf{k}}$ and full $3\times 3$ Onsager transport tensors ($\sigma_{\alpha\beta}, S_{\alpha\beta}, \kappa_{e,\alpha\beta}$) directly from `BandStructure`.
- **Trajectory Analysis (`analysis/`):**
  - Fix `structure_factor_reciprocal` wavevector bounds (`qmax * |a_i| / 2π`), `rdf` self-pair overlap & NPT density averaging, `surface_tension` perpendicular height `cell.heights()[normal]`.
  - Upgrade `powder_xrd` with tabulated **Cromer–Mann X-ray form factors** $f_j(s)$, Debye–Waller factors, and Pseudo-Voigt peak broadening; upgrade `steinhardt_ql` to use `NeighborList` ($O(N)$) and add Lechner–Dellago $\bar{q}_l$, global $Q_l$, and Wigner-3j $w_l$.
  - Add missing MD analysis essentials: **MSD & self-diffusion** (with PBC unwrapping), **VACF & Vibrational DOS (VDOS)** via FFT, **Lindemann melting index**, **Common Neighbor Analysis (CNA / a-CNA)**, **Polyhedral Template Matching (PTM)**, **Bond-Angle Distribution (ADF)**, and **Flyvbjerg–Petersen block averaging** for error bars.

---

## 5. Leveraging Crystal & Molecular Symmetries for Quality and Performance

FastAtoms' decision to implement symmetry detection in pure Rust (without C `spglib`) is a huge strategic asset — it gives direct, zero-FFI access to symmetry operations inside every inner loop of the codebase. However, the current engine has foundational bugs and is underutilized outside harmonic FC2 reduction.

### 5.1 Fixing & Elevating the Core Symmetry Engine

Before building new consumers on top of `symmetry/`, six foundational upgrades are required:

1. **Niggli-First Lattice Search (`symmetry/mod.rs` & `phonon/symmetry.rs`):** Always run a complete, bug-fixed **Krivy–Gruber Niggli reduction** (including Type II sign normalization when a dot product is zero and all special tie-breaker equalities) *before* enumerating integer matrices $W$ in `lattice_point_group`. Use per-row bounds based on each basis vector's length `lengths[i]` instead of `max(a,b,c)` and remove the hardcoded `bound > 12` abort — eliminating crashes on 2D slabs and elongated supercells.
2. **Expand Centred Cosets & Fix Enantiomorphic Handedness:**
   - In `spacegroup::analyse`, expand primitive operations by `centring_vectors(centring)` so all 5 double-glide space groups (`Aem2`, `Aea2`, `Cmce`, `Cmme`, `Ccce`) and all centred glide/screw combinations are mathematically exact.
   - Check rotation handedness ($\mathbf{u} \cdot (\mathbf{v} \times R\mathbf{v})$) in `screw_index` so all 11 enantiomorphic pairs ($P4_1/P4_3$, $P3_1/P3_2$, $P6_1/P6_5$, $P6_2/P6_4$, etc.) are distinguished cleanly.
   - Support both obverse and reverse rhombohedral settings and enforce right-handed HNF pivots (`det > 0`).
3. **Hall-Symbol / International Tables Canonicalization:**
   - Replace exact Hermann–Mauguin string matching with **Hall-symbol generation & ITA standard-setting tables** (all 530 settings of the 230 space groups — compact ~15 KB static table in Rust!).
   - This immediately resolves non-standard orthorhombic/monoclinic settings (`Pbnm` → `Pnma`, `P2_1/n` → `P2_1/c`), fixes `Schoenflies` orientation numbering, computes the exact **origin shift** to ITA standard origin, and assigns **authentic International Tables Wyckoff letters** (instead of fabricated `'a','b','c'...`).
4. **Group-Closure, Bijectivity & Tolerance Refinement:**
   - Enforce exact bijectivity of `atom_map` and closure of the finite group $G$ under composition; fix dimensional consistency of `metric_tolerance` ($\text{Å}^2$).
   - Implement **adaptive tolerance bracketing** (like `spglib`), automatically tightening/loosening within a safe window if a noisy structure violates group closure, and reporting the symmetry-breaking residual $\Delta_{\max}$.
   - Respect `pbc`! Support **Layer groups (80)** for 2D slabs (`pbc = [T, T, F]`) and **Rod groups (75)** for 1D nanotubes/nanowires (`pbc = [F, F, T]`).
5. **Performance:** Cache `find_symmetry` inside `spacegroup::analyse` (eliminating 3 redundant calls), replace the $O(N^2)$ `already_there` scan in `standardize::rebuild` with $O(N)$ spatial hashing, and use per-axis grid bins in `PositionIndex` so anisotropic cells stay $O(N)$ instead of degrading to $O(N^3)$.

### 5.2 Adding Molecular (Non-Crystallographic) Point Groups

Currently, `symmetry::pointgroup` only handles the 32 crystallographic point groups and fails on any finite molecule or nanoparticle with 5-fold, 7-fold, icosahedral, or linear symmetry (`C5v`, `D5h`, `D5d`, `Ih` for C₆₀ and Pt₅₅ icosahedra — which `build::icosahedron` already constructs! — `C_inf_v`, `D_inf_h`).

**Recommended Pure-Rust Algorithm (`symmetry::molecular`):**
1. Shift molecule to its mass-weighted (or unit-mass) center of mass and diagonalize the $3\times 3$ **inertia tensor** $I_{\alpha\beta} = \sum_i m_i (r_i^2 \delta_{\alpha\beta} - r_{i\alpha} r_{i\beta})$ with eigenvalues $I_a \le I_b \le I_c$.
2. **Branch by Rotor Class:**
   - **Linear ($I_a \approx 0, I_b = I_c$):** Test inversion through COM → `$D_{\infty h}$` vs `$C_{\infty v}$`.
   - **Spherical Top ($I_a = I_b = I_c$):** Identify candidate $C_5$, $C_4$, $C_3$, $C_2$ axes from shells of equivalent-distance atoms (via pair midpoints, face normals of minimal-radius atom shell) → classify `$I_h$`, `$I$`, `$O_h$`, `$O$`, `$T_d$`, `$T_h$`, `$T$`.
   - **Symmetric Top (two equal moments):** The unique principal axis is the principal rotation axis $C_n$ (find maximal $n$ by angular spacing of atoms in shells around that axis; supports arbitrary $n = 3, 4, 5, 6, 7, 8, \dots$). Test perpendicular $C_2'$ axes, $\sigma_h$, $\sigma_v$, and improper $S_{2n}$ → classify `$C_n, C_{nv}, C_{nh}, D_n, D_{nd}, D_{nh}, S_{2n}$`.
   - **Asymmetric Top ($I_a < I_b < I_c$):** Only the 3 principal axes can host $C_2$ rotations and only the 3 principal planes can be mirrors → classify `$D_{2h}, D_2, C_{2v}, C_{2h}, C_2, C_s, C_i, C_1$`.
3. **Verify & Close Group:** Verify every candidate orthogonal matrix $R \in O(3)$ via an $O(N)$ spatial hash (respecting species + optional isotopic mass/charge/spin), generate full group elements and character table / irreducible representations.
4. **Molecular Symmetrization & Continuous Symmetry Measure (CSM):** Project slightly noisy coordinates onto exact group orbits: $\mathbf{r}_i^{\text{sym}} = \frac{1}{|G|}\sum_{g \in G} R_g^{-1} \mathbf{r}_{g(i)}$ and return the RMSD symmetrization measure — invaluable for cleaning DFT/MLIP geometries and classifying molecular vibrations (IR/Raman selection rules!).

### 5.3 Module-by-Module Symmetry Acceleration & Quality Gains

| Target Module | Symmetry Mechanism | Concrete Quality & Performance Gain |
| --- | --- | --- |
| **Optimization (`FixSymmetry` & Wyckoff DOFs)** | Project forces $\mathbf{F}_i^{\text{sym}} = \frac{1}{|G|}\sum_{g} R_g \mathbf{F}_{g^{-1}(i)}$ and stress $\sigma^{\text{sym}} = \frac{1}{|G|}\sum_g R_g \sigma R_g^T$; optionally optimize only free Wyckoff parameters $(x,y,z)$ + Bravais lattice parameters. | Prevents numerical noise (DFT grid/MLIP jitter) from breaking crystal or molecular symmetry; reduces dimensionality by 5–50× (e.g., cubic perovskite relaxes in 1 DOF instead of 18!). |
| **Harmonic & Anharmonic Phonons** | Supercell symmetry for FC2 & **FC3 pair displacements**; **little-group q-triplet** reduction; full crystal-space-group tensor projection for FC2/FC3; character-table **irrep labeling** of modes. | **10–50× fewer DFT/MLIP force evaluations** for FC3; **up to 48× faster** BTE scattering loops; strictly symmetric force constants; automatic IR/Raman activity tagging and band-crossing connectivity. |
| **Electronic Structure** | General **IBZ k-point mesh generator** (using corrected $W^{-1}\mathbf{q}$); exact SeeK-path canonicalization; symmetry-adapted DOS/band unfolding. | Cuts DFT/transport k-mesh cost by up to **48×** (cubic) and eliminates basis-setting errors on all 14 Bravais lattices. |
| **Adsorption (`adsorption/`)** | Replace $O(N_{\text{sites}} N \log N)$ distance fingerprinting with **layer/point-group site orbit reduction** (`symmetry::molecular` for nanoparticles like Pt₅₅ `Ih` / cuboctahedra `Oh`; 2D layer groups for slabs). | Exact, grid-artifact-free unique site identification, chiral site discrimination, and 10–100× faster site deduplication on large nanoparticles/slabs. |
| **NEB & Transition States** | Symmetry-preserving band constraint (project forces onto the common subgroup $G_{\text{init}} \cap G_{\text{final}}$ or mirror/inversion symmetry of the reaction coordinate) + endpoint alignment via symmetry operations & Kabsch. | Eliminates redundant symmetry-equivalent pathway searches and keeps symmetric transition states exact. |
| **Molecular Dynamics** | Crystal-system-constrained barostats (cubic/tetragonal/hexagonal cell parameter locking) + molecular point-group symmetry numbers $\sigma$ for rotational entropy in thermochemistry. | Prevents spurious shear drift in crystalline NPT simulations and enables accurate molecular free energies. |
| **Global Optimization** | Wyckoff-driven random crystal generation (`build::random_crystal(spacegroup, composition)`) + space-group/Wyckoff fingerprint deduplication. | Dramatically shrinks crystal-structure-prediction search space (the core strategy behind PyXtal/USPEX/AIRSS). |
| **Wulff & Builders (`build/`)** | Replace hardcoded cubic $O_h$ `equivalent_directions` in `build::wulff` with the crystal's actual **holohedry point group** from `symmetry::pointgroup`. | Makes `build::wulff` exact for HCP, hexagonal, tetragonal, orthorhombic, monoclinic, and rhombohedral crystals! |

---

## 6. Magnetic Space Groups & Spin Space Groups for Magnetic Materials

Currently, FastAtoms has **zero support for magnetic moments or magnetic symmetries**: `Atoms` has no spin field, `from_ase()` silently discards `initial_magmoms`, `make_supercell()`/`repeat()` drop extra arrays, and `find_symmetry()` unconditionally collapses spin-up and spin-down atoms of the same element into identical orbits while `compute_ibz_mesh()` unconditionally assumes time-reversal symmetry $\omega(\mathbf{q}) = \omega(-\mathbf{q})$. For magnetic materials (ferromagnets, antiferromagnets, ferrimagnets, altermagnets, multiferroics, skyrmions, spin-orbit-coupled topological magnets), this produces silently wrong physics.

### 6.1 First-Class Spin & Magnetic Moment Data Model

Add native magnetic state to `Atoms` (`core/atoms.rs`) and `Results` (`calculators/mod.rs`):

```rust
#[derive(Clone, Debug, PartialEq)]
pub enum MagneticMoments {
    None,
    Collinear(Vec<f64>),         // scalar m_z per atom [μ_B]
    NonCollinear(Vec<Vec3>),     // 3D axial vector (m_x, m_y, m_z) per atom [μ_B]
}
```
- **Axial-vector transformation law:** Under any spatial transformation $R \in O(3)$ (including `Atoms::rotate_around`, cell standardization, supercell transformations), non-collinear moments MUST transform as **axial vectors (pseudovectors)**:
  $$\mathbf{m}' = \det(R)\, R\, \mathbf{m}$$
  (Notice the $\det(R)$ factor: spatial inversion $-I$ leaves $\mathbf{m}$ unchanged, whereas a mirror reflection reverses components parallel to the mirror plane and preserves the normal component!)
- **End-to-end propagation:** Preserve `magmoms` across `subset`, `remove`, `extend`, `repeat`, `make_supercell`, `niggli_reduce`, `primitive_cell`, `conventional_cell`, `to_ase`/`from_ase`, `extxyz` (`magmom` / `magmoms` columns), **`mCIF`** (`_atom_site_moment.crystalaxis_x/y/z`, `_space_group_symop_magn_operation.xyz`), and DFT/MLIP calculators:
  - **VASP:** Read/write `MAGMOM` (both collinear $N$ floats and non-collinear $3N$ floats with `LNONCOLLINEAR = .TRUE.`, `LSORBIT`, `SAXIS`), parse per-atom final magnetizations from `OUTCAR` (`magnetization (x/y/z)`).
  - **Quantum ESPRESSO:** `nspin = 2` / `noncolin = .true.` / `lspinorb = .true.`, `starting_magnetization`, `angle1`/`angle2`, parse atomic magnetic moments from `pw.out` / `data-file-schema.xml`.
  - **SIESTA:** `Spin polarized | non-collinear | spin-orbit`, `DM.InitSpin`.
  - **MLIPs:** Pass `initial_magmoms` / `magmoms` over the worker protocol for spin-aware MLIPs (e.g., CHGNet, magnetic MACE/SevenNet).

### 6.2 Relativistic Magnetic Space Groups (1,651 Shubnikov Groups)

With spin-orbit coupling (SOC), spin rotations are locked to lattice rotations, and magnetic symmetry is described by the **1,651 Magnetic Space Groups (MSGs)** (and **122 Magnetic Point Groups**).

#### Mathematical Formalism
Each magnetic symmetry operation is a triple $g = \{R \mid \mathbf{t} \mid \theta\}$ where $R \in O(3)$ (integer $W$ in fractional coordinates), $\mathbf{t} \in [0, 1)^3$, and $\theta \in \{+1, -1\}$ indicates absence ($+1$) or presence ($-1$, primed operation $1'$) of **time-reversal $\mathcal{T}$**. Its action on atom $i$ at $(\mathbf{r}_i, \mathbf{m}_i)$ is:
$$\mathbf{r}_i' = R\mathbf{r}_i + \mathbf{t} \pmod{1}, \qquad \mathbf{m}_i' = \theta \det(R)\, R\, \mathbf{m}_i$$
For collinear spins along the quantization axis, this simplifies to $m_i' = \theta\, m_i$ (ignoring SOC orientation) or $\theta \det(R) R_{zz} m_i$ (with SOC, where the easy axis fixes the magnetic point group!).

Every MSG falls into one of **four Belov–Neronova–Smirnova (BNS) types**:
- **Type I (230 colorless / Fedorov):** $M = G$ (no $\theta = -1$ operations; e.g., ferromagnets with no $\mathcal{T}$-coupled reflections/rotations).
- **Type II (230 grey / paramagnetic):** $M = G + 1' G$ ($\{I \mid \mathbf{0} \mid -1\} \in M$; all $\mathbf{m}_i = \mathbf{0}$).
- **Type III (674 *translationengleiche* black-and-white):** $M = H + g_0' H$ where $[G:H] = 2$ and $H$ has the same translation lattice as $G$ (e.g., $q=0$ antiferromagnets, ferromagnets where $2'$ flips spin back, **altermagnets** like $\text{RuO}_2$, $\text{MnTe}$, $\text{CrSb}$!).
- **Type IV (517 *klassengleiche* black-and-white):** $M = H + \{I \mid \mathbf{\tau} \mid -1\} H$ containing a pure **anti-translation** $\mathbf{\tau}$ that reverses all spins (e.g., Néel antiferromagnets like MnO, NiO, $\text{MnF}_2$-supercells).

#### Pure-Rust Implementation Algorithm (`symmetry::magnetic`)
1. **Structural Parent Search:** Compute the non-magnetic structural operations $G_0 = \{(W, \mathbf{t})\}$ (using the **magnetic cell**, *without* collapsing anti-translations into a smaller non-magnetic primitive cell!).
2. **Magnetic Filtering:** For each $(W, \mathbf{t}) \in G_0$ with atom permutation $\pi$ and Cartesian rotation $R = A^{-1} W A$:
   - Test **unprimed ($\theta = +1$):** $\|\det(R) R \mathbf{m}_i - \mathbf{m}_{\pi(i)}\| < \epsilon_m\;\forall i$.
   - Test **primed ($\theta = -1$):** $\|-\det(R) R \mathbf{m}_i - \mathbf{m}_{\pi(i)}\| < \epsilon_m\;\forall i$.
   - (For collinear spins without SOC, allow optional `collinear_mode` testing $m_{\pi(i)} = \pm m_i$.)
3. **Group Structure & Type Classification:**
   - Separate unitary subgroup $H = \{g \in M : \theta = +1\}$ and anti-unitary coset $A = \{g \in M : \theta = -1\}$.
   - If $A = \emptyset \implies$ **Type I**; if $\{I|\mathbf{0}|-1\} \in A \implies$ **Type II**; if $\exists \{I|\mathbf{\tau}|-1\} \in A$ with $\mathbf{\tau} \not\equiv \mathbf{0} \implies$ **Type IV**; else **Type III**.
4. **Canonical BNS / OG Lookup & Magnetic Wyckoff Orbits:**
   - Identify the unitary space group $H$ and parent family group $G = H \cup A_{\text{spatial}}$ using the ITA/Hall engine (§5.1), match the coset/anti-translation against a compact static BNS/OG table (~1,651 entries, < 80 KB embedded in Rust), and compute **magnetic Wyckoff positions** with site-symmetry-constrained moment directions (identifying which components $(m_x, m_y, m_z)$ are symmetry-allowed vs. forbidden!).

### 6.3 Spin Space Groups (SSGs) for Weak-SOC & Altermagnets

In materials with weak spin-orbit coupling (e.g., $3d$ transition-metal oxides, $\text{MnTe}$, $\text{CrSb}$, organic magnets, coplanar/helical magnets), spin rotations decouple from lattice rotations. Relativistic MSGs miss huge symmetries here — for example, a collinear altermagnet has exact spin-rotation symmetry $C_\infty$ around the Néel axis plus $[C_{2\perp} \| \mathcal{T}]$ spin-space operations.

**Spin Space Group Formalism (`symmetry::spin_group`):**
- Operations take the form $\{U \| R \mid \mathbf{t}\}$ where $U \in O(3)$ acts **only** on spins ($\mathbf{m}' = \det(U) U \mathbf{m}$, or $U \in SO(3)$ + $\mathcal{T}$ spin inversion) and $\{R \mid \mathbf{t}\}$ acts **only** on atomic positions.
- **Algorithm:** For each spatial symmetry $\{R \mid \mathbf{t}\} \in G_0$ with permutation $\pi$, solve the **orthogonal Procrustes / Kabsch problem** for the $3\times 3$ spin matrix $U$ minimizing $\sum_i \|U \mathbf{m}_i - \mathbf{m}_{\pi(i)}\|^2$ (separating the spin-only subgroup $G_{\text{SO}}$: $SO(2) \rtimes Z_2$ for collinear, $Z_2$ for coplanar, trivial for non-coplanar).
- **Direct scientific payoff:** Automatically classifies **ferromagnets**, **conventional $\mathcal{P}\mathcal{T}$ / $\mathcal{T}\mathbf{\tau}$-protected antiferromagnets** (spin-degenerate bands everywhere), and **altermagnets** (broken $\mathcal{P}\mathcal{T}$ and $\mathcal{T}\mathbf{\tau}$, spin-split bands in $d$/$g$/$i$-wave momentum patterns with zero net magnetization!).

### 6.4 Spin-Aware Workflows Across FastAtoms

| Workflow | How Magnetic / Spin Groups Improve Quality & Performance |
| --- | --- |
| **Magnetic Phonons & Chiral Phonons** | Uses MSG unitary/anti-unitary operations to build exact symmetry-reduced FC2/FC3 displacement sets for AFM/ferrimagnets (fixing the current bug that collapses spin-up/down atoms!). In reciprocal space, an operation $\{R \mid \mathbf{t} \mid \theta\}$ maps $\mathbf{q} \to \theta R^{-1}\mathbf{q}$ — so $\mathbf{q} \sim -\mathbf{q}$ is applied **only when an anti-unitary operation ($\theta = -1$) or spatial inversion exists**, correctly capturing non-reciprocal $\omega(\mathbf{q}) \neq \omega(-\mathbf{q})$ and chiral phonons in broken-$\mathcal{T}$ magnets! |
| **Magnetic Electronic Structure & Transport** | Generates exact **magnetic IBZ k-meshes** and **magnetic high-symmetry k-paths** (distinguishing inequivalent $\mathbf{k}$ and $-\mathbf{k}$ segments when $\mathcal{T}$ and $\mathcal{P}$ are broken). Applies **Neumann's principle** for $i$-tensors (time-even: $\sigma_{\alpha\beta}^{\text{sym}}$, $\kappa_{\alpha\beta}^{\text{sym}}$) vs. **$c$-tensors (time-odd: anomalous Hall $\sigma_{\alpha\beta}^{\text{AHE}}$, anomalous Nernst, piezomagnetic, magnetoelectric $\alpha_{ij}$)** to predict exactly which tensor components are symmetry-allowed or forced to zero! |
| **Symmetry-Preserving Magnetic Relaxation** | Extends `FixSymmetry` to symmetrize both atomic forces/stresses and magnetic torques/moments under the MSG, preventing accidental magnetic-order collapse during DFT/MLIP geometry optimization. |
| **Spin-Lattice Dynamics & Geodesic NEB (GNEB)** | Future-ready foundation for **coupled Spin-Lattice Dynamics (SLD)** (symplectic Suzuki–Trotter integration of atomic Velocity Verlet + Landau–Lifshitz–Gilbert spin precession $\dot{\mathbf{s}}_i = -\frac{\gamma}{1+\alpha^2}[\mathbf{s}_i \times \mathbf{B}_{\text{eff}} + \alpha \mathbf{s}_i \times (\mathbf{s}_i \times \mathbf{B}_{\text{eff}})]$) and **Geodesic NEB (GNEB)** on the spin manifold $(S^2)^N$ for skyrmion annihilation and domain-wall nucleation barriers. |
| **Magnetic Neutron Diffraction** | Extends `analysis/diffraction.rs` with the magnetic neutron structure factor $\mathbf{F}_M(\mathbf{q}) = \sum_j f_j^{\text{mag}}(q) \left[\mathbf{m}_j - (\hat{\mathbf{q}}\cdot\mathbf{m}_j)\hat{\mathbf{q}}\right] e^{i\mathbf{q}\cdot\mathbf{r}_j}$ to predict magnetic Bragg peaks (including half-integer Type IV AFM reflections!). |

---

## 7. Data Visualization Tools (Vibrational Modes & Beyond)

FastAtoms currently has **zero visualization tooling** — users must manually parse raw NumPy arrays and write ad-hoc matplotlib/VESTA/OVITO scripts to inspect vibrational modes, phonon dispersions, NEB barriers, MD trajectories, or spin textures.

### 7.1 Architecture: Zero-GUI Rust Core + Modular `fastatoms.viz`

Keep the dependency boundary disciplined:
1. **Rust Core (`fastatoms-core/src/viz/` + enhanced `io/`):** Zero GUI/graphics dependencies. Computes all physics-derived visualization data at native Rust speed and serializes to standard scientific formats (`.axsf`, `.extxyz` vector fields, `.cube`, `.vtu`/`.vtp` VTK XML, `.bxsf`, Molden/Jmol, and a lightweight **self-contained JSON scene payload**).
2. **Python Visualization Layer (`python/fastatoms/viz/`):** Optional soft dependencies (`matplotlib` for publication-quality 2D figures, `plotly` for interactive dashboards, and **zero-dependency self-contained HTML5/Three.js** viewers that open in any browser or Jupyter notebook via `_repr_html_()` — no heavy desktop GUI install required!).
3. **CLI Integration (`fastatoms viz`):** One-command export from any workflow output, e.g.:
   ```sh
   fastatoms viz modes phonons.fa_fc2 --qpoint 0.5 0 0 --band 3 --supercell 3 3 3 -o mode.html
   fastatoms viz bands phonons.fa_fc2 --dos --fatband species -o phonon_bands.png
   fastatoms viz neb band.extxyz --spline -o mep.html
   ```

```mermaid
flowchart LR
    CORE["fastatoms-core (Rust)"] -->|"ModeAnimation, FatBands, ADPs, HermiteProfile, SpinField"| DATA["Structured Data / Export"]
    DATA --> FMT["External Tools (.axsf, .extxyz, .vtu, .cube, Molden, CIF U_ij)"]
    DATA --> MPL["fastatoms.viz.plots (Matplotlib / Plotly 2D Publication Figures)"]
    DATA --> WEB["fastatoms.viz.viewer (Self-Contained HTML5 / Three.js 3D Interactive)"]
    WEB --> JUP["Jupyter _repr_html_() & Browser"]
    WEB --> CLI2["fastatoms viz CLI"]
```

### 7.2 Vibrational Mode Visualization Suite

This is one of the highest-value visual capabilities for any phonon/atomistic package. We recommend building a four-part vibrational visualization toolkit directly on top of `phonon/`:

#### 1. Real-Space Displacement Vectors & Animated Mode Trajectories (`phonon::viz` / `phonon::modulation`)
Given a mode $(\mathbf{q}, \nu)$ with mass-weighted complex eigenvector $\mathbf{e}_\kappa(\mathbf{q}, \nu)$ and commensurate supercell lattice vectors $\mathbf{R}_l$, compute the exact real-space displacement field at phase $\phi \in [0, 2\pi)$:
$$\mathbf{u}_{l\kappa}(\phi; \mathbf{q}, \nu) = \frac{A}{\sqrt{m_\kappa}}\,\text{Re}\!\left[\mathbf{e}_\kappa(\mathbf{q}, \nu)\, e^{i(2\pi \mathbf{q}\cdot\mathbf{R}_l - \phi)}\right]$$
Expose in Rust and Python (`ph.mode_animation(q, band, supercell=(3,3,3), frames=32, amplitude=0.3)`):
- **`ModeTrajectory` / `ModeVectors`:** Returns both the instantaneous displacement arrow vectors (`mode_vec`, shape `(N, 3)`) and a looping $N_{\text{frame}}$ animation (`Vec<Atoms>`).
- **Multi-format export:**
  - **Animated XCrySDen (`.axsf`)**: Writes `ANIMSTEPS N` with `PRIMCOORD` + force/displacement arrows (columns 5–7) — immediately viewable in XCrySDen and VESTA.
  - **OVITO-ready Extended XYZ (`.extxyz`)**: Writes multi-frame trajectory with `Properties=species:S:1:pos:R:3:mode_vec:R:3` (once `extxyz.rs` writes arbitrary `extra` arrays by default!).
  - **Jmol / V_SIM / Molden / ASCII**: Standard `.ascii` (V_SIM) and `.molden` `[FREQ]`/`[FR-COORD]`/`[FR-NORM-COORD]` formats for molecular & crystal vibrational viewers.

#### 2. Self-Contained Interactive 3D WebGL Mode Viewer (Inspired by the Phonon Website)
Bundle a tiny, self-contained HTML/Three.js template inside `python/fastatoms/viz/templates/phonon_viewer.html` fed by a compact JSON payload from Rust (`ph.to_phononwebsite_json(...)` — compatible with Henrique Miranda's *Phonon Website* schema!):
- **Left pane:** Interactive phonon dispersion curve $\nu(\mathbf{q})$ + PDOS; **clicking any $(\mathbf{q}, \nu)$ point** immediately animates that vibrational mode in real time!
- **Right pane (3D WebGL):** Supercell atoms colored by element (CPK), bonds, unit-cell wireframe, toggleable 3D displacement arrows, play/pause, amplitude & speed sliders, supercell repeat controls, camera presets (`[100]`, `[010]`, `[001]`), and a badge showing $\nu$ (THz / $\text{cm}^{-1}$ / meV), **irreducible representation (irrep)**, IR/Raman activity, and chirality $\mathbf{L}_{\mathbf{q}\nu}$.
- Works directly in **Jupyter notebooks** via `fa.viz.show_modes(ph)` and as a standalone shareable `.html` file from the CLI (`fastatoms viz modes ... -o viewer.html`).

#### 3. Band-Projected Characters ("Fat Bands") & Chirality Plots
Upgrade `BandStructureResult` (`phonon/phonons.rs:64-72`) to optionally retain eigenvectors and compute projections directly in Rust:
- **Species / Atom-projected fat bands:** $w_\kappa(\mathbf{q}, \nu) = \|\mathbf{e}_\kappa(\mathbf{q}, \nu)\|^2$.
- **Cartesian & Polarization fat bands:** In-plane vs. out-of-plane ($|e_z|^2$, isolating flexural ZA modes in 2D materials like graphene/$\text{MoS}_2$) and longitudinal vs. transverse character ($|\hat{\mathbf{q}} \cdot \mathbf{e}|^2$).
- **Phonon Angular Momentum / Chirality:** $\mathbf{L}_{\mathbf{q}\nu} = \sum_\kappa \hbar\,\text{Im}(\mathbf{e}_\kappa^* \times \mathbf{e}_\kappa)$ colored along band paths (essential for chiral and magnetic topological phonons!).
- **Publication-ready 2D plotting (`fa.viz.plot_phonon_bands(bands, dos=dos, color_by="species")`):** Side-by-side dispersion + aligned PDOS with automatic imaginary-mode highlighting ($\nu < 0$ dashed red), high-symmetry tick labels (`$\Gamma$`, `$K|U$`), and clean `matplotlib` Axes return for user customization.

#### 4. Anisotropic Thermal Ellipsoids (ADPs / Debye–Waller Tensors)
Add `compute_thermal_displacements(mesh, T)` to `phonon/thermal.rs`:
$$U_{\alpha\beta}(\kappa, T) = \frac{\hbar}{2 N_{\mathbf{q}} m_\kappa} \sum_{\mathbf{q}\nu} \frac{1 + 2 n_B(\omega_{\mathbf{q}\nu}, T)}{\omega_{\mathbf{q}\nu}}\, e_{\kappa\alpha}(\mathbf{q}\nu)\, e_{\kappa\beta}^*(\mathbf{q}\nu)$$
Export directly to **CIF `_atom_site_aniso_U_*`** (for VESTA/Mercury ORTEP ellipsoid rendering) and render 50%-probability thermal ellipsoids inside `fastatoms.viz.viewer`.

### 7.3 Visualization Across NEB, MD, Electronic, Magnetic & Symmetry Workflows

| Workflow | Rust Data / Export Layer | `fastatoms.viz` Plots & Interactive Viewers |
| --- | --- | --- |
| **NEB / AutoNEB** | `BandProfile::hermite_spline(samples)` (using tangent forces $-\mathbf{F}\cdot\hat\tau$); `band.to_viewer_json()`. | Smooth MEP curve with forward/reverse barrier annotations + **synchronized 3D structure slider** (dragging along the reaction coordinate updates the 3D atomic structure live!) + force convergence heatmap across images & steps. |
| **MD & Enhanced Sampling** | Streaming stats reader (`LogReader`), `wham_1d`/`MetadynamicsBias` FES grid export, MSD/VACF/VDOS spectra. | Multi-panel thermodynamic dashboard ($T(t), P(t), E_{\text{pot}}, E_{\text{kin}}, \Delta H_{\text{conserved}}$), 1D/2D Free Energy Surface (FES) contour/surface plots, RDF + running coordination shell plots, $S(q)$ comparison, and 3D ring-polymer bead clouds for PIMD. |
| **Electronic & Magnetic** | Spin-resolved bands + PDOS, `.bxsf` Fermi surface export, `.cube` / `XSF DATAGRID_3D` charge/spin density, `.vtu` 3D vector fields. | Spin-up/spin-down & fatband electronic dispersions with highlighted direct/indirect gaps, BoltzTraP transport curves ($\sigma, S, \text{PF}, ZT$ vs $\mu, T$), and **3D magnetic arrow / skyrmion spin-texture viewer** (arrows colored by $m_z$ in Three.js HTML and VTK/ParaView). |
| **Symmetry, Build & Adsorption** | 3D Brillouin zone Voronoi polyhedron vertices/edges + high-symmetry k-path; Wulff facet polygons; unique adsorption site coordinates & types. | Interactive 3D Brillouin zone + k-path wireframe, Wulff crystal habit renderer with Miller-index facet labels, adsorption site overlay color-coded by site type (atop/bridge/hollow/4-fold) and symmetry orbit, and Steinhardt $q_4$–$q_6$ phase-classification scatter plots. |

---

## 8. Prioritized Implementation Roadmap

To maximize scientific reliability first while building toward the full architectural, symmetry, magnetic, and visualization vision, we recommend a **five-phase execution plan**:

### Phase 0 — Immediate Safety & Critical Physics Hotfixes (1–2 Weeks) — ✅ Completed
- [x] **Fix PyO3 zero-copy UAF/UB** (`bind_atoms.rs`, `helpers.rs`): add `BufferPinGuard` pin/borrow tracking blocking reallocation (`BufferError`) while views are live; fix `sync_from` spurious `generation` bumps; fix GIL deadlocks in `bind_phonon.rs` & `bind_neb.rs` and `take_stashed_py_err()` in `bind_md.rs`.
- [x] **Fix S1 Phonon/BTE bugs:** `velocity.rs:186` (`TAU` factor), `bte.rs:314-316` (prefactor & `THZ_TO_RAD_S.powi(4)`), `phonons.rs:811` & `bte.rs:248` ($W\mathbf{q}$ isometric reciprocal rotation + unit-cell symmetry + anisotropic mesh filter), `rotational.rs:124` (double-counted `lat` + exact second moments for Huang conditions), `nac.rs`/`phonons.rs` ($2\pi$ in 2D NAC + Wang $1/N_{\text{sc}}$ 3D NAC + path-inferred $\Gamma$ LO-TO direction), 6-tetrahedra momentum-conserving 3-phonon BTE, Wigner-Seitz 3-phonon vertex, Tamura $\pi^2$ factor, and non-vacuous numerical regression tests (FCC Ar $v_g$ and $\kappa_L(40\text{ K})$).
- [x] **Fix S1 ForceField, Calculator & I/O bugs:** SPC/E `kJ_per_mol` (`forcefield/mod.rs:461`), LJ `shift`/`tail` mutual-exclusion & Allen–Tildesley virial pressure + $O(1)$ cached tail + half neighbor list + Ewald neutralizing background & Kolafa–Perram `estimated_error`, VASP cache-hit `order` persistence (`prepare_parse`) + safe `read_outcar_tail` line/UTF-8 slicing, `RESERVED_KEYS` in VASP/QE/SIESTA, `write_frames`/`append` foreign-format rejection, `lammps` QR lower-triangular rotation, `pdb` `CA` alpha-carbon vs Calcium inference, `xsf` `PRIMVEC` preservation & non-periodic `ATOMS`.
- [x] **Fix Packaging & Metadata bugs:** Align `Cargo.toml` / `pyproject.toml` / `conda/meta.yaml` (`0.2.5`, `Python >= 3.9`, `numpy >= 1.20`); fix `Atoms::remove`/`repeat`/`make_supercell` metadata loss and `from_ase`/`to_ase` `initial_magmoms` round-trip; fix `worker_script_path()` for installed conda/venv packages; fix `NeighborListCache` stale vectors, MIC displacement check, and option validation; fix `Cell` `@property` stubs in `__init__.pyi`; clean stale C++/LibTorch claims from `README.md`.

### Phase 1 — Core Architecture, Schema, CLI & Binding Parity (3–4 Weeks) — ✅ Completed
- [x] Un-invert `phonon/symmetry.rs` → `symmetry/search.rs` and move `supercell.rs` → `core/supercell.rs` (with backward-compatible re-exports in `phonon/`).
- [x] Introduce `PropertySet`, `BatchCalculator` (`ParallelBatchCalculator` + `Calculator::clone_for_directory`), `CoordinateFilter` (`AtomicFilter`, `CellFilter`), `BiasPotential` / `BiasCalculator` (integrating `UmbrellaBias` & `MetadynamicsBias`), and `CheckpointEnvelope` (`save_checkpoint`/`load_checkpoint`/`PhononForceCheckpoint`).
- [x] Refactor `NEB` and `Phonons` to use `BatchCalculator` (enabling `rayon`, isolated per-item DFT subdirectories, cached fixed endpoints, `Phonons::set_force_constants`, flat-plateau NEB tangent fallback, `AutoNEB` cycle guard, and eliminating double DFT SCF calls & redundant central-difference equilibrium calls).
- [x] Unify `WorkflowSchema` (supporting `NebSchema`, `GlobalOptSchema`, row-wise `atoms`, flexible `cell`/`pbc`, and multi-stage `stages:` DAG pipelines) and consolidate CLI execution into `fastatoms-cli/src/lib.rs` with Rust integration tests.
- [x] Close Python binding & `.pyi` stub gaps (`CollectiveVariable`, `UmbrellaBias`, `MetadynamicsBias`, `wham_1d`, `BiasCalculator`, `NacParameters`, `compute_qha`, `fit_eos`, `mode_gruneisen`, `read_force_constants`, `read_force_constants_binary`, `Phonons.set_force_constants`/`set_nac`, `PhononMesh.{qpoints,mesh,unit_cell_size}`, `electronic.compute_electronic_transport`, `analysis.{powder_xrd,steinhardt_ql,kinetic_stress,total_stress,instantaneous_pressure}`, `symmetry.{find_symmetry,lattice_point_group,site_symmetry}`, `ExtxyzReader`/`ExtxyzWriter`, `validate_workflow_yaml`, `SlurmConfig`, `NeighborListCache`) and align workspace version (`0.3.1`).

### Phase 2 — Symmetry Engine Overhaul & Algorithmic Upgrades (4–6 Weeks) — ✅ Completed
- [x] **Symmetry overhaul:** Completed Krivy–Gruber Type II Niggli normalization, positive-pivot HNF, unimodular LLL/Gauss-reduced `lattice_point_group` with per-axis `PositionIndex` bins (fixing 2D slabs with arbitrary `c/a` vacuum), expanded centred cosets (fixing all 5 double-glide space groups like `Cmce` #64), handedness-aware rotation classification (fixing all 11 enantiomorphic pairs like `P4_1`/`P4_3`), non-standard orthorhombic/monoclinic setting canonicalization (`Pbnm -> Pnma`, `P2_1/n -> P2_1/c`), reverse rhombohedral `R` setting canonicalization, orientation-variant Schoenflies lookup, and **Molecular Point Groups** (`symmetry::molecular`, supporting `Ih`, `Oh`, `Td`, `Dnh`, `Dnd`, `Cnv`, `D_inf_h`, `C_inf_v`, `symmetrize_molecule`).
- [x] **Wire symmetry everywhere:** Implemented `FixSymmetryFilter` + `symmetrize_forces`/`symmetrize_stress`, symmetry-reduced `build_fc3_from_calculator_symmetric` & `irreducible_fc3_pairs`, general `generate_ibz_mesh` (with Monkhorst–Pack shift & time-reversal toggle), and crystal-point-group + true-lattice-vector `build::wulff` (supporting HCP/hexagonal/non-cubic Wulff nanoparticles).
- [x] **MD & ForceField upgrades:** Upgraded `ParrinelloRahmanBarostat` with exact scaling-and-squaring $3\times 3$ matrix exponential $\exp(\pm \mathbf{v}_g \Delta t)$ and MTK $(1 + 3/N_f)$ dynamics, added 1-eval/step symmetric NPT splitting in `Dynamics::step` (cutting NPT force evaluations in half across all barostats), added `CsvrThermostat` (Bussi–Donadio–Parrinello 2007) and `CRescaleBarostat` (Bernetti–Bussi 2020), upgraded `NoseHooverThermostat` with 3rd-order Yoshida–Suzuki sub-stepping & `Q_0` chain scaling, fixed `NoseThermostat` (`g = N_f`, overflow-safe `eta = ln(s)`), fixed `Berendsen` radicand & shear stress, fixed per-axis PBC in `Constraints` + added analytic Miyamoto–Kollman **SETTLE** (`settle_positions`/`settle_velocities`), upgraded `RingPolymer` PIMD (`1/P` force scaling, PILE-L thermostat, centroid-virial kinetic energy estimator, split evaluator step), rewrote `wham_1d` with log-sum-exp, and added Yeh–Berkowitz (1999) EW3DC 2D slab dipole correction in `Ewald`.
- [x] **Optimization, NEB, Phonon, Electronic & Analysis upgrades:** Added 6-DOF `ExpCellVariables` (`FrechetCellFilter` with exact Daleckii–Krein Fréchet derivative, `cell_filter="exp"`), upgraded `Fire` to FIRE 2.0 (step-1 fix, `dt_min`, uphill half-step rollback, velocity-synchronized `max_step`), enabled arbitrary $N$-D `Optimizer::minimize()` & error-rollback geometry restoration, added NEB `BandProfile::hermite_spline`/`hermite_saddle` + PBC-aware `AutoNEB`, inverted `compute_dos_tetrahedron` loops (10–50× faster), fixed `Murnaghan` $B_0' \to 1$ singularity, added eigenvector-tracked `compute_mode_gruneisen_tracked`, wired damped iterative `compute_kappa_lbte` (`method="lbte"`), completed all 14 Setyawan–Curtarolo Bravais lattices & spin-conserving / Dirac zero-gap detection in `electronic`, upgraded `steinhardt_ql` to $O(N)$ `build_neighbor_list`, added Cromer–Mann X-ray form factors in `powder_xrd`, fixed oblique-cell bounds in `structure_factor_reciprocal` & perpendicular `heights()` in `surface_tension`, and added PBC-unwrapped `mean_square_displacement` (`msd`) + `vacf_vdos`.

### Phase 3 — Magnetic Space Groups, Spin Space Groups & Spin-Aware Workflows (4–6 Weeks) — ✅ Completed
- [x] Added first-class `MagneticMoments` (`None`, `Collinear(Vec<f64>)`, `NonCollinear(Vec<Vec3>)` with axial-vector transformation `m' = det(R) (m * R)`) to `Atoms`, `Results`, `repeat`/`subset`/`extend`/`make_supercell`, `extxyz` (`magmom`/`magmoms`), `io::mcif` (Bilbao/ITC `mCIF` reader/writer + `.mcif` auto-dispatch), VASP (`ISPIN`/`LNONCOLLINEAR`/`MAGMOM`), Quantum ESPRESSO (`nspin`/`noncolin`/`starting_magnetization`/`angle1`/`angle2`), SIESTA (`Spin`/`DM.InitSpin`), and `to_ase`/`from_ase`.
- [x] Implemented `symmetry::magnetic` (relativistic Magnetic Space Groups classifying Type I/II/III/IV BNS types, magnetic point groups, magnetic Wyckoff orbits with site-symmetry-allowed moment subspaces, and Neumann's principle $i$-/$c$-tensor constraints for net magnetization, pyroelectricity, anomalous Hall conductivity, linear magnetoelectricity $\alpha_{ij}$, and symmetric conductivity) and `symmetry::spin_group` (Spin Space Groups via Procrustes SVD + automatic Ferromagnet / Ferrimagnet / Conventional $\mathcal{P}\mathcal{T}$ & $\mathcal{T}\boldsymbol{\tau}$ AFM / **`d`/`g`/`i`-wave Altermagnet** classification).
- [x] Propagated magnetic symmetry into `generate_magnetic_ibz_mesh` (exact $\mathbf{q}' = \theta W \mathbf{q}$ non-reciprocal MIBZ), magnetic-aware `Phonons` displacement & IBZ reduction, `symmetrize_magmoms`, `analysis::magnetic_neutron_diffraction` (predicting nuclear + magnetic Bragg peaks including Type IV AFM half-integer reflections), and `md::spin` (norm-preserving Depondt–Mertens **LLG** spin dynamics + **Geodesic NEB** on $(S^2)^N$).

### Phase 4 — Scientific Visualization Ecosystem (`fastatoms.viz`) & Complete Phase 2–3 Stretch Parity — **Completed**
- [x] Added pure-Rust visualization generators & exporters (`phonon::viz`: `ModeVectors`, `ModeAnimation`, `compute_fat_bands`, phonon chirality $\mathbf{L}_{\mathbf{q}\nu} = \sum_\kappa \operatorname{Im}(\mathbf{e}_\kappa^* \times \mathbf{e}_\kappa)$, `.axsf`, OVITO `.extxyz`, Molden, V_SIM `.ascii`, Phonon-Website JSON; `phonon::thermal`: anisotropic thermal ellipsoids $U_{\alpha\beta}$ & CIF `_atom_site_aniso_U_*`; `io::viz_export`: ParaView `.vtu`, Gaussian `.cube`, XCrySDen `.bxsf`) with full PyO3 bindings.
- [x] Built `python/fastatoms/viz/` with publication-ready `matplotlib` 2D plots (`plot_phonon_bands` with fat-bands/DOS, `plot_electronic_bands`, `plot_neb`, `plot_md_dashboard`, `plot_analysis`, `plot_fes`) and **zero-dependency offline self-contained HTML5 3D viewers** (`HtmlViewer`, `show_modes` clickable dispersion + live animated 3D supercell mode viewer, `show_neb` Hermite MEP + synchronized 3D reaction slider, `show_structure` crystal/molecule & magnetic spin-texture viewer, `show_brillouin_zone` 3D BZ + k-path viewer).
- [x] Exposed `fastatoms viz` CLI subcommands (`fastatoms viz structure`, `fastatoms viz modes`) and Jupyter `_repr_html_()` rich display integrations.
- [x] Completed all deferred Phase 2–3 stretch capabilities: 80 Layer Groups & 75 Rod Groups (`symmetry::subperiodic`), embedded 230-space-group ITA metadata (`symmetry::ita_table`), layer-group symmetry-orbit deduplication in `adsorption::SurfaceSites`, Wyckoff-driven `build::random_crystal`, phonon mode irrep & IR/Raman activity analysis (`phonon::irrep`), BAOAB / g-BAOAB Langevin integrator + SHAKE constraint virial correction in NPT barostats, $O(N\log N)$ Smooth Particle Mesh Ewald (`forcefield::spme`), vector-based Adaptive Common Neighbor Analysis (`analysis::cna`), Packwood exponential preconditioner in `LBFGS`, single-ended `Dimer` saddle-point search (`optimize::dimer`), coupled cell+atomic Solid-State NEB (`neb::ssneb`), native $N\times N$ complex Householder Hermitian eigensolver (`phonon::eigen`), gauge-consistent D-type Wigner velocity operator (`phonon::velocity`), little-group q-triplet reduction + BiCGSTAB exact LBTE (`phonon::anharmonic`), canonical BNS/OG magnetic space-group numbering/symbols (`symmetry::magnetic`), VASP `OUTCAR` & QE `pw.out` per-atom `Results.magmoms` parsing + MLIP v2 worker protocol `magmoms` forwarding, and symplectic coupled Spin-Lattice Dynamics (`md::spin::run_coupled_spin_lattice_dynamics`).

---

*Prepared from direct line-level inspection of `fastatoms-core`, `fastatoms-cli`, `fastatoms-py`, `python/fastatoms`, `benchmarks/`, `conda/`, and `tests/python/`.*
