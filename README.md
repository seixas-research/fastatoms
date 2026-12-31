# FastAtoms

[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](LICENSE)
[![Rust 1.85+](https://img.shields.io/badge/Rust-1.85+-b7410e.svg?style=for-the-badge&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Python 3.14+](https://img.shields.io/badge/Python-3.14+-fcbc2c.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyPI version](https://img.shields.io/pypi/v/mandacaru.svg?style=for-the-badge&logo=pypi&logoColor=white)](https://pypi.org/project/fastatoms/)
[![GitHub](https://img.shields.io/badge/GitHub-mandacaru-181717?style=for-the-badge&logo=github)](https://github.com/seixas-research/fastatoms)


> **A high-performance pure-Rust engine for atomistic simulations**

---

## Overview

FastAtoms combines a self-contained **Rust** numerical engine (`fastatoms-core`), zero-copy **PyO3 / NumPy** Python bindings (`fastatoms-py`), a unified **CLI** (`fastatoms-cli`), and a zero-dependency interactive scientific visualization suite (`fastatoms.viz`).

- **Pure-Rust, self-contained physics:** Linked-cell $O(N)$ neighbor lists with Verlet/skin caching (`NeighborListCache`) and `PositionSoA` kernels, native complex Householder Hermitian eigensolvers, $O(N\log N)$ Smooth Particle Mesh Ewald (SPME), 230 space groups + 80 layer groups + 75 rod groups + molecular point groups + 1,651 relativistic magnetic space groups + Spin Space Groups, harmonic/anharmonic phonons (RTA, BiCGSTAB exact LBTE, D-type Wigner), MD/enhanced sampling/PIMD/coupled Spin-Lattice Dynamics, and NEB/AutoNEB/SS-NEB/Dimer — with **zero C++, spglib, Phonopy, or GUI dependencies in `fastatoms-core`**.
- **Safe zero-copy Python ergonomics:** `atoms.positions` and `atoms.numbers` return pin-guarded zero-copy NumPy views (`BufferPinGuard`) backed directly by Rust memory, releasing the GIL (`py.detach`) during heavy compute and interoperating seamlessly with ASE (`to_ase` / `from_ase`).
- **Validated speed & accuracy:** Parity-checked against **ASE 3.30.0** to machine precision (`3.7e-16` relative energy error), running **45.9×–236.8× faster** with **2× lower import memory** and **11× lower working memory**.

### Live Benchmarks

| Benchmark | FastAtoms | Reference | Speedup / Parity |
| --- | ---: | ---: | --- |
| **LJ Relaxation** (`256` Ar, `fmax=1e-6`) | `0.0028 s` (`23` steps) | ASE `0.6616 s` (`162` steps) | **236.8×** (`3.7e-16` rel `\|dE\|`) |
| **LJ MD** (`256` Ar, `200` Velocity Verlet steps) | `0.0130 s` | ASE `0.8009 s` | **61.7×** (`2.8 MB` vs `20.5 MB`) |
| **MACE-MP-0 small** `L-BFGS` (`Si64`, `fmax=0.01`) | `0.811 s` (`6` steps) | ASE `1.845 s` (`15` steps) | **2.27×** (`\|dE\| = 0.00e+00 eV`) |
| **MACE-MP-0 small** `Si2` phonons (`12×12×12` mesh) | `1.78 ms` (`4.35 ms` w/ DOS+TP) | — | `2` sym-reduced displacements |
| **Metal GPU** LJ E+F (`10,648` Ar, Apple M3) | **`7.61 ms`** | `86.73 ms` (8-core `rayon`) | **11.39×** (`rel \|dE\| = 1.6e-7`) |
| **Metal GPU** $g(r)$ hist (`10,648` Ar, Apple M3) | **`3.19 ms`** | `21.87 ms` (8-core `rayon`) | **6.86×** (`bin diff = 0`) |

---

## Feature Highlights

| Domain | Capabilities | Guide |
| --- | --- | --- |
| **Core, I/O & CLI** | Pin-guarded zero-copy `Atoms` with first-class `MagneticMoments`, `BatchCalculator`, `CheckpointEnvelope`, `extxyz` (`memmap2`/`ryu`), `mCIF`/CIF/POSCAR/LAMMPS/PDB/XSF, strict `WorkflowSchema` + multi-stage `stages:` YAML pipelines, unified `fastatoms` CLI (`info`, `convert`, `validate`, `run`, `slurm`, `interpolate`, `viz`) | [Architecture & CLI](docs/architecture_and_cli.md) |
| **Calculators & Force Fields** | Parallel `LennardJones` (+ Apple Metal & CUDA GPU), Ewald (+ EW3DC 2D dipole) & **$O(N\log N)$ SPME**, SPC/SPC/E/TIP3P rigid water, **Tersoff (1989)** carbon & **Graphene Oxide**, **VASP / Quantum ESPRESSO / SIESTA** (magnetic I/O, input-hash caching, `dry_run` & Slurm), and **MLIP worker protocol v2** (MACE, MatterSim, CHGNet, NequIP, Allegro with `magmoms`) | [Calculators & Force Fields](docs/calculators_and_forcefields.md) |
| **Optimization & Reaction Paths** | SD, CG, BFGS, **Packwood-preconditioned L-BFGS**, **FIRE 2.0**, 6-DOF **`ExpCellFilter` (Fréchet)**, `FixSymmetry`, single-ended **Dimer** saddle-point search, Basin Hopping, **NEB / CI-NEB** (cubic-Hermite MEP spline), IDPP, AutoNEB, and coupled cell+atomic **Solid-State NEB (SS-NEB)** | [Optimization & NEB](docs/optimization_and_neb.md) |
| **MD, Enhanced Sampling & Analysis** | 1-eval/step NVE/NVT/NPT, Velocity Verlet, Leapfrog, **geodesic BAOAB/g-BAOAB**, **CSVR**, Yoshida–Suzuki Nosé–Hoover, **C-rescale**, `mat3_exp` MTK Parrinello–Rahman, SHAKE/RATTLE/analytic **SETTLE** + **constraint virial**, Umbrella + log-sum-exp WHAM, Well-Tempered Metadynamics, PIMD, RDF, $S(q)$, Surface Tension, Powder XRD, Steinhardt $q_l$, **Adaptive CNA**, MSD & VACF/VDOS | [MD & Analysis](docs/md_and_enhanced_sampling.md) |
| **Phonons & Transport** | Pure-Rust harmonic & anharmonic phonons, **native complex Householder Hermitian eigensolver**, Born–Huang rotational invariance, 3D Wang & 2D Coulomb-truncated NAC, **mode irreps & IR/Raman activity**, fat bands, **phonon chirality** $\mathbf{L}_{\mathbf{q}\nu}$, Debye–Waller ADPs $U_{\alpha\beta}$, QHA, little-group q-triplets, RTA, **BiCGSTAB exact LBTE**, **gauge-consistent D-type Wigner** $\kappa_p + \kappa_c$, and 14-Bravais electronic bands/DOS/BoltzTraP transport | [Phonons & Transport](docs/phonons_and_transport.md) |
| **Symmetry & Magnetism** | 230 3D space groups + embedded **ITA table**, **80 Layer Groups**, **75 Rod Groups**, molecular point groups, Wyckoff `build.random_crystal`, layer-group adsorption orbits, relativistic **Magnetic Space Groups** (Types I–IV, BNS/OG, Neumann $i$-/$c$-tensors), **Spin Space Groups & $d$/$g$/$i$-wave Altermagnets**, MIBZ, **magnetic neutron diffraction**, Depondt–Mertens **LLG**, **Geodesic NEB**, and symplectic **Coupled Spin-Lattice Dynamics (SLD)** | [Symmetry & Magnetism](docs/symmetry_and_magnetism.md) |
| **Scientific Visualization** | Pure-Rust exporters (`.axsf`, OVITO `.extxyz`, `.molden`, V_SIM `.ascii`, ParaView `.vtu`, Gaussian `.cube`, XCrySDen `.bxsf`, Phonon-Website JSON, CIF ADPs), **zero-dependency offline HTML5 3D viewers** (`show_modes`, `show_neb`, `show_structure`, `show_brillouin_zone`) with Jupyter `_repr_html_()`, and 2D `matplotlib` plots (`plot_phonon_bands`, `plot_electronic_bands`, `plot_neb`, `plot_md_dashboard`, `plot_analysis`, `plot_fes`) | [Visualization](docs/visualization.md) |

---

## Installation

### From PyPI / Conda

```sh
pip install fastatoms
# or
conda install -c conda-forge fastatoms
```

### From Source (Cargo + Maturin)

Requirements: Rust toolchain (edition 2021), Python ≥ 3.9 with `numpy >= 1.20`, and `maturin` (`matplotlib` optional for 2D plotting).

```sh
# 1. Run Rust core & CLI test suites
cargo test -p fastatoms-core
cargo test -p fastatoms-cli

# 2. Build the unified CLI binary (`target/release/fastatoms`)
cargo build --release -p fastatoms-cli

# 3. Build & install the Python extension in your active conda/venv
maturin develop --release

# 4. Run the Python test suite (625+ tests)
pytest -p no:benchmark
```

> **macOS arm64 note:** With `rustc 1.95` + Apple `ld` + Python 3.14, if importing `_core` reports `mis-aligned LINKEDIT string pool` after `maturin develop --release`, run `python scripts/fix_macos_so.py` to align and ad-hoc re-sign the `.so`.

---

## Quickstart

### 1. Variable-Cell Relaxation (`ExpCellFilter` + Packwood L-BFGS)

```python
import fastatoms as fa

atoms = fa.build.fcc("Ar", 5.0, cubic=True).repeat(2, 2, 2)
atoms.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=8.0)

res = fa.LBFGS(fmax=1e-4, relax_cell=True, cell_filter="exp").run(atoms)
print(f"Relaxed E = {res.energy:.4f} eV in {res.steps} steps, SG = {atoms.get_space_group().hermann_mauguin}")
```

### 2. Phonon Dispersion, Irreps & Interactive 3D Mode Viewer

```python
import fastatoms as fa

ar = fa.build.fcc("Ar", 5.26, cubic=False)
ar.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=8.0)

ph = fa.Phonons(ar, supercell=[2, 2, 2])
ph.run()

# Fat bands, chirality, irreps, and interactive zero-dependency 3D HTML5 viewer
qpts = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.25], [0.5, 0.0, 0.5]]
fat_bands = ph.compute_fat_bands(qpts, labels=["G", "", "X"])
viewer = fa.viz.show_modes(ph, qpoints=qpts, labels=["G", "", "X"], supercell=(2, 2, 2))
viewer.save("phonon_modes.html")   # or display directly in Jupyter!
```

### 3. Magnetic Space Groups, Altermagnets & Spin-Texture Visualization

```python
import fastatoms as fa

fe = fa.build.bcc("Fe", 2.86, cubic=True)
fe.set_magmoms([[0.0, 0.0, 2.2], [0.0, 0.0, 2.2]])

msg = fa.symmetry.find_magnetic_symmetry(fe)
tensors = fa.symmetry.neumann_tensor_constraints(fe)
print(msg["bns_number"], msg["bns_label"], "AHE allowed:", tensors["ahe_allowed"])

fa.viz.show_structure(fe).save("fe_spins.html")
```

### 4. Unified CLI

```sh
fastatoms info examples/01_structures_and_io/silicon.yaml --cutoff 3.0
fastatoms convert examples/01_structures_and_io/silicon.yaml silicon.lmp
fastatoms validate examples/03_optimization_and_neb/pipeline_relax_to_md.yaml
fastatoms run examples/03_optimization_and_neb/pipeline_relax_to_md.yaml
fastatoms slurm "mpirun -np 32 vasp_std" -o submit.sh --partition compute --nodes 1
fastatoms interpolate init.extxyz final.extxyz --idpp -n 7 -o band.extxyz
fastatoms viz structure fe_afm.mcif -o fe_afm.vtu
fastatoms viz modes ar.extxyz ar.fa_fc2 --qpoint 0.5 0 0 --band 0 -o mode.axsf
```

---

## Repository Layout

```text
crates/
  fastatoms-core/          pure-Rust simulation engine (zero GUI dependencies)
    src/
      adsorption/          layer-group symmetry-orbit adsorption site finder & placement
      analysis/            RDF, S(q), surface tension, powder XRD, magnetic neutron diffraction,
                           Steinhardt q_l, Adaptive CNA, MSD, VACF/VDOS
      build/               bulk, 2D (graphene/TMDs), nanotubes, clusters, Wulff, Wyckoff random_crystal
      calculators/         LJ (CPU/Metal/CUDA), BatchCalculator, BiasCalculator, execution/Slurm/cache,
                           VASP, Quantum ESPRESSO, SIESTA, MLIP (protocol v2 with magmoms)
      core/                Atoms (MagneticMoments + generation), Cell, NeighborListCache (PositionSoA),
                           constraints, supercell, checkpointing, elements, units
      electronic/          14-Bravais bandpath, BandStructure, tetrahedron/smeared DOS, BoltzTraP transport
      forcefield/          topology, rigid water (SPC/SPC/E/TIP3P), Ewald/EW3DC, O(N log N) SPME,
                           Tersoff (1989) carbon, DREIDING/OPLS-AA Graphene Oxide
      globalopt/           Basin Hopping
      io/                  extxyz (memmap2/ryu), YAML WorkflowSchema, POSCAR/CONTCAR, CIF/mCIF,
                           LAMMPS, PDB, XSF, viz_export (.vtu/.cube/.bxsf)
      md/                  Dynamics, Velocity Verlet/Leapfrog/Euler/BAOAB, CSVR/NH/Langevin/Berendsen,
                           C-rescale/PR/Berendsen, SHAKE/RATTLE/SETTLE + constraint virial,
                           enhanced sampling (CV/Umbrella/WHAM/Metadynamics/PIMD), LLG/GNEB/Coupled SLD
      neb/                 NEB/CI-NEB (Hermite spline), IDPP, AutoNEB, Solid-State NEB (SS-NEB)
      optimize/            SD, CG, BFGS, Packwood L-BFGS, FIRE 2.0, ExpCellFilter, FixSymmetry, Dimer
      phonon/              Phonons, native complex Householder eigensolver, rotational invariance, 3D/2D NAC,
                           QHA, anharmonic FC3/RTA/BiCGSTAB-LBTE/D-type Wigner, irreps, thermal ADPs, viz
      symmetry/            230 space groups, ITA table, 80 Layer Groups, 75 Rod Groups, molecular point groups,
                           IBZ/MIBZ, 1,651 Magnetic Space Groups (BNS/OG + Neumann), Spin Space Groups
  fastatoms-cli/           unified clap CLI (`fastatoms`)
  fastatoms-py/            PyO3 + rust-numpy bindings (`_core`)
docs/                      modular user & developer documentation guides
examples/                  organized YAML decks & runnable Python examples (01..07)
python/fastatoms/          Python package, ASE bridge, MLIP worker v2, and `fastatoms.viz`
tests/python/              comprehensive pytest suite (625+ tests)
benchmarks/                head-to-head timing & parity suite against ASE
```

---

## Documentation & Examples

- **Documentation hub:** [`docs/index.md`](docs/index.md)
- **Organized examples:** [`examples/README.md`](examples/README.md) (7 themed subfolders covering structures/I/O, calculators/SPME/DFT, optimization/SS-NEB, MD/enhanced sampling/CNA, phonons/irreps/ADPs, symmetry/magnetism/SLD, and interactive 3D visualization)
- **Extended Python driver scripts:** [`python/examples/`](python/examples/)

## Interoperating with ASE

`fa.to_ase(atoms)` and `fa.from_ase(ase_atoms)` convert bidirectionally with full preservation of cell, PBC, masses, momenta, charges, tags, `initial_magmoms`, custom arrays, and `info`.

## Testing

```sh
cargo test -p fastatoms-core      # 144 pure-Rust unit & physics regression tests
cargo test -p fastatoms-cli       # Unified CLI, multi-stage pipeline & viz export tests
pytest -p no:benchmark            # 625+ Python API, parity, magnetism & visualization tests
```

## Contributing & License

Contributions, bug reports, and pull requests are welcome. FastAtoms is distributed under the [MIT License](LICENSE).
