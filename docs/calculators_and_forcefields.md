# Calculators, Classical Force Fields, DFT & MLIPs

## 1. Built-In Analytic & Classical Force Fields

- **Lennard-Jones (`fa.LennardJones`)**: Parallel (`rayon`) CPU kernel with Verlet/skin caching (`NeighborListCache`), exact Allen–Tildesley virial stress, $O(1)$ cached tail corrections, plus optional **Apple Silicon Metal GPU** (`--features metal`) and **CUDA** (`--features cuda`) backends.
- **Rigid Water & Non-Bonded Force Field (`fa.Forcefield`, `fa.water_box`)**: SPC, SPC/E, and TIP3P models with automatic molecule detection, SHAKE/RATTLE/SETTLE rigid constraints, and Ewald summation (including neutralizing background and **Yeh–Berkowitz EW3DC** 2D slab dipole correction).
- **$O(N\log N)$ Smooth Particle Mesh Ewald (`fa.spme_evaluate`)**: Pure-Rust cardinal B-spline charge spreading, radix-2 3D FFT, exact Euler B-spline moduli, and analytic derivative forces.
- **Carbon & Graphene Oxide Potentials**: Pure-Rust **Tersoff (1989)** bond-order potential (graphene, CNTs, diamond) and **DREIDING/OPLS-AA Graphene Oxide** force field (`C–O–C` epoxide and `C–OH` hydroxyl groups).

## 2. File-Based DFT Calculators (`VASP`, `QuantumEspresso`, `SIESTA`)

All three DFT calculators share a unified execution engine supporting:
- **`execution="local" | "dry_run" | "slurm"`** and `SlurmConfig.render_script(...)`
- **Input-hash caching** (`.fastatoms_meta.json`) preventing duplicate SCF evaluations
- **Automatic magnetic I/O** driven by `atoms.magmoms`:
  - **VASP**: emits `ISPIN=2` / `LNONCOLLINEAR=.TRUE.` + `MAGMOM` (preserving species reordering) and parses final per-atom `magnetization (x/y/z)` tables from `OUTCAR` into `results.magmoms`, alongside `vasprun.xml` (`quick-xml`), `CONTCAR`, and `Selective dynamics`.
  - **Quantum ESPRESSO**: emits `nspin=2` / `noncolin=.true.` + `starting_magnetization` / `angle1` / `angle2` and `if_pos`, and parses both `data-file-schema.xml` and `pw.out` per-atom magnetic moments into `results.magmoms`.
  - **SIESTA**: emits `Spin` (`polarized` / `non-collinear`) and `DM.InitSpin`, and parses `.XV`, `.FORCE_STRESS`, `.FA`, and `.EIG`.

## 3. Machine-Learning Interatomic Potentials (MLIPs)

FastAtoms supports **MACE**, **MatterSim**, **CHGNet**, **NequIP**, **Allegro**, and arbitrary ASE calculators via a persistent long-lived binary-pipe worker ([`python/fastatoms/mlip/worker.py`](../python/fastatoms/mlip/worker.py)):

- **Protocol v2**: Streams positions, atomic numbers, cell, PBC, and **initial magnetic moments** (`collinear` or `non-collinear`) to the worker over stdin/stdout with zero disk I/O per step, and returns energy, forces, Voigt stress, and predicted per-atom **magnetic moments** (e.g., from CHGNet) back into `results.magmoms`.
- Environment routing (`mlip_environment_for`) lets each MLIP run in its own isolated conda environment while driven seamlessly from FastAtoms MD, optimization, NEB, or phonon workflows.
