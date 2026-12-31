# Architecture, I/O & Unified CLI

## Workspace Layout

FastAtoms is structured as a three-crate Rust workspace paired with a Python package:

- **`crates/fastatoms-core`**: Pure-Rust simulation library with zero GUI dependencies. Contains core data structures (`Atoms`, `Cell`, `NeighborListCache`, `PositionSoA`), I/O parsers/exporters, calculators, force fields, optimizers, MD, NEB/SS-NEB, phonons/BTE, electronic structure, symmetry (3D, subperiodic, molecular, magnetic, spin), and trajectory analysis.
- **`crates/fastatoms-py`**: PyO3 + `rust-numpy` extension exposing `_core` to Python with GIL release (`py.detach`) during heavy Rust computations and pin-guarded zero-copy NumPy views (`BufferPinGuard`) so structural reallocations cannot invalidate live NumPy views.
- **`crates/fastatoms-cli`**: Unified `clap` binary (`fastatoms`) built on a shared library engine in `crates/fastatoms-cli/src/lib.rs`.
- **`python/fastatoms/`**: Python package re-exporting `_core`, ASE interoperability (`to_ase` / `from_ase`), the persistent MLIP worker (`mlip/worker.py`), and the visualization layer (`viz/`).

## Core Architectural Primitives

- **`Atoms` & `MagneticMoments`**: Contiguous buffers for positions, numbers, masses, momenta, charges, tags, first-class `MagneticMoments` (`None` / `Collinear` / `NonCollinear` transforming as axial vectors), and arbitrary named arrays. `Atoms::generation()` tracks structural mutations for safe cache invalidation.
- **`NeighborListCache`**: Linked-cell $O(N)$ pair search with Verlet skin radius, MIC displacement checks, and `PositionSoA` storage.
- **`BatchCalculator` & `PropertySet`**: Parallelized (`rayon`) batch evaluation trait used by NEB and Phonons, with isolated per-item staging directories for file-based DFT calculators.
- **`CheckpointEnvelope`**: Versioned JSON/binary persistence (`save_checkpoint` / `load_checkpoint`) for resumable phonon and workflow runs.

## File Formats & `WorkflowSchema`

Extended XYZ (`.extxyz`, memory-mapped via `memmap2`, shortest exact decimals via `ryu`) is the default trajectory format, preserving `magmom`/`magmoms`, `forces`, `mode_vec`, and arbitrary per-atom arrays. Supported structure formats also include:

| Format | Extensions | Notes |
| --- | --- | --- |
| Extended XYZ / XYZ | `.extxyz`, `.xyz` | Multi-frame streaming (`ExtxyzReader` / `ExtxyzWriter`), arbitrary arrays & `info` |
| YAML Input Deck | `.yaml`, `.yml` | Strict `WorkflowSchema` validation (`deny_unknown_fields`) + multi-stage `stages:` DAG pipelines |
| VASP | `POSCAR`, `CONTCAR`, `XDATCAR`, `OUTCAR` | Selective dynamics, `vasprun.xml`, per-atom `magmoms` |
| CIF & Magnetic CIF | `.cif`, `.mcif` | Bilbao/ITC `mCIF` magnetic moments & `_atom_site_aniso_U_*` thermal ellipsoids |
| LAMMPS Data | `.lmp`, `.data` | Atomic & full/charge styles with automatic lower-triangular cell rotation |
| PDB & XCrySDen | `.pdb`, `.xsf`, `.axsf` | Alpha-carbon `CA` vs Calcium handling; `PRIMVEC` preservation & animated modes |
| Quantum ESPRESSO & SIESTA | `.pwi`, `.xv`, `.fdf` | Automatic spin settings & XML/text result parsing |
| Scientific Viz Grids | `.vtu`, `.cube`, `.bxsf`, `.molden`, `.ascii` | ParaView, Gaussian/VESTA, XCrySDen Fermi surfaces, Jmol/Molden, V_SIM |

### Multi-Stage YAML Pipelines

A single YAML deck can chain stages using `stages:` and `input_from:`:

```yaml
structure:
  symbols: [Ar, Ar]
  positions: [[0.0, 0.0, 0.0], [4.4, 0.0, 0.0]]
  cell: 12.0
  pbc: [true, true, true]
simulation:
  task: single_point
  calculator:
    name: lennard_jones
    parameters: {epsilon: 0.0103, sigma: 3.40, cutoff: 6.0}
stages:
  - id: relax
    task: optimize
    optimizer: {algorithm: lbfgs, fmax: 1.0e-4, max_steps: 50}
  - id: equilibrate
    task: md
    input_from: relax
    md: {ensemble: nve, timestep_fs: 2.0, steps: 20, temperature_k: 40.0}
```

## Unified CLI Reference

```sh
# Structural summary & coordination statistics
fastatoms info examples/01_structures_and_io/silicon.yaml --cutoff 3.0

# Format conversion (single frame or --all-frames)
fastatoms convert examples/01_structures_and_io/silicon.yaml silicon.lmp

# Strict WorkflowSchema validation
fastatoms validate examples/03_optimization_and_neb/pipeline_relax_to_md.yaml

# Execute single-stage or multi-stage YAML workflows
fastatoms run examples/03_optimization_and_neb/pipeline_relax_to_md.yaml

# Generate HPC Slurm submission script
fastatoms slurm "mpirun -np 32 vasp_std" -o submit.sh --partition compute --nodes 1 --ntasks-per-node 32

# Interpolate NEB reaction pathways (linear or --idpp)
fastatoms interpolate init.extxyz final.extxyz --idpp -n 7 -o band.extxyz

# Export structures (.vtu) and vibrational modes (.axsf/.extxyz/.molden/.ascii/.vtu/.json)
fastatoms viz structure fe_afm.mcif -o fe_afm.vtu
fastatoms viz modes uc.extxyz fc2.fa_fc2 --fc-supercell 2 2 2 --qpoint 0.5 0 0 --band 0 --repeat 2 2 2 -o mode.axsf
```
