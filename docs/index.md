# FastAtoms Documentation

Welcome to the **FastAtoms v0.3.2** documentation. FastAtoms is a pure-Rust atomistic simulation engine (`fastatoms-core`) with PyO3 Python bindings (`fastatoms-py`) and a unified command-line interface (`fastatoms-cli`).

## Guides

| Guide | Topics Covered |
| --- | --- |
| [Architecture, I/O & CLI](architecture_and_cli.md) | Rust workspace layout, zero-copy NumPy buffers (`BufferPinGuard`), `BatchCalculator`, `WorkflowSchema` & multi-stage YAML pipelines, file formats, and unified `fastatoms` CLI |
| [Calculators & Force Fields](calculators_and_forcefields.md) | Lennard-Jones (CPU + Metal/CUDA GPU), Ewald/EW3DC & $O(N\log N)$ SPME, SPC/SPC/E/TIP3P rigid water, Tersoff carbon & Graphene Oxide, VASP/QE/SIESTA DFT (with magnetic I/O & Slurm), and MLIP worker protocol v2 |
| [Optimization, Saddle Search & NEB](optimization_and_neb.md) | SD, CG, BFGS, Packwood-preconditioned L-BFGS, FIRE 2.0, `ExpCellFilter` (`FrechetCellFilter`), `FixSymmetry`, `Dimer`, Basin Hopping, NEB/CI-NEB (Hermite spline), IDPP, AutoNEB, and Solid-State NEB (SS-NEB) |
| [Molecular Dynamics, Enhanced Sampling & Analysis](md_and_enhanced_sampling.md) | NVE/NVT/NPT, Velocity Verlet, Leapfrog, BAOAB/g-BAOAB, CSVR, Nosé–Hoover (Yoshida–Suzuki), C-rescale, MTK Parrinello–Rahman, SHAKE/RATTLE/SETTLE + constraint virial, Umbrella/WHAM, Well-Tempered Metadynamics, PIMD, RDF, $S(q)$, Surface Tension, XRD, Steinhardt $q_l$, Adaptive CNA, MSD & VACF/VDOS |
| [Phonons, Anharmonicity & Transport](phonons_and_transport.md) | Harmonic phonons, native complex Householder Hermitian eigensolver, Born–Huang rotational invariance, 3D/2D NAC, mode irreps & IR/Raman activity, fat bands, phonon chirality, Debye–Waller ADPs, QHA, RTA, BiCGSTAB exact LBTE, D-type Wigner thermal conductivity, and electronic bands/DOS/BoltzTraP transport |
| [Symmetry, Magnetism & Spin Dynamics](symmetry_and_magnetism.md) | 230 3D space groups & ITA table, 80 Layer Groups, 75 Rod Groups, molecular point groups, relativistic Magnetic Space Groups (BNS/OG, Neumann tensors), Spin Space Groups & altermagnets, MIBZ, magnetic neutron diffraction, LLG, GNEB & coupled Spin-Lattice Dynamics (SLD) |
| [Scientific Visualization (`fastatoms.viz`)](visualization.md) | Pure-Rust exporters (`.axsf`, `.extxyz`, `.molden`, `.ascii`, `.vtu`, `.cube`, `.bxsf`, Phonon-Website JSON, CIF ADPs), zero-dependency interactive HTML5 3D viewers, Jupyter `_repr_html_()`, 2D `matplotlib` plots & `fastatoms viz` CLI |

## Examples

Runnable Python scripts and YAML workflow decks organized by topic live in [`examples/`](../examples/README.md).
