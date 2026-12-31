# FastAtoms Examples

Examples are organized by workflow domain into self-contained subfolders containing both **YAML workflow decks** (for the `fastatoms` CLI and `fa.read_input`) and **runnable Python scripts**.

## Directory Map

| Folder | Contents | Highlights |
| --- | --- | --- |
| [`01_structures_and_io/`](01_structures_and_io/) | `argon.yaml`, `silicon.yaml`, `slab.yaml`, `water.yaml`, [`build_and_io.py`](01_structures_and_io/build_and_io.py) | Bulk/2D/nanotube/Wulff builders, Wyckoff-driven `random_crystal`, `extxyz` / LAMMPS / CIF / `mCIF` I/O |
| [`02_calculators_and_dft/`](02_calculators_and_dft/) | `dft_silicon.yaml`, `mlip_water.yaml`, `water_spce.yaml`, [`spme_and_dft_staging.py`](02_calculators_and_dft/spme_and_dft_staging.py) | $O(N\log N)$ SPME electrostatics, magnetic VASP/QE staging, Slurm batch scripts, SPC/E rigid water & MLIP decks |
| [`03_optimization_and_neb/`](03_optimization_and_neb/) | `relax_argon.yaml`, `neb_argon.yaml`, [`pipeline_relax_to_md.yaml`](03_optimization_and_neb/pipeline_relax_to_md.yaml), [`opt_expcell_and_ssneb.py`](03_optimization_and_neb/opt_expcell_and_ssneb.py) | Packwood-preconditioned L-BFGS, `ExpCellFilter` (Fréchet), Solid-State NEB (SS-NEB), and multi-stage `stages:` YAML pipelines |
| [`04_molecular_dynamics/`](04_molecular_dynamics/) | `md_argon.yaml`, [`md_enhanced_and_analysis.py`](04_molecular_dynamics/md_enhanced_and_analysis.py) | Geodesic BAOAB Langevin, CSVR + C-rescale NPT, Umbrella/Metadynamics biasing, Adaptive CNA, Powder XRD & Steinhardt $q_6$ |
| [`05_phonons_and_transport/`](05_phonons_and_transport/) | `phonons_argon.yaml`, [`phonons_irreps_and_adps.py`](05_phonons_and_transport/phonons_irreps_and_adps.py) | Symmetry-reduced phonons, fat bands, Debye–Waller thermal ellipsoids $U_{\alpha\beta}$, irreducible representations & IR/Raman selection rules |
| [`06_symmetry_and_magnetism/`](06_symmetry_and_magnetism/) | [`fe_bcc_magnetic.yaml`](06_symmetry_and_magnetism/fe_bcc_magnetic.yaml), [`symmetry_magnetism_and_sld.py`](06_symmetry_and_magnetism/symmetry_magnetism_and_sld.py) | 80 Layer Groups, 75 Rod Groups, molecular point groups, BNS/OG magnetic space groups, Neumann tensors, altermagnets, magnetic neutron diffraction & coupled Spin-Lattice Dynamics (SLD) |
| [`07_visualization/`](07_visualization/) | [`viz_modes_spins_neb_bz.py`](07_visualization/viz_modes_spins_neb_bz.py) | Zero-dependency interactive 3D HTML5 viewers (`show_modes`, `show_structure`, `show_neb`, `show_brillouin_zone`), `.axsf`/`.molden`/`.vtu` exports & 2D matplotlib fat-bands |

## Running the Examples

```sh
# Run any Python example directly
python examples/01_structures_and_io/build_and_io.py
python examples/02_calculators_and_dft/spme_and_dft_staging.py
python examples/03_optimization_and_neb/opt_expcell_and_ssneb.py
python examples/04_molecular_dynamics/md_enhanced_and_analysis.py
python examples/05_phonons_and_transport/phonons_irreps_and_adps.py
python examples/06_symmetry_and_magnetism/symmetry_magnetism_and_sld.py
python examples/07_visualization/viz_modes_spins_neb_bz.py

# Validate & execute YAML decks with the unified CLI
fastatoms info examples/01_structures_and_io/silicon.yaml --cutoff 3.0
fastatoms validate examples/03_optimization_and_neb/pipeline_relax_to_md.yaml
fastatoms run examples/03_optimization_and_neb/pipeline_relax_to_md.yaml
```

Additional extended driver scripts remain available in [`python/examples/`](../python/examples/).
