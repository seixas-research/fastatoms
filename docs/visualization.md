# Scientific Visualization (`fastatoms.viz`)

FastAtoms maintains a strict architectural boundary: **`fastatoms-core` has zero GUI dependencies** and computes all physics-derived visualization payloads and scientific file exports at native Rust speed, while **`python/fastatoms/viz/`** provides offline interactive HTML5 3D viewers and optional `matplotlib` 2D plotting helpers.

## 1. Pure-Rust Exporters (Zero GUI Dependencies)

| Format | Rust / Python API | Target External Viewer |
| --- | --- | --- |
| Animated `.axsf` | `ph.write_mode_axsf(path, q, band, supercell, amplitude, n_frames)` | XCrySDen, VESTA |
| OVITO `.extxyz` | `ph.write_mode_extxyz(...)` (`mode_vec:R:3` per-atom vectors) | OVITO |
| Molden `.molden` | `ph.write_mode_molden(path, q)` | Molden, Jmol, Avogadro, VMD |
| V_SIM `.ascii` | `ph.write_mode_vsim(path, q)` | V_SIM |
| Phonon Website JSON | `ph.to_phononwebsite_json(qpoints, labels, name)` | Phonon Website / `fastatoms.viz.show_modes` |
| ParaView `.vtu` | `fa.write_vtu(path, atoms, vectors=..., vector_name=...)` / `ph.write_mode_vtu(...)` | ParaView |
| Gaussian `.cube` | `fa.write_cube(path, atoms, values, grid_shape)` | VESTA, VMD, Avogadro |
| XCrySDen `.bxsf` | `fa.write_bxsf(path, bands, cell, grid, spin=0)` | XCrySDen, FermiSurfer |
| CIF Anisotropic ADPs | `ph.compute_thermal_displacements(mesh, temps)["cif_aniso_block"]` | VESTA, Mercury (ORTEP ellipsoids) |

## 2. Zero-Dependency Offline Interactive HTML5 3D Viewers

Every viewer returns an `HtmlViewer` that renders inline inside **Jupyter notebooks** via `_repr_html_()` and exports to a standalone offline `.html` file via `.save("viewer.html")` or `.open()`:

```python
import fastatoms as fa

# 1. Clickable phonon dispersion + live animated 3D supercell mode viewer
viewer = fa.viz.show_modes(ph, supercell=(3, 3, 3))
viewer.save("phonon_modes.html")

# 2. 3D structure & magnetic spin-texture viewer (arrows colored by m_z)
fa.viz.show_structure(fe_afm).save("spins.html")

# 3. Cubic-Hermite NEB MEP curve synchronized with a live 3D reaction slider
fa.viz.show_neb(neb_band).save("neb.html")

# 4. 3D Brillouin zone & high-symmetry k-path wireframe
fa.viz.show_brillouin_zone(silicon).save("bz.html")
```

## 3. Publication-Ready 2D Matplotlib Plots

Requires optional `matplotlib`:

- `fa.viz.plot_phonon_bands(fat_bands, dos=..., color_by="longitudinal" | "out_of_plane" | "chirality" | "<species>")`
- `fa.viz.plot_electronic_bands(band_structure, distances=..., labels=...)`
- `fa.viz.plot_neb(profile)` (cubic-Hermite spline + saddle marker + barrier annotations)
- `fa.viz.plot_md_dashboard(md_result)` (4-panel $T(t)$, $P(t)$, $E_{\text{pot}}/E_{\text{kin}}$, $\Delta H_{\text{conserved}}$)
- `fa.viz.plot_analysis(rdf=... | sq=... | xrd=... | neutron=... | msd=... | vdos=...)`
- `fa.viz.plot_fes(grid, free_energy, grid_y=...)` (1D curve or 2D filled contour map)

## 4. `fastatoms viz` CLI

```sh
# Export any structure (including atomic numbers & magmoms) to ParaView .vtu
fastatoms viz structure fe_afm.mcif -o fe_afm.vtu

# Export phonon modes directly from a unit cell + saved .fa_fc2 / FORCE_CONSTANTS file
fastatoms viz modes ar.extxyz ar.fa_fc2 --fc-supercell 2 2 2 --qpoint 0.5 0 0 --band 0 --repeat 2 2 2 -o mode.axsf
fastatoms viz modes ar.extxyz ar.fa_fc2 --qpoint 0 0 0 -o modes.molden
```
