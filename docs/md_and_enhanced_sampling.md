# Molecular Dynamics, Enhanced Sampling & Trajectory Analysis

## 1. Integrators, Thermostats & Barostats

FastAtoms runs NVE, NVT, and NPT molecular dynamics with **1 force evaluation per step** (including symmetric NPT splitting across all barostats):

| Category | Options | Highlights |
| --- | --- | --- |
| **Integrators** | `velocity_verlet`, `leapfrog`, `euler`, `baoab` (`g-baoab`) | Symplectic Verlet/Leapfrog + Leimkuhler–Matthews geodesic BAOAB Langevin with $O(\Delta t^2)$ configurational accuracy |
| **Thermostats** | `csvr`, `nose_hoover`, `nose`, `langevin`, `berendsen` | Bussi–Donadio–Parrinello canonical velocity rescaling (`csvr`), 3rd-order Yoshida–Suzuki Nosé–Hoover chains |
| **Barostats** | `c_rescale`, `parrinello_rahman`, `berendsen` | Bernetti–Bussi stochastic cell rescaling (`c_rescale`), exact `mat3_exp` MTK Parrinello–Rahman |
| **Constraints** | `Constraints` (SHAKE/RATTLE), analytic **SETTLE** | Per-axis PBC, exact rigid water SETTLE, and **constraint virial correction** fed into NPT pressure/stress |

```python
import fastatoms as fa

ar = fa.build.fcc("Ar", 5.30, cubic=True).repeat(2, 2, 2)
ar.calc = fa.LennardJones(epsilon=0.0103, sigma=3.40, cutoff=6.5)

res = fa.run_md(
    ar,
    steps=500,
    timestep=2.0,
    temperature=50.0,
    thermostat="csvr",
    barostat="c_rescale",
    pressure=0.0,
    seed=42,
)
```

## 2. Enhanced Sampling & Path-Integral MD (PIMD)

- **Collective Variables (`CollectiveVariable`)**: `distance(i, j)`, `bond_angle(i, j, k)`, and smooth switching `coordination(group_a, group_b, r0, n, m)` with exact analytical gradients.
- **Umbrella Sampling (`UmbrellaBias`) + Log-Sum-Exp WHAM (`wham_1d`)**: Numerically stable 1D weighted histogram analysis method free of overflow/underflow.
- **Well-Tempered Metadynamics (`MetadynamicsBias`)**: Decaying Gaussian hills reconstructing free-energy surfaces.
- **`BiasCalculator`**: Wraps any base calculator (LJ, ForceField, DFT, MLIP) to seamlessly add bias energies and forces during MD or optimization.
- **Path-Integral MD (`RingPolymer`)**: Exact normal-mode spring propagation with $1/P$ force scaling, PILE-L thermostat, and centroid-virial kinetic energy estimator.

## 3. Trajectory & Structural Analysis (`fastatoms.analysis`)

All analysis outputs return zero-copy NumPy views or lightweight dictionaries:

- **Radial Distribution Function (`radial_distribution` / `rdf` & streaming `RadialDistributionAccumulator`)**
- **Static Structure Factor (`structure_factor` / `sq`)**: reciprocal, Debye (with periodic background subtraction), and FFT-from-RDF routes
- **Interfacial Surface Tension (`surface_tension`)** with perpendicular cell heights and standard errors
- **Powder X-Ray Diffraction (`powder_xrd`)**: Cromer–Mann atomic form factors & Debye–Waller attenuation
- **Magnetic Neutron Diffraction (`magnetic_neutron_diffraction`)**: Nuclear + magnetic Halpern–Johnson structure factors
- **Local Order & Phase Classification**:
  - $O(N)$ **Steinhardt bond-orientational order parameters** (`steinhardt_ql`: $q_4, q_6$)
  - Vector-based **Common Neighbor Analysis (`cna`) & Adaptive CNA (`adaptive_cna`)** classifying `FCC`, `HCP`, `BCC`, `ICO`, and `Other` immune to small-supercell periodic wraparound
- **Dynamical Transport**: PBC-unwrapped **Mean Square Displacement (`msd`)** + Einstein diffusion coefficient, and **VACF / Vibrational DOS (`vacf_vdos`)** + Green–Kubo diffusion coefficient.
