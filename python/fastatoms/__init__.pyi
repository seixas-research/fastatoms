"""Type stubs for the public ``fastatoms`` Python API."""

from __future__ import annotations

from typing import Any, Mapping, Sequence
import numpy as np
from numpy.typing import ArrayLike, NDArray

__version__: str
MAX_ATOMIC_NUMBER: int

class InputError(ValueError): ...
class CalculatorError(RuntimeError): ...
class PropertyNotImplementedError(CalculatorError): ...
class MLIPError(CalculatorError): ...
class ExtxyzError(ValueError): ...
class OptimizerError(RuntimeError): ...
class DynamicsError(RuntimeError): ...
class PhononError(RuntimeError): ...
class NEBError(RuntimeError): ...
class ConstraintError(ValueError): ...
class BuildError(ValueError): ...
class SymmetryError(RuntimeError): ...
class AnalysisError(ValueError): ...
class ElectronicError(ValueError): ...
class AdsorptionError(ValueError): ...
class GlobalOptimizationError(RuntimeError): ...

class Cell:
    array: NDArray[np.float64]
    @property
    def lengths(self) -> NDArray[np.float64]: ...
    @property
    def angles(self) -> NDArray[np.float64]: ...
    @property
    def volume(self) -> float: ...

class Atoms:
    numbers: NDArray[np.int32]
    positions: NDArray[np.float64]
    generation: int
    cell: Cell
    pbc: NDArray[np.bool_]
    calc: Any
    info: Any
    def __init__(
        self,
        symbols: str | Sequence[str] | None = ...,
        positions: ArrayLike | None = ...,
        *,
        numbers: Sequence[int] | None = ...,
        scaled_positions: ArrayLike | None = ...,
        cell: float | ArrayLike | Cell | None = ...,
        pbc: bool | Sequence[bool] = ...,
    ) -> None: ...
    def __len__(self) -> int: ...
    def get_atomic_numbers(self) -> list[int]: ...
    def get_chemical_formula(self) -> str: ...
    def get_chemical_symbols(self) -> list[str]: ...
    def get_positions(self) -> NDArray[np.float64]: ...
    def set_positions(self, positions: ArrayLike) -> None: ...
    def get_masses(self) -> NDArray[np.float64]: ...
    def set_masses(self, masses: ArrayLike) -> None: ...
    def get_momenta(self) -> NDArray[np.float64]: ...
    def set_momenta(self, momenta: ArrayLike) -> None: ...
    def get_velocities(self) -> NDArray[np.float64]: ...
    def set_velocities(self, velocities: ArrayLike) -> None: ...
    def get_charges(self) -> NDArray[np.float64]: ...
    def set_charges(self, charges: ArrayLike) -> None: ...
    def get_tags(self) -> NDArray[np.int32]: ...
    def set_tags(self, tags: Sequence[int]) -> None: ...
    def get_cell(self) -> Cell: ...
    def get_pbc(self) -> NDArray[np.bool_]: ...
    def set_array(self, name: str, data: ArrayLike) -> None: ...
    def get_array(self, name: str) -> NDArray[np.float64]: ...
    def array_names(self) -> list[str]: ...
    def get_potential_energy(self, force_consistent: bool = ...) -> float: ...
    def get_forces(self) -> NDArray[np.float64]: ...
    def get_stress(self) -> NDArray[np.float64]: ...
    def get_all_distances(self, mic: bool = ...) -> NDArray[np.float64]: ...
    def repeat(self, nx: int, ny: int, nz: int) -> Atoms: ...

class NeighborList:
    i: NDArray[np.int32]
    j: NDArray[np.int32]
    shifts: NDArray[np.int32]
    distances: NDArray[np.float64]
    def __len__(self) -> int: ...
    def coordination_numbers(self) -> NDArray[np.int32]: ...

def neighbor_list(atoms: Atoms, cutoff: float, full: bool = ...) -> NeighborList: ...
def read(path: str, index: int = ...) -> Atoms: ...
def read_frames(path: str) -> list[Atoms]: ...
def write(path: str, atoms: Atoms | Sequence[Atoms], append: bool = ...) -> None: ...
def append(path: str, atoms: Atoms) -> None: ...
def read_input(path: str) -> Any: ...
def to_ase(atoms: Atoms) -> Any: ...
def from_ase(atoms: Any) -> Atoms: ...

class LennardJones:
    call_count: int
    def __init__(
        self,
        *,
        epsilon: float = ...,
        sigma: float = ...,
        cutoff: float = ...,
        shift: bool = ...,
        skin: float = ...,
    ) -> None: ...
    def reset(self) -> None: ...

class VASP:
    def __init__(self, **parameters: Any) -> None: ...

class SIESTA:
    def __init__(self, **parameters: Any) -> None: ...

class QuantumEspresso:
    def __init__(self, **parameters: Any) -> None: ...

class ForceConstants:
    rows: int
    columns: int
    array: NDArray[np.float64]
    def block(self, i: int, j: int) -> NDArray[np.float64]: ...
    def acoustic_sum_violation(self) -> float: ...
    def apply_acoustic_sum_rule(self) -> None: ...
    def enforce_rotational_invariance(
        self,
        positions: ArrayLike,
        method: str = ...,
        max_iters: int = ...,
        tolerance: float = ...,
    ) -> dict[str, Any]: ...

class SupercellMap:
    atoms: Atoms
    transformation: NDArray[np.float64]
    unit_cell_size: int
    cell_count: int
    unit_cell_index: NDArray[np.int64]
    lattice_points: NDArray[np.int64]

class SymmetryOperation:
    rotation: NDArray[np.float64]
    translation: NDArray[np.float64]
    cartesian_rotation: NDArray[np.float64]
    atom_map: NDArray[np.int64]
    def is_pure_translation(self, tolerance: float = ...) -> bool: ...

class SymmetryDataset:
    operations: list[SymmetryOperation]
    point_group: list[NDArray[np.float64]]
    tolerance: float
    equivalent_atoms: NDArray[np.int64]
    independent_atoms: NDArray[np.int64]
    order: int
    def summary(self) -> str: ...

class Displacement:
    atom: int
    vector: NDArray[np.float64]

class PhononMesh:
    frequencies: NDArray[np.float64]
    weights: NDArray[np.int64]
    def dos(
        self,
        freq_min: float | None = ...,
        freq_max: float | None = ...,
        npts: int = ...,
        sigma: float = ...,
        smearing: str = ...,
    ) -> dict[str, Any]: ...
    def dos_tetrahedron(
        self,
        freq_min: float | None = ...,
        freq_max: float | None = ...,
        npts: int = ...,
    ) -> dict[str, Any]: ...
    def thermal_properties(
        self,
        temperatures: Sequence[float],
        cutoff_thz: float = ...,
    ) -> dict[str, Any]: ...

class Phonons:
    def compute_mesh(
        self,
        n1: int,
        n2: int,
        n3: int,
        with_eigenvectors: bool = ...,
    ) -> PhononMesh: ...
    def compute_ibz_mesh(
        self,
        n1: int,
        n2: int,
        n3: int,
        with_eigenvectors: bool = ...,
    ) -> PhononMesh: ...
    def auto_band_structure(
        self,
        path: str | None = ...,
        points: int = ...,
    ) -> dict[str, Any]: ...
    def group_velocities(self, q: ArrayLike) -> NDArray[np.float64]: ...
    def velocity_matrix(self, q: ArrayLike) -> dict[str, NDArray[np.complex128]]: ...
    def enforce_rotational_invariance(
        self,
        method: str = ...,
        max_iters: int = ...,
        tolerance: float = ...,
    ) -> dict[str, Any]: ...
    def modulate_mode(
        self,
        q: ArrayLike,
        band_index: int,
        amplitude: float,
        supercell: ArrayLike,
        phase: float = ...,
    ) -> Atoms: ...
    def amplitude_sweep(
        self,
        q: ArrayLike,
        band_index: int,
        amplitudes: Sequence[float],
        supercell: ArrayLike,
        phase: float = ...,
    ) -> list[tuple[float, Atoms]]: ...
    def rta_kappa_from_rates(
        self,
        mesh: PhononMesh,
        scattering_rates_thz: Sequence[Sequence[Sequence[float]]],
        temperatures_k: Sequence[float],
        cutoff_thz: float = ...,
    ) -> dict[str, Any]: ...
    def wigner_kappa_from_rates(
        self,
        mesh: PhononMesh,
        scattering_rates_thz: Sequence[Sequence[Sequence[float]]],
        temperatures_k: Sequence[float],
        cutoff_thz: float = ...,
    ) -> dict[str, Any]: ...
    def cumulative_kappa(
        self,
        mesh: PhononMesh,
        lifetimes_ps: Sequence[Sequence[float]],
        temperature_k: float,
        by: str = ...,
        cutoff_thz: float = ...,
        smearing_thz: float = ...,
        grid: Sequence[float] | None = ...,
    ) -> dict[str, Any]: ...
    def compute_thermal_conductivity(
        self,
        calculator: Any,
        mesh: tuple[int, int, int] | Sequence[int],
        temperatures_k: Sequence[float],
        method: str = ...,
        displacement: float = ...,
        cutoff: float | None = ...,
        smearing_thz: float = ...,
        tetrahedron: bool = ...,
        cutoff_thz: float = ...,
        boundary_length_m: float | None = ...,
    ) -> dict[str, Any]: ...
    def write_fc2(self, path: str) -> None: ...
    def write_fc2_binary(self, path: str) -> None: ...

def make_supercell(atoms: Atoms, transformation: int | ArrayLike) -> SupercellMap: ...
def find_symmetry(atoms: Atoms, tolerance: float = ...) -> SymmetryDataset: ...
def make_phonons(atoms: Atoms, source: Any = ..., **kwargs: Any) -> Phonons: ...
def fit_eos(
    volumes: Sequence[float],
    energies: Sequence[float],
    model: str = ...,
) -> dict[str, float]: ...
def mode_gruneisen(
    freqs_minus: Sequence[float],
    freqs_zero: Sequence[float],
    freqs_plus: Sequence[float],
    v_minus: float,
    v_zero: float,
    v_plus: float,
) -> NDArray[np.float64]: ...

class NeighborListCache:
    skin: float
    @property
    def rebuild_count(self) -> int: ...
    def __init__(self, skin: float = ...) -> None: ...
    def invalidate(self) -> None: ...
    def get_or_update(
        self,
        atoms: Atoms,
        cutoff: float,
        *,
        full: bool = ...,
        self_interaction: bool = ...,
        store_vectors: bool = ...,
        store_distances: bool = ...,
    ) -> tuple[Any, bool]: ...

class ExtxyzReader:
    def __init__(self, path: str) -> None: ...
    def size(self) -> int: ...
    def __len__(self) -> int: ...
    def rewind(self) -> None: ...
    def next_frame(self) -> Atoms | None: ...
    def at(self, index: int) -> Atoms: ...
    def __getitem__(self, index: int) -> Atoms: ...

class ExtxyzWriter:
    @property
    def frames_written(self) -> int: ...
    def __init__(self, path: str, *, precision: int = ..., append: bool = ...) -> None: ...
    def write(self, atoms: Atoms) -> None: ...
    def flush(self) -> None: ...

class SlurmConfig:
    def __init__(
        self,
        *,
        job_name: str = ...,
        partition: str | None = ...,
        account: str | None = ...,
        nodes: int = ...,
        ntasks_per_node: int = ...,
        cpus_per_task: int = ...,
        walltime: str = ...,
        modules: Sequence[str] | None = ...,
        extra_directives: Sequence[str] | None = ...,
    ) -> None: ...
    def render_script(self, command: str, label: str = ...) -> str: ...

class NacParameters:
    @property
    def factor(self) -> float: ...
    def __init__(
        self,
        born: Sequence[ArrayLike],
        dielectric: ArrayLike,
        *,
        mode: str = ...,
        thickness_a: float | None = ...,
        factor: float | None = ...,
    ) -> None: ...

class CollectiveVariable:
    @staticmethod
    def distance(i: int, j: int) -> CollectiveVariable: ...
    @staticmethod
    def bond_angle(i: int, j: int, k: int) -> CollectiveVariable: ...
    @staticmethod
    def coordination(
        i: int, targets: Sequence[int], r0: float, n: int = ..., m: int = ...
    ) -> CollectiveVariable: ...
    def evaluate(self, atoms: Atoms) -> tuple[float, NDArray[np.float64]]: ...

class UmbrellaBias:
    def __init__(self, cv: CollectiveVariable, target: float, spring_k: float) -> None: ...
    def evaluate(self, atoms: Atoms) -> tuple[float, float, NDArray[np.float64]]: ...

class MetadynamicsBias:
    @property
    def hill_count(self) -> int: ...
    def __init__(
        self,
        cv: CollectiveVariable,
        hill_height_ev: float,
        hill_width: float,
        stride: int = ...,
        temperature_k: float = ...,
        bias_factor: float | None = ...,
    ) -> None: ...
    def deposit(self, s: float) -> tuple[float, float, float]: ...
    def potential_and_deriv(self, s: float) -> tuple[float, float]: ...

class BiasCalculator:
    def __init__(self, base: Any, biases: Sequence[UmbrellaBias | MetadynamicsBias]) -> None: ...

def validate_workflow_yaml(text: str) -> str: ...
def read_force_constants(path: str) -> Any: ...
def read_force_constants_binary(path: str) -> Any: ...
def fit_eos(volumes: Sequence[float], energies: Sequence[float], model: str = ...) -> dict[str, float]: ...
def mode_gruneisen(
    freqs_minus: Sequence[float],
    freqs_zero: Sequence[float],
    freqs_plus: Sequence[float],
    v_minus: float,
    v_zero: float,
    v_plus: float,
) -> NDArray[np.float64]: ...
def compute_qha(
    volumes: Sequence[float],
    electronic_energies_ev: Sequence[float],
    free_energies_kj_mol: Sequence[Sequence[float]],
    heat_capacities_j_mol_k: Sequence[Sequence[float]],
    temperatures_k: Sequence[float],
    pressure_gpa: float = ...,
    model: str = ...,
) -> dict[str, Any]: ...
def wham_1d(
    windows: Sequence[tuple[UmbrellaBias, Sequence[float]]],
    temperature_k: float,
    bins: int,
    s_min: float,
    s_max: float,
    max_iters: int = ...,
    tolerance: float = ...,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

class CSVR:
    def __init__(self, *, tau: float = ..., seed: int = ...) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def samples_canonical(self) -> bool: ...
    @property
    def heat(self) -> float: ...

class CRescale:
    def __init__(
        self,
        *,
        tau: float = ...,
        compressibility: float = ...,
        max_strain: float = ...,
        seed: int = ...,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def samples_isobaric(self) -> bool: ...
    @property
    def compressibility(self) -> float: ...

class SpinHamiltonian:
    def __init__(
        self,
        moments_mub: Sequence[float],
        *,
        anisotropy_ev: Sequence[float] | None = ...,
        anisotropy_axis: Sequence[float] | None = ...,
        external_field_t: Sequence[float] | None = ...,
    ) -> None: ...
    def add_pair(
        self,
        i: int,
        j: int,
        j_ev: float,
        dmi_ev: Sequence[float] | None = ...,
    ) -> None: ...
    def energy_and_fields(
        self, spins: ArrayLike
    ) -> tuple[float, NDArray[np.float64]]: ...
    def run_llg(
        self,
        spins: ArrayLike,
        dt_fs: float,
        steps: int = ...,
        gilbert_alpha: float = ...,
    ) -> tuple[float, NDArray[np.float64]]: ...
    def run_gneb(
        self,
        initial: ArrayLike,
        final_spins: ArrayLike,
        n_images: int = ...,
        spring_ev: float = ...,
        climbing: bool = ...,
        fmax_ev: float = ...,
        max_steps: int = ...,
    ) -> dict[str, Any]: ...

def write_vtu(
    path: str,
    atoms: Atoms,
    vectors: ArrayLike | None = ...,
    vector_name: str = ...,
) -> None: ...
def write_cube(
    path: str,
    atoms: Atoms,
    values: ArrayLike,
    grid_shape: Sequence[int],
    origin: Sequence[float] = ...,
    comment: str = ...,
) -> None: ...
def write_bxsf(
    path: str,
    bands: Any,
    cell: Any,
    grid: Sequence[int],
    spin: int = ...,
) -> None: ...
def spme_evaluate(
    atoms: Atoms,
    charges: Sequence[float],
    cutoff: float = ...,
    alpha: float | None = ...,
    grid: Sequence[int] | None = ...,
    spline_order: int = ...,
) -> dict[str, Any]: ...
def run_dimer(
    atoms: Atoms,
    initial_mode: ArrayLike | None = ...,
    fmax: float = ...,
    max_steps: int = ...,
    dimer_separation: float = ...,
    max_step: float = ...,
    seed: int = ...,
) -> dict[str, Any]: ...
def run_ssneb(
    initial: Atoms,
    final_atoms: Atoms,
    images: int = ...,
    spring_constant: float = ...,
    pressure_ev_a3: float = ...,
    climbing: bool = ...,
    fmax: float = ...,
    max_steps: int = ...,
) -> dict[str, Any]: ...
def run_coupled_spin_lattice_dynamics(
    atoms: Atoms,
    bonds: Sequence[tuple[int, int, float, float, float]],
    timestep_fs: float = ...,
    steps: int = ...,
    gilbert_damping: float = ...,
    spin_substeps: int = ...,
    external_field_t: Sequence[float] = ...,
) -> dict[str, Any]: ...

from . import viz as viz

def __getattr__(name: str) -> Any: ...
