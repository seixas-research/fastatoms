pub mod topology {
    use std::collections::HashSet;

    use crate::core::atoms::Atoms;
    use crate::core::constraint::DistanceConstraint;
    use crate::core::elements::{covalent_radius, symbol_from_number};
    use crate::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
    use crate::error::{FastAtomsError, Result};

    /// Lennard-Jones parameters of one site, in eV and angstrom.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct LennardJonesSite {
        pub epsilon: f64,
        pub sigma: f64,
    }

    impl LennardJonesSite {
        pub const fn new(epsilon: f64, sigma: f64) -> Self {
            Self { epsilon, sigma }
        }

        pub fn interacts(&self) -> bool {
            self.epsilon > 0.0 && self.sigma > 0.0
        }
    }

    /// A group of atoms treated as one molecule.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Molecule {
        pub atoms: Vec<usize>,
        pub name: String,
    }

    /// Non-bonded parameters, molecules, rigid constraints, and exclusion pairs.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Topology {
        charges: Vec<f64>,
        epsilons: Vec<f64>,
        sigmas: Vec<f64>,
        molecules: Vec<Molecule>,
        constraints: Vec<DistanceConstraint>,
        exclusions: Vec<Vec<i32>>,
        excluded: Vec<(usize, usize)>,
    }

    impl Topology {
        pub fn new(natoms: usize) -> Self {
            Self {
                charges: vec![0.0; natoms],
                epsilons: vec![0.0; natoms],
                sigmas: vec![0.0; natoms],
                molecules: Vec::new(),
                constraints: Vec::new(),
                exclusions: vec![Vec::new(); natoms],
                excluded: Vec::new(),
            }
        }

        pub fn size(&self) -> usize {
            self.charges.len()
        }

        pub fn empty(&self) -> bool {
            self.charges.is_empty()
        }

        pub fn charges(&self) -> &[f64] {
            &self.charges
        }

        pub fn epsilons(&self) -> &[f64] {
            &self.epsilons
        }

        pub fn sigmas(&self) -> &[f64] {
            &self.sigmas
        }

        pub fn set_charge(&mut self, atom: usize, charge: f64) -> Result<()> {
            if atom >= self.charges.len() {
                return Err(FastAtomsError::forcefield(format!(
                    "topology: atom index {} is out of range for {} atoms",
                    atom,
                    self.charges.len()
                )));
            }
            self.charges[atom] = charge;
            Ok(())
        }

        pub fn set_charges(&mut self, charges: Vec<f64>) -> Result<()> {
            if charges.len() != self.charges.len() {
                return Err(FastAtomsError::forcefield(format!(
                    "topology: expected {} charges, got {}",
                    self.charges.len(),
                    charges.len()
                )));
            }
            self.charges = charges;
            Ok(())
        }

        pub fn set_lennard_jones(&mut self, atom: usize, site: LennardJonesSite) -> Result<()> {
            if atom >= self.epsilons.len() {
                return Err(FastAtomsError::forcefield(format!(
                    "topology: atom index {} is out of range for {} atoms",
                    atom,
                    self.epsilons.len()
                )));
            }
            if site.epsilon < 0.0 || site.sigma < 0.0 {
                return Err(FastAtomsError::forcefield(
                    "topology: epsilon and sigma must not be negative",
                ));
            }
            self.epsilons[atom] = site.epsilon;
            self.sigmas[atom] = site.sigma;
            Ok(())
        }

        pub fn molecules(&self) -> &[Molecule] {
            &self.molecules
        }

        pub fn constraints(&self) -> &[DistanceConstraint] {
            &self.constraints
        }

        pub fn add_molecule(&mut self, molecule: Molecule) -> Result<()> {
            for &atom in &molecule.atoms {
                if atom >= self.charges.len() {
                    return Err(FastAtomsError::forcefield(format!(
                        "topology: molecule refers to atom {}, which does not exist",
                        atom
                    )));
                }
            }
            self.molecules.push(molecule);
            Ok(())
        }

        pub fn add_constraint(&mut self, i: usize, j: usize, distance: f64) -> Result<()> {
            if i >= self.charges.len() || j >= self.charges.len() {
                return Err(FastAtomsError::forcefield(
                    "topology: constraint refers to an atom that does not exist",
                ));
            }
            if i == j {
                return Err(FastAtomsError::forcefield(
                    "topology: a constraint needs two different atoms",
                ));
            }
            if !(distance > 0.0) {
                return Err(FastAtomsError::forcefield(
                    "topology: a constrained distance must be positive",
                ));
            }
            self.constraints.push(DistanceConstraint {
                i,
                j,
                length: distance,
            });
            Ok(())
        }

        pub fn add_distance_constraint(&mut self, constraint: DistanceConstraint) -> Result<()> {
            self.add_constraint(constraint.i, constraint.j, constraint.length)
        }

        pub fn exclude(&mut self, i: usize, j: usize) {
            if i == j || i >= self.exclusions.len() || j >= self.exclusions.len() {
                return;
            }
            let insert_one = |exclusions: &mut Vec<Vec<i32>>, a: usize, b: usize| -> bool {
                let list = &mut exclusions[a];
                let value = b as i32;
                match list.binary_search(&value) {
                    Ok(_) => false,
                    Err(pos) => {
                        list.insert(pos, value);
                        true
                    }
                }
            };
            let inserted = insert_one(&mut self.exclusions, i, j);
            insert_one(&mut self.exclusions, j, i);
            if inserted {
                let pair = if i < j { (i, j) } else { (j, i) };
                if let Err(pos) = self.excluded.binary_search(&pair) {
                    self.excluded.insert(pos, pair);
                }
            }
        }

        pub fn exclude_pair(&mut self, i: usize, j: usize) -> Result<()> {
            if i >= self.exclusions.len() || j >= self.exclusions.len() {
                return Err(FastAtomsError::forcefield(
                    "topology: excluded pair refers to an atom that does not exist",
                ));
            }
            self.exclude(i, j);
            Ok(())
        }

        pub fn exclude_molecule(&mut self, molecule: &Molecule) -> Result<()> {
            for &atom in &molecule.atoms {
                if atom >= self.charges.len() {
                    return Err(FastAtomsError::forcefield(format!(
                        "topology: molecule refers to atom {}, which does not exist",
                        atom
                    )));
                }
            }
            for a in 0..molecule.atoms.len() {
                for b in (a + 1)..molecule.atoms.len() {
                    self.exclude(molecule.atoms[a], molecule.atoms[b]);
                }
            }
            Ok(())
        }

        pub fn exclude_within_molecules(&mut self) {
            let mut pairs = Vec::new();
            for molecule in &self.molecules {
                for a in 0..molecule.atoms.len() {
                    for b in (a + 1)..molecule.atoms.len() {
                        pairs.push((molecule.atoms[a], molecule.atoms[b]));
                    }
                }
            }
            for (i, j) in pairs {
                self.exclude(i, j);
            }
        }

        #[inline(always)]
        pub fn excluded(&self, i: usize, j: usize) -> bool {
            if i >= self.exclusions.len() {
                return false;
            }
            self.exclusions[i].binary_search(&(j as i32)).is_ok()
        }

        #[inline(always)]
        pub fn is_excluded(&self, i: usize, j: usize) -> bool {
            self.excluded(i, j)
        }

        pub fn excluded_pairs(&self) -> &[(usize, usize)] {
            &self.excluded
        }

        pub fn exclusion_count(&self) -> usize {
            self.excluded.len() * 2
        }

        pub fn net_charge(&self) -> f64 {
            self.charges.iter().sum()
        }

        pub fn sum_squared_charges(&self) -> f64 {
            self.charges.iter().map(|&q| q * q).sum()
        }

        pub fn largest_sigma(&self) -> f64 {
            let mut largest = 0.0f64;
            for i in 0..self.sigmas.len() {
                if self.epsilons[i] > 0.0 {
                    largest = largest.max(self.sigmas[i]);
                }
            }
            largest
        }

        pub fn validate(&self, atoms: &Atoms) -> Result<()> {
            if atoms.size() != self.size() {
                return Err(FastAtomsError::forcefield(format!(
                    "topology: built for {} atoms but the structure has {}; rebuild it after adding or removing atoms",
                    self.size(),
                    atoms.size()
                )));
            }
            for c in &self.constraints {
                if c.i >= self.size() || c.j >= self.size() {
                    return Err(FastAtomsError::forcefield(
                        "topology: a constraint refers to a missing atom",
                    ));
                }
            }
            Ok(())
        }

        pub fn to_string(&self) -> String {
            format!(
                "Topology({} atoms, {} molecules, {} constraints, {} excluded pairs, net charge {})",
                self.size(),
                self.molecules.len(),
                self.constraints.len(),
                self.excluded.len(),
                self.net_charge()
            )
        }
    }

    pub fn detect_molecules(atoms: &Atoms, scale: f64) -> Result<Vec<Molecule>> {
        if atoms.empty() {
            return Ok(Vec::new());
        }
        if !(scale > 0.0) {
            return Err(FastAtomsError::forcefield(
                "detect_molecules: the bond scale must be positive",
            ));
        }

        let n = atoms.size();
        let mut radii = Vec::with_capacity(n);
        let mut largest = 0.0f64;
        for &z in atoms.numbers() {
            let r = scale * covalent_radius(z)?;
            largest = largest.max(r);
            radii.push(r);
        }
        if !(largest > 0.0) {
            return Err(FastAtomsError::forcefield(
                "detect_molecules: no atom has a covalent radius to bond with",
            ));
        }

        let bonds = build_neighbor_list(
            atoms,
            &NeighborListOptions {
                per_atom_cutoffs: radii,
                full: false,
                store_vectors: false,
                store_distances: false,
                ..NeighborListOptions::default()
            },
        )?;

        let mut parent: Vec<usize> = (0..n).collect();
        let find = |parent: &mut [usize], mut x: usize| -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };

        for p in 0..bonds.size() {
            let a = find(&mut parent, bonds.i[p] as usize);
            let b = find(&mut parent, bonds.j[p] as usize);
            if a != b {
                parent[a] = b;
            }
        }

        let mut label = vec![usize::MAX; n];
        let mut molecules = Vec::new();
        for i in 0..n {
            let root = find(&mut parent, i);
            if label[root] == usize::MAX {
                label[root] = molecules.len();
                molecules.push(Molecule::default());
            }
            molecules[label[root]].atoms.push(i);
        }
        Ok(molecules)
    }

    #[allow(dead_code)]
    pub(crate) fn format_molecule_formula(atoms: &Atoms, indices: &[usize]) -> String {
        let mut out = String::new();
        for &idx in indices {
            out.push_str(symbol_from_number(atoms.number(idx)).unwrap_or("X"));
        }
        out
    }

    #[allow(dead_code)]
    pub(crate) fn _check_unique_indices(indices: &[usize]) -> bool {
        let set: HashSet<usize> = indices.iter().copied().collect();
        set.len() == indices.len()
    }
}

pub mod water {
    use rand::Rng;
    use rand_mt::Mt64;
    use std::f64::consts::PI;

    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::elements::{atomic_mass, symbol_from_number};
    use crate::core::units;
    use crate::core::vec3::{Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};
    use crate::forcefield::topology::{
        detect_molecules, LennardJonesSite, Molecule, Topology,
    };

    const DEGREE: f64 = PI / 180.0;
    const DEBYE_PER_E_ANGSTROM: f64 = 4.803204712570263;

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct WaterModel {
        pub name: &'static str,
        pub q_oxygen: f64,
        pub q_hydrogen: f64,
        pub epsilon_oxygen: f64,
        pub sigma_oxygen: f64,
        pub bond_length: f64,
        pub angle: f64,
        pub self_energy: f64,
        pub reference: &'static str,
    }

    impl WaterModel {
        pub fn hydrogen_distance(&self) -> f64 {
            2.0 * self.bond_length * (0.5 * self.angle * DEGREE).sin()
        }

        pub fn dipole_moment(&self) -> f64 {
            let half = 0.5 * self.angle * DEGREE;
            (2.0 * self.q_hydrogen * self.bond_length * half.cos()).abs() * DEBYE_PER_E_ANGSTROM
        }

        pub fn to_string(&self) -> String {
            format!(
                "WaterModel('{}', q_O={}, q_H={}, epsilon={} eV, sigma={} A, r_OH={} A, angle={} deg)",
                self.name,
                self.q_oxygen,
                self.q_hydrogen,
                self.epsilon_oxygen,
                self.sigma_oxygen,
                self.bond_length,
                self.angle
            )
        }
    }

    static WATER_MODELS: [WaterModel; 3] = [
        WaterModel {
            name: "spc",
            q_oxygen: -0.82,
            q_hydrogen: 0.41,
            epsilon_oxygen: 0.1554 * units::kcal_per_mol,
            sigma_oxygen: 3.166,
            bond_length: 1.0,
            angle: 109.47,
            self_energy: 0.0,
            reference: "Berendsen et al., Intermolecular Forces (1981) 331",
        },
        WaterModel {
            name: "spce",
            q_oxygen: -0.8476,
            q_hydrogen: 0.4238,
            epsilon_oxygen: 0.1553 * units::kcal_per_mol,
            sigma_oxygen: 3.166,
            bond_length: 1.0,
            angle: 109.47,
            // Berendsen, Grigera & Straatsma (1987): 5.22 kJ/mol (~1.25 kcal/mol)
            self_energy: 5.22 * units::kJ_per_mol,
            reference: "Berendsen, Grigera and Straatsma, J. Phys. Chem. 91 (1987) 6269",
        },
        WaterModel {
            name: "tip3p",
            q_oxygen: -0.834,
            q_hydrogen: 0.417,
            epsilon_oxygen: 0.1521 * units::kcal_per_mol,
            sigma_oxygen: 3.15061,
            bond_length: 0.9572,
            angle: 104.52,
            self_energy: 0.0,
            reference: "Jorgensen et al., J. Chem. Phys. 79 (1983) 926",
        },
    ];

    fn canonical(name: &str) -> String {
        name.chars()
            .filter(|&c| c != '-' && c != '_' && c != ' ' && c != '/')
            .map(|c| c.to_ascii_lowercase())
            .collect()
    }

    pub fn water_model(name: &str) -> Result<&'static WaterModel> {
        let key = canonical(name);
        for model in &WATER_MODELS {
            if canonical(model.name) == key {
                return Ok(model);
            }
        }
        let known: Vec<&str> = WATER_MODELS.iter().map(|m| m.name).collect();
        Err(FastAtomsError::forcefield(format!(
            "unknown water model '{}'; known models are {}",
            name,
            known.join(" ")
        )))
    }

    pub fn water_model_names() -> Vec<String> {
        let mut names: Vec<String> = WATER_MODELS.iter().map(|m| m.name.to_string()).collect();
        names.sort();
        names
    }

    pub fn water_molecule(model: &WaterModel, box_size: f64) -> Result<Atoms> {
        let mut atoms = Atoms::default();
        let half = 0.5 * model.angle * DEGREE;
        let x = model.bond_length * half.cos();
        let y = model.bond_length * half.sin();
        atoms.append(8, Vec3::new(0.0, 0.0, 0.0))?;
        atoms.append(1, Vec3::new(x, y, 0.0))?;
        atoms.append(1, Vec3::new(x, -y, 0.0))?;
        if box_size > 0.0 {
            atoms.set_cell(Cell::cubic(box_size), false)?;
            let centre = Vec3::new(0.5 * box_size, 0.5 * box_size, 0.5 * box_size);
            for i in 0..atoms.size() {
                atoms.set_position(i, atoms.position(i) + centre);
            }
        }
        Ok(atoms)
    }

    pub fn water_box(
        model: &WaterModel,
        molecules: i32,
        density: f64,
        seed: u64,
    ) -> Result<Atoms> {
        if molecules <= 0 {
            return Err(FastAtomsError::forcefield(
                "water_box: the number of molecules must be positive",
            ));
        }
        if !(density > 0.0) {
            return Err(FastAtomsError::forcefield(
                "water_box: the density must be positive",
            ));
        }

        let mut cells = 1i32;
        while 4 * cells * cells * cells < molecules {
            cells += 1;
        }
        let count = 4 * cells * cells * cells;

        let mass_per_molecule = atomic_mass(8)? + 2.0 * atomic_mass(1)?;
        let volume = (count as f64) * mass_per_molecule / (density / 1.66053906660);
        let side = volume.cbrt();
        let spacing = side / (cells as f64);

        let half = 0.5 * model.angle * DEGREE;
        let bond_x = model.bond_length * half.cos();
        let bond_y = model.bond_length * half.sin();

        let mut rng = Mt64::new(if seed == 0 { 20260830 } else { seed });
        let mut atoms = Atoms::default();
        atoms.reserve(3 * (count as usize));
        let basis = [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ];
        let two_pi = 2.0 * PI;

        for i in 0..cells {
            for j in 0..cells {
                for k in 0..cells {
                    for site in &basis {
                        let centre = Vec3::new(
                            (i as f64 + site[0]) * spacing,
                            (j as f64 + site[1]) * spacing,
                            (k as f64 + site[2]) * spacing,
                        );
                        let u1: f64 = rng.gen_range(0.0..1.0);
                        let u2: f64 = rng.gen_range(0.0..1.0);
                        let u3: f64 = rng.gen_range(0.0..1.0);
                        let s1 = (1.0 - u1).sqrt();
                        let s2 = u1.sqrt();
                        let qx = s1 * (two_pi * u2).sin();
                        let qy = s1 * (two_pi * u2).cos();
                        let qz = s2 * (two_pi * u3).sin();
                        let qw = s2 * (two_pi * u3).cos();

                        let rotation = Mat3::new(
                            1.0 - 2.0 * (qy * qy + qz * qz),
                            2.0 * (qx * qy - qz * qw),
                            2.0 * (qx * qz + qy * qw),
                            2.0 * (qx * qy + qz * qw),
                            1.0 - 2.0 * (qx * qx + qz * qz),
                            2.0 * (qy * qz - qx * qw),
                            2.0 * (qx * qz - qy * qw),
                            2.0 * (qy * qz + qx * qw),
                            1.0 - 2.0 * (qx * qx + qy * qy),
                        );

                        atoms.append(8, centre)?;
                        atoms.append(1, centre + rotation * Vec3::new(bond_x, bond_y, 0.0))?;
                        atoms.append(1, centre + rotation * Vec3::new(bond_x, -bond_y, 0.0))?;
                    }
                }
            }
        }

        atoms.set_cell(Cell::cubic(side), false)?;
        Ok(atoms)
    }

    pub fn water_topology(atoms: &Atoms, model: &WaterModel) -> Result<Topology> {
        if atoms.empty() {
            return Err(FastAtomsError::forcefield(
                "water_topology: the structure has no atoms",
            ));
        }

        let mut topology = Topology::new(atoms.size());
        let molecules = detect_molecules(atoms, 1.2)?;
        let hh = model.hydrogen_distance();

        for (idx, found) in molecules.into_iter().enumerate() {
            let mut oxygen = None;
            let mut hydrogens = Vec::new();
            for &atom in &found.atoms {
                let z = atoms.number(atom);
                if z == 8 {
                    oxygen = Some(atom);
                } else if z == 1 {
                    hydrogens.push(atom);
                }
            }
            if found.atoms.len() != 3 || hydrogens.len() != 2 || oxygen.is_none() {
                let mut elems = String::new();
                for &atom in &found.atoms {
                    elems.push_str(symbol_from_number(atoms.number(atom)).unwrap_or("X"));
                }
                return Err(FastAtomsError::forcefield(format!(
                    "water_topology: molecule {} has {} atoms ({}), but a rigid water model needs one oxygen and two hydrogens. Check the geometry, or build the topology yourself for a mixed system.",
                    idx + 1,
                    found.atoms.len(),
                    elems
                )));
            }
            let oxygen = oxygen.unwrap();
            topology.set_charge(oxygen, model.q_oxygen)?;
            topology.set_lennard_jones(
                oxygen,
                LennardJonesSite::new(model.epsilon_oxygen, model.sigma_oxygen),
            )?;
            for &hydrogen in &hydrogens {
                topology.set_charge(hydrogen, model.q_hydrogen)?;
                topology.set_lennard_jones(hydrogen, LennardJonesSite::new(0.0, 0.0))?;
            }

            topology.add_molecule(Molecule {
                atoms: vec![oxygen, hydrogens[0], hydrogens[1]],
                name: "water".to_string(),
            })?;

            topology.add_constraint(oxygen, hydrogens[0], model.bond_length)?;
            topology.add_constraint(oxygen, hydrogens[1], model.bond_length)?;
            topology.add_constraint(hydrogens[0], hydrogens[1], hh)?;
        }

        topology.exclude_within_molecules();
        Ok(topology)
    }
}

pub mod ewald {
    use rayon::prelude::*;

    use crate::core::atoms::Atoms;
    use crate::core::neighbor_list::NeighborList;
    use crate::core::units;
    use crate::core::vec3::{dot, Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};
    use crate::forcefield::topology::Topology;
    use crate::util::{erf, erfc};

    const TWO_PI: f64 = 6.283185307179586476925286766559;
    const SQRT_PI: f64 = 1.772453850905516027298167483341;

    fn reciprocal_cell(cell: &Mat3) -> Mat3 {
        let inv = cell.inverse();
        Mat3::new(
            TWO_PI * inv.m[0],
            TWO_PI * inv.m[3],
            TWO_PI * inv.m[6],
            TWO_PI * inv.m[1],
            TWO_PI * inv.m[4],
            TWO_PI * inv.m[7],
            TWO_PI * inv.m[2],
            TWO_PI * inv.m[5],
            TWO_PI * inv.m[8],
        )
    }

    fn cell_widths(cell: &Mat3) -> Vec3 {
        let rec = reciprocal_cell(cell);
        let mut widths = Vec3::default();
        for axis in 0..3 {
            let b = rec.row(axis);
            let norm = b.norm();
            widths[axis] = if norm > 0.0 { TWO_PI / norm } else { 0.0 };
        }
        widths
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct EwaldParameters {
        pub accuracy: f64,
        pub real_cutoff: f64,
        pub alpha: f64,
        pub kcutoff: f64,
    }

    impl Default for EwaldParameters {
        fn default() -> Self {
            Self {
                accuracy: 1.0e-6,
                real_cutoff: 0.0,
                alpha: 0.0,
                kcutoff: 0.0,
            }
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct EwaldEnergy {
        pub real: f64,
        pub reciprocal: f64,
        pub self_term: f64,
        pub excluded: f64,
    }

    impl EwaldEnergy {
        pub fn total(&self) -> f64 {
            self.real + self.reciprocal + self.self_term + self.excluded
        }

        pub fn to_string(&self) -> String {
            format!(
                "EwaldEnergy(real={}, reciprocal={}, self={}, excluded={}, total={} eV)",
                self.real,
                self.reciprocal,
                self.self_term,
                self.excluded,
                self.total()
            )
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct EwaldResult {
        pub energy: EwaldEnergy,
        pub forces: Vec<f64>,
        pub stress: [f64; 6],
    }

    impl Default for EwaldResult {
        fn default() -> Self {
            Self {
                energy: EwaldEnergy::default(),
                forces: Vec::new(),
                stress: [0.0; 6],
            }
        }
    }

    #[derive(Clone, Debug)]
    pub struct Ewald {
        parameters: EwaldParameters,
        alpha: f64,
        real_cutoff: f64,
        kcutoff: f64,
        kmax: [i32; 3],
        kvectors: Vec<Vec3>,
        kfactors: Vec<f64>,
        kindices: Vec<[i32; 3]>,
        prepared_cell: Mat3,
        prepared: bool,
    }

    impl Default for Ewald {
        fn default() -> Self {
            Self::new(EwaldParameters::default()).expect("default EwaldParameters are valid")
        }
    }

    impl Ewald {
        pub fn new(parameters: EwaldParameters) -> Result<Self> {
            if !(parameters.accuracy > 0.0) || parameters.accuracy >= 1.0 {
                return Err(FastAtomsError::forcefield(
                    "ewald: accuracy must be between 0 and 1",
                ));
            }
            if parameters.real_cutoff < 0.0 || parameters.alpha < 0.0 || parameters.kcutoff < 0.0 {
                return Err(FastAtomsError::forcefield(
                    "ewald: cutoffs and alpha must not be negative",
                ));
            }
            Ok(Self {
                parameters,
                alpha: 0.0,
                real_cutoff: 0.0,
                kcutoff: 0.0,
                kmax: [0, 0, 0],
                kvectors: Vec::new(),
                kfactors: Vec::new(),
                kindices: Vec::new(),
                prepared_cell: Mat3::default(),
                prepared: false,
            })
        }

        pub fn alpha(&self) -> f64 {
            self.alpha
        }

        pub fn real_cutoff(&self) -> f64 {
            self.real_cutoff
        }

        pub fn kcutoff(&self) -> f64 {
            self.kcutoff
        }

        pub fn kvector_count(&self) -> usize {
            self.kvectors.len()
        }

        pub fn kmax(&self) -> [i32; 3] {
            self.kmax
        }

        pub fn parameters(&self) -> &EwaldParameters {
            &self.parameters
        }

        pub fn prepared(&self) -> bool {
            self.prepared
        }

        pub fn prepare(&mut self, atoms: &Atoms) -> Result<()> {
            let cell = *atoms.cell().matrix();
            let pbc = atoms.pbc();
            if !(pbc[0] && pbc[1] && pbc[2]) {
                return Err(FastAtomsError::forcefield(
                    "ewald: the sum is defined for a fully periodic cell; this structure is periodic in fewer than three directions",
                ));
            }
            if !atoms.cell().is_invertible() {
                return Err(FastAtomsError::forcefield(
                    "ewald: the cell is singular, so there is no reciprocal lattice",
                ));
            }
            if self.prepared && cell == self.prepared_cell {
                return Ok(());
            }

            let widths = cell_widths(&cell);
            let smallest = widths.x.min(widths.y).min(widths.z);

            if !self.prepared {
                self.real_cutoff = if self.parameters.real_cutoff > 0.0 {
                    self.parameters.real_cutoff
                } else {
                    (0.5 * smallest).min(10.0)
                };
                if !(self.real_cutoff > 0.0) {
                    return Err(FastAtomsError::forcefield(
                        "ewald: could not choose a real-space cutoff for this cell",
                    ));
                }

                let delta = self.parameters.accuracy;
                self.alpha = if self.parameters.alpha > 0.0 {
                    self.parameters.alpha
                } else {
                    (-(2.0 * delta).ln()).sqrt() / self.real_cutoff
                };

                self.kcutoff = if self.parameters.kcutoff > 0.0 {
                    self.parameters.kcutoff
                } else {
                    2.0 * self.alpha * (-delta.ln()).sqrt()
                };
            }

            self.build_kvectors(&cell)?;
            self.prepared_cell = cell;
            self.prepared = true;
            Ok(())
        }

        fn build_kvectors(&mut self, cell: &Mat3) -> Result<()> {
            let reciprocal = reciprocal_cell(cell);
            let volume = cell.determinant().abs();
            if !(volume > 0.0) {
                return Err(FastAtomsError::forcefield(
                    "ewald: the cell has no volume",
                ));
            }

            let widths = cell_widths(cell);
            for axis in 0..3 {
                let spacing = TWO_PI / widths[axis];
                self.kmax[axis] = 1.max((self.kcutoff / spacing).ceil() as i32);
            }

            self.kvectors.clear();
            self.kfactors.clear();
            self.kindices.clear();

            let kcut2 = self.kcutoff * self.kcutoff;
            let quarter_inv_alpha2 = 1.0 / (4.0 * self.alpha * self.alpha);
            let b0 = reciprocal.row(0);
            let b1 = reciprocal.row(1);
            let b2 = reciprocal.row(2);

            for n1 in 0..=self.kmax[0] {
                let n2_start = if n1 == 0 { 0 } else { -self.kmax[1] };
                for n2 in n2_start..=self.kmax[1] {
                    let n3_start = if n1 == 0 && n2 == 0 { 1 } else { -self.kmax[2] };
                    for n3 in n3_start..=self.kmax[2] {
                        let k = b0 * (n1 as f64) + b1 * (n2 as f64) + b2 * (n3 as f64);
                        let k2 = k.norm2();
                        if k2 <= 0.0 || k2 > kcut2 {
                            continue;
                        }
                        self.kvectors.push(k);
                        self.kfactors.push((-k2 * quarter_inv_alpha2).exp() / k2);
                        self.kindices.push([n1, n2, n3]);
                    }
                }
            }
            Ok(())
        }

        /// Kolafa–Perram (1992) RMS force error estimate in `eV/Å`
        /// (both real and reciprocal terms have consistent dimensions `eV/Å`).
        pub fn estimated_error(&self, topology: &Topology, volume: f64) -> f64 {
            let charges = topology.charges();
            let charge_squared: f64 = charges.iter().map(|&q| q * q).sum();
            let n = charges.len() as f64;
            if n <= 0.0 || !(volume > 0.0) || !self.prepared || !(charge_squared > 0.0) {
                return 0.0;
            }
            let q_rms = (charge_squared / n).sqrt();
            let a = self.alpha;
            let rc = self.real_cutoff;
            let kc = self.kcutoff;
            let real = 2.0 * q_rms * (-a * a * rc * rc).exp() / (rc * volume).sqrt();
            let reciprocal = 2.0 * a * (2.0 / (std::f64::consts::PI * kc * volume)).sqrt()
                * q_rms
                * (-kc * kc / (4.0 * a * a)).exp();
            units::coulomb * (real + reciprocal)
        }

        pub fn compute(
            &mut self,
            atoms: &Atoms,
            topology: &Topology,
            pairs: &NeighborList,
            need_forces: bool,
            need_stress: bool,
        ) -> Result<EwaldResult> {
            self.prepare(atoms)?;
            topology.validate(atoms)?;

            let n = atoms.size();
            let charges = topology.charges();
            let cell = *atoms.cell().matrix();
            let volume = cell.determinant().abs();
            let positions = atoms.positions();

            let mut result = EwaldResult::default();
            if need_forces {
                result.forces.resize(3 * n, 0.0);
            }
            let mut virial = [0.0f64; 9];

            // Real space
            {
                let cutoff_squared = self.real_cutoff * self.real_cutoff;
                let two_alpha_over_sqrt_pi = 2.0 * self.alpha / SQRT_PI;
                let mut energy = 0.0;

                for p in 0..pairs.size() {
                    let i = pairs.i[p] as usize;
                    let j = pairs.j[p] as usize;
                    if pairs.full && i > j {
                        continue;
                    }
                    let s0 = pairs.shifts[3 * p];
                    let s1 = pairs.shifts[3 * p + 1];
                    let s2 = pairs.shifts[3 * p + 2];
                    let home_cell = s0 == 0 && s1 == 0 && s2 == 0;
                    if i == j && home_cell {
                        continue;
                    }
                    if home_cell && topology.excluded(i, j) {
                        continue;
                    }
                    let qq = charges[i] * charges[j];
                    if qq == 0.0 {
                        continue;
                    }

                    let sf0 = s0 as f64;
                    let sf1 = s1 as f64;
                    let sf2 = s2 as f64;
                    let sx = sf0 * cell.m[0] + sf1 * cell.m[3] + sf2 * cell.m[6];
                    let sy = sf0 * cell.m[1] + sf1 * cell.m[4] + sf2 * cell.m[7];
                    let sz = sf0 * cell.m[2] + sf1 * cell.m[5] + sf2 * cell.m[8];
                    let dx = positions[3 * j] + sx - positions[3 * i];
                    let dy = positions[3 * j + 1] + sy - positions[3 * i + 1];
                    let dz = positions[3 * j + 2] + sz - positions[3 * i + 2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 > cutoff_squared || r2 <= 0.0 {
                        continue;
                    }

                    let r = r2.sqrt();
                    let alpha_r = self.alpha * r;
                    let erfc_term = erfc(alpha_r);
                    let prefactor = units::coulomb * qq;
                    let weight = if pairs.full && i == j { 0.5 } else { 1.0 };
                    energy += weight * prefactor * erfc_term / r;

                    if need_forces || need_stress {
                        let magnitude = weight
                            * prefactor
                            * (erfc_term / r + two_alpha_over_sqrt_pi * (-alpha_r * alpha_r).exp())
                            / r2;
                        if need_forces {
                            result.forces[3 * i] -= magnitude * dx;
                            result.forces[3 * i + 1] -= magnitude * dy;
                            result.forces[3 * i + 2] -= magnitude * dz;
                            result.forces[3 * j] += magnitude * dx;
                            result.forces[3 * j + 1] += magnitude * dy;
                            result.forces[3 * j + 2] += magnitude * dz;
                        }
                        if need_stress {
                            let d = [dx, dy, dz];
                            for a in 0..3 {
                                for b in 0..3 {
                                    virial[3 * a + b] -= magnitude * d[a] * d[b];
                                }
                            }
                        }
                    }
                }
                result.energy.real = energy;
            }

            // Self energy
            {
                let charge_squared: f64 = charges.iter().map(|&q| q * q).sum();
                result.energy.self_term = -units::coulomb * self.alpha / SQRT_PI * charge_squared;
            }

            // Excluded pairs (home-cell image)
            {
                let two_alpha_over_sqrt_pi = 2.0 * self.alpha / SQRT_PI;
                let mut energy = 0.0;
                let inverse = cell.inverse();
                for &(i, j) in topology.excluded_pairs() {
                    let qq = charges[i] * charges[j];
                    if qq == 0.0 {
                        continue;
                    }
                    let d_raw = Vec3::new(
                        positions[3 * j] - positions[3 * i],
                        positions[3 * j + 1] - positions[3 * i + 1],
                        positions[3 * j + 2] - positions[3 * i + 2],
                    );
                    let mut frac = d_raw * inverse;
                    frac.x -= frac.x.round();
                    frac.y -= frac.y.round();
                    frac.z -= frac.z.round();
                    let d = frac * cell;

                    let r2 = d.norm2();
                    if !(r2 > 0.0) {
                        continue;
                    }
                    let r = r2.sqrt();
                    let alpha_r = self.alpha * r;
                    let prefactor = units::coulomb * qq;
                    let erf_term = erf(alpha_r);
                    energy -= prefactor * erf_term / r;

                    if need_forces || need_stress {
                        let magnitude = -prefactor
                            * (erf_term / r - two_alpha_over_sqrt_pi * (-alpha_r * alpha_r).exp())
                            / r2;
                        if need_forces {
                            result.forces[3 * i] -= magnitude * d.x;
                            result.forces[3 * i + 1] -= magnitude * d.y;
                            result.forces[3 * i + 2] -= magnitude * d.z;
                            result.forces[3 * j] += magnitude * d.x;
                            result.forces[3 * j + 1] += magnitude * d.y;
                            result.forces[3 * j + 2] += magnitude * d.z;
                        }
                        if need_stress {
                            let comp = [d.x, d.y, d.z];
                            for a in 0..3 {
                                for b in 0..3 {
                                    virial[3 * a + b] -= magnitude * comp[a] * comp[b];
                                }
                            }
                        }
                    }
                }
                result.energy.excluded = energy;
            }

            // Reciprocal space
            if !self.kvectors.is_empty() {
                let nk = self.kvectors.len();
                let reciprocal = reciprocal_cell(&cell);
                let extent = self.kmax;
                let stride0 = extent[0] as usize + 1;
                let stride1 = 2 * extent[1] as usize + 1;
                let stride2 = 2 * extent[2] as usize + 1;

                let mut ex_re = vec![0.0f64; n * stride0];
                let mut ex_im = vec![0.0f64; n * stride0];
                let mut ey_re = vec![0.0f64; n * stride1];
                let mut ey_im = vec![0.0f64; n * stride1];
                let mut ez_re = vec![0.0f64; n * stride2];
                let mut ez_im = vec![0.0f64; n * stride2];

                let b0 = reciprocal.row(0);
                let b1 = reciprocal.row(1);
                let b2 = reciprocal.row(2);

                let fill_symmetric = |re: &mut [f64],
                                      im: &mut [f64],
                                      i: usize,
                                      stride: usize,
                                      limit: i32,
                                      theta: f64| {
                    let centre = i * stride + limit as usize;
                    re[centre] = 1.0;
                    im[centre] = 0.0;
                    if limit >= 1 {
                        re[centre + 1] = theta.cos();
                        im[centre + 1] = theta.sin();
                        re[centre - 1] = re[centre + 1];
                        im[centre - 1] = -im[centre + 1];
                    }
                    for m in 2..=limit {
                        let up = centre + m as usize;
                        re[up] = re[up - 1] * re[centre + 1] - im[up - 1] * im[centre + 1];
                        im[up] = im[up - 1] * re[centre + 1] + re[up - 1] * im[centre + 1];
                        let down = centre - m as usize;
                        re[down] = re[up];
                        im[down] = -im[up];
                    }
                };

                for i in 0..n {
                    let r = Vec3::load(&positions[3 * i..3 * i + 3]);
                    let t0 = dot(b0, r);
                    let t1 = dot(b1, r);
                    let t2 = dot(b2, r);

                    let base0 = i * stride0;
                    ex_re[base0] = 1.0;
                    ex_im[base0] = 0.0;
                    if extent[0] >= 1 {
                        ex_re[base0 + 1] = t0.cos();
                        ex_im[base0 + 1] = t0.sin();
                    }
                    for m in 2..=extent[0] {
                        let k = base0 + m as usize;
                        ex_re[k] = ex_re[k - 1] * ex_re[base0 + 1] - ex_im[k - 1] * ex_im[base0 + 1];
                        ex_im[k] = ex_im[k - 1] * ex_re[base0 + 1] + ex_re[k - 1] * ex_im[base0 + 1];
                    }
                    fill_symmetric(&mut ey_re, &mut ey_im, i, stride1, extent[1], t1);
                    fill_symmetric(&mut ez_re, &mut ez_im, i, stride2, extent[2], t2);
                }

                let energy_prefactor = TWO_PI * units::coulomb / volume;
                let quarter_inv_alpha2 = 1.0 / (4.0 * self.alpha * self.alpha);
                let nthreads = if nk >= 64 {
                    rayon::current_num_threads().max(1).min(nk)
                } else {
                    1
                };
                let chunk = nk.div_ceil(nthreads);

                struct RecipAcc {
                    energy: f64,
                    forces: Vec<f64>,
                    virial: [f64; 9],
                }

                let partials: Vec<RecipAcc> = (0..nthreads)
                    .into_par_iter()
                    .map(|tid| {
                        let begin = nk.min(tid * chunk);
                        let end = nk.min(begin + chunk);
                        let mut cos_kr = vec![0.0f64; n];
                        let mut sin_kr = vec![0.0f64; n];
                        let mut acc = RecipAcc {
                            energy: 0.0,
                            forces: if need_forces {
                                vec![0.0f64; 3 * n]
                            } else {
                                Vec::new()
                            },
                            virial: [0.0f64; 9],
                        };

                        for k_index in begin..end {
                            let indices = self.kindices[k_index];
                            let ox = indices[0] as usize;
                            let oy = (indices[1] + extent[1]) as usize;
                            let oz = (indices[2] + extent[2]) as usize;

                            let mut structure_re = 0.0;
                            let mut structure_im = 0.0;
                            for i in 0..n {
                                let xr = ex_re[i * stride0 + ox];
                                let xi = ex_im[i * stride0 + ox];
                                let yr = ey_re[i * stride1 + oy];
                                let yi = ey_im[i * stride1 + oy];
                                let zr = ez_re[i * stride2 + oz];
                                let zi = ez_im[i * stride2 + oz];

                                let xy_re = xr * yr - xi * yi;
                                let xy_im = xr * yi + xi * yr;
                                let c = xy_re * zr - xy_im * zi;
                                let s = xy_re * zi + xy_im * zr;

                                cos_kr[i] = c;
                                sin_kr[i] = s;
                                structure_re += charges[i] * c;
                                structure_im += charges[i] * s;
                            }

                            let factor = self.kfactors[k_index];
                            let mag2 = structure_re * structure_re + structure_im * structure_im;
                            acc.energy += 2.0 * energy_prefactor * factor * mag2;

                            if need_forces {
                                let k = self.kvectors[k_index];
                                let scale = 4.0 * energy_prefactor * factor;
                                for i in 0..n {
                                    let weight = scale
                                        * charges[i]
                                        * (structure_re * sin_kr[i] - structure_im * cos_kr[i]);
                                    acc.forces[3 * i] += weight * k.x;
                                    acc.forces[3 * i + 1] += weight * k.y;
                                    acc.forces[3 * i + 2] += weight * k.z;
                                }
                            }

                            if need_stress {
                                let k = self.kvectors[k_index];
                                let common = 2.0 * energy_prefactor * factor * mag2;
                                let coefficient = 2.0 * (1.0 / k.norm2() + quarter_inv_alpha2);
                                let comp = [k.x, k.y, k.z];
                                for a in 0..3 {
                                    for b in 0..3 {
                                        let delta = if a == b { 1.0 } else { 0.0 };
                                        acc.virial[3 * a + b] +=
                                            common * (coefficient * comp[a] * comp[b] - delta);
                                    }
                                }
                            }
                        }
                        acc
                    })
                    .collect();

                for part in partials {
                    result.energy.reciprocal += part.energy;
                    if need_forces {
                        for (dst, &src) in result.forces.iter_mut().zip(part.forces.iter()) {
                            *dst += src;
                        }
                    }
                    if need_stress {
                        for (dst, &src) in virial.iter_mut().zip(part.virial.iter()) {
                            *dst += src;
                        }
                    }
                }
            }

            // Neutralizing uniform background plasma term for non-zero net charge:
            // E_bg = -(π k_e / (2 α² V)) Q_tot²,  σ_bg,αα = (1/V) ∂E_bg/∂ε_αα = -E_bg / V.
            let net_q: f64 = charges.iter().copied().sum();
            if net_q.abs() > 1e-12 {
                let e_bg = -0.5 * std::f64::consts::PI * units::coulomb * net_q * net_q
                    / (self.alpha * self.alpha * volume);
                result.energy.self_term += e_bg;
                if need_stress {
                    for a in 0..3 {
                        virial[3 * a + a] -= e_bg;
                    }
                }
            }

            // Yeh–Berkowitz (1999) EW3DC 2D slab dipole correction when exactly
            // two axes are periodic and one axis is non-periodic (e.g. [true, true, false]):
            // E_slab = (2π k_e / V) M_n²,  F_i = -(4π k_e / V) q_i M_n n̂.
            let pbc = atoms.cell().pbc();
            let n_periodic = pbc.iter().filter(|&&b| b).count();
            if n_periodic == 2 {
                let non_p_axis = pbc.iter().position(|&b| !b).unwrap();
                let a1 = cell.row((non_p_axis + 1) % 3);
                let a2 = cell.row((non_p_axis + 2) % 3);
                let n_hat = a1.cross(a2).normalized();
                let mut m_n = 0.0;
                for i in 0..n {
                    let r = Vec3::load(&positions[3 * i..3 * i + 3]);
                    m_n += charges[i] * dot(r, n_hat);
                }
                let e_slab = TWO_PI * units::coulomb * m_n * m_n / volume;
                result.energy.reciprocal += e_slab;
                if need_forces {
                    let pref = -2.0 * TWO_PI * units::coulomb * m_n / volume;
                    for i in 0..n {
                        let f_i = n_hat * (pref * charges[i]);
                        result.forces[3 * i] += f_i.x;
                        result.forces[3 * i + 1] += f_i.y;
                        result.forces[3 * i + 2] += f_i.z;
                    }
                }
                if need_stress {
                    // ∂E_slab / ∂ε_ab = -E_slab δ_ab + 2 E_slab n_a n_b
                    let nv = [n_hat.x, n_hat.y, n_hat.z];
                    for a in 0..3 {
                        for b in 0..3 {
                            let delta = if a == b { 1.0 } else { 0.0 };
                            virial[3 * a + b] += e_slab * (2.0 * nv[a] * nv[b] - delta);
                        }
                    }
                }
            }

            if need_stress {
                let inv_vol = 1.0 / volume;
                result.stress = [
                    inv_vol * virial[0],
                    inv_vol * virial[4],
                    inv_vol * virial[8],
                    inv_vol * 0.5 * (virial[5] + virial[7]),
                    inv_vol * 0.5 * (virial[2] + virial[6]),
                    inv_vol * 0.5 * (virial[1] + virial[3]),
                ];
            }
            Ok(result)
        }

        pub fn to_string(&self) -> String {
            format!(
                "Ewald(alpha={} 1/A, real_cutoff={} A, kcutoff={} 1/A, {} k-vectors)",
                self.alpha,
                self.real_cutoff,
                self.kcutoff,
                self.kvectors.len()
            )
        }
    }
}

pub mod forcefield {
    use std::f64::consts::PI;

    use crate::calculators::calculator::{Calculator, CalculatorState};
    use crate::calculators::results::Property;
    use crate::core::atoms::Atoms;
    use crate::core::constraint::DistanceConstraint;
    use crate::core::neighbor_list::{build_neighbor_list, NeighborList, NeighborListOptions};
    use crate::error::{FastAtomsError, Result};
    use crate::forcefield::ewald::{Ewald, EwaldEnergy, EwaldParameters};
    use crate::forcefield::topology::Topology;
    use crate::forcefield::water::{water_model, water_topology, WaterModel};
    use crate::io::parameters::Value;

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct EnergyBreakdown {
        pub lennard_jones: f64,
        pub lennard_jones_tail: f64,
        pub coulomb: EwaldEnergy,
        pub self_term: f64,
    }

    impl EnergyBreakdown {
        pub fn total(&self) -> f64 {
            self.lennard_jones + self.lennard_jones_tail + self.coulomb.total() + self.self_term
        }

        pub fn to_string(&self) -> String {
            let mut out = format!("EnergyBreakdown(lennard_jones={}", self.lennard_jones);
            if self.lennard_jones_tail != 0.0 {
                out.push_str(&format!(", tail={}", self.lennard_jones_tail));
            }
            out.push_str(&format!(", coulomb={}", self.coulomb.total()));
            if self.self_term != 0.0 {
                out.push_str(&format!(", self={}", self.self_term));
            }
            out.push_str(&format!(", total={} eV)", self.total()));
            out
        }
    }

    #[derive(Clone, Debug)]
    pub struct ForcefieldCalculator {
        state: CalculatorState,
        topology: Topology,
        model: Option<&'static WaterModel>,
        ewald: Ewald,
        breakdown: EnergyBreakdown,
        cutoff: f64,
        prepared: bool,
        periodic: bool,
        prepared_size: usize,
        tail_u_coeff: f64,
        tail_p_coeff: f64,
        tail_cached_cutoff: f64,
    }

    impl Default for ForcefieldCalculator {
        fn default() -> Self {
            Self::new(Value::empty_map()).expect("empty map is valid")
        }
    }

    impl ForcefieldCalculator {
        pub fn new(parameters: Value) -> Result<Self> {
            Ok(Self {
                state: CalculatorState::new(parameters)?,
                topology: Topology::default(),
                model: None,
                ewald: Ewald::default(),
                breakdown: EnergyBreakdown::default(),
                cutoff: 0.0,
                prepared: false,
                periodic: true,
                prepared_size: 0,
                tail_u_coeff: 0.0,
                tail_p_coeff: 0.0,
                tail_cached_cutoff: -1.0,
            })
        }

        pub fn with_topology(topology: Topology, parameters: Value) -> Result<Self> {
            let mut calc = Self::new(parameters)?;
            calc.set_topology(topology);
            Ok(calc)
        }

        pub fn topology(&self) -> Result<&Topology> {
            if self.topology.empty() {
                return Err(FastAtomsError::forcefield(
                    "forcefield: no topology yet; evaluate a structure or call prepare() first",
                ));
            }
            Ok(&self.topology)
        }

        pub fn set_topology(&mut self, topology: Topology) {
            self.prepared_size = topology.size();
            self.topology = topology;
            self.model = None;
            self.prepared = true;
            self.tail_cached_cutoff = -1.0;
            self.state.reset();
        }

        pub fn model(&self) -> Option<&'static WaterModel> {
            self.model
        }

        pub fn ewald(&self) -> &Ewald {
            &self.ewald
        }

        pub fn breakdown(&self) -> &EnergyBreakdown {
            &self.breakdown
        }

        pub fn cutoff(&self) -> f64 {
            self.cutoff
        }

        pub fn constraints(&self) -> Result<&[DistanceConstraint]> {
            Ok(self.topology()?.constraints())
        }

        pub fn prepare(&mut self, atoms: &Atoms) -> Result<()> {
            if !self.prepared || self.prepared_size != atoms.size() {
                if let Ok(model_name) = self.parameter("model").as_string() {
                    let m = water_model(model_name)?;
                    self.model = Some(m);
                    self.topology = water_topology(atoms, m)?;
                } else if self.topology.empty() || self.prepared_size != atoms.size() {
                    return Err(FastAtomsError::forcefield(
                        "forcefield: set 'model' to a water model (spc, spce, tip3p) or supply a topology with set_topology()",
                    ));
                }
                self.prepared = true;
                self.prepared_size = atoms.size();
            }

            self.periodic = atoms.cell().any_pbc() && atoms.cell().is_invertible();
            if !self.periodic {
                let requested = self.parameter("cutoff").value_or_f64(0.0)?;
                if requested > 0.0 {
                    self.cutoff = requested;
                } else {
                    let mut extent = 0.0f64;
                    let centre = atoms.center_of_mass();
                    for i in 0..atoms.size() {
                        extent = extent.max((atoms.position(i) - centre).norm());
                    }
                    self.cutoff = (2.0 * extent + 1.0).max(1.0);
                }
                return Ok(());
            }

            if !self.ewald.prepared() {
                let ewald_parameters = EwaldParameters {
                    accuracy: self.parameter("accuracy").value_or_f64(1.0e-6)?,
                    real_cutoff: self.parameter("cutoff").value_or_f64(0.0)?,
                    alpha: self.parameter("alpha").value_or_f64(0.0)?,
                    kcutoff: self.parameter("kcutoff").value_or_f64(0.0)?,
                };
                self.ewald = Ewald::new(ewald_parameters)?;
            }
            self.ewald.prepare(atoms)?;
            self.cutoff = self.ewald.real_cutoff();
            Ok(())
        }

        fn direct_coulomb(
            &self,
            atoms: &Atoms,
            pairs: &NeighborList,
            forces: &mut [f64],
            need_forces: bool,
        ) -> EwaldEnergy {
            let charges = self.topology.charges();
            let positions = atoms.positions();
            let mut energy = EwaldEnergy::default();

            for p in 0..pairs.size() {
                let i = pairs.i[p] as usize;
                let j = pairs.j[p] as usize;
                if (pairs.full && i >= j) || i == j || self.topology.excluded(i, j) {
                    continue;
                }
                let qq = charges[i] * charges[j];
                if qq == 0.0 {
                    continue;
                }
                let dx = positions[3 * j] - positions[3 * i];
                let dy = positions[3 * j + 1] - positions[3 * i + 1];
                let dz = positions[3 * j + 2] - positions[3 * i + 2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if !(r2 > 0.0) {
                    continue;
                }
                let r = r2.sqrt();
                let prefactor = crate::core::units::coulomb * qq;
                energy.real += prefactor / r;
                if need_forces {
                    let magnitude = prefactor / (r2 * r);
                    forces[3 * i] -= magnitude * dx;
                    forces[3 * i + 1] -= magnitude * dy;
                    forces[3 * i + 2] -= magnitude * dz;
                    forces[3 * j] += magnitude * dx;
                    forces[3 * j + 1] += magnitude * dy;
                    forces[3 * j + 2] += magnitude * dz;
                }
            }
            energy
        }

        fn resolve_shift_and_tail(&self) -> Result<(bool, bool)> {
            let shift_param = self.parameter("shift");
            let tail_param = self.parameter("tail");
            match (shift_param.is_null(), tail_param.is_null()) {
                // Default: continuous shifted LJ (no cutoff jump for O(dt^2) NVE conservation).
                (true, true) => Ok((true, false)),
                (false, true) => {
                    let s = shift_param.value_or_bool(true)?;
                    Ok((s, !s))
                }
                (true, false) => {
                    let t = tail_param.value_or_bool(false)?;
                    Ok((!t, t))
                }
                (false, false) => Ok((
                    shift_param.value_or_bool(true)?,
                    tail_param.value_or_bool(false)?,
                )),
            }
        }

        fn lennard_jones(
            &mut self,
            atoms: &Atoms,
            pairs: &NeighborList,
            shift: bool,
            need_forces: bool,
            need_stress: bool,
            forces: &mut [f64],
            virial: &mut [f64; 9],
        ) -> Result<()> {
            let epsilons = self.topology.epsilons();
            let sigmas = self.topology.sigmas();
            let positions = atoms.positions();
            let cell = atoms.cell().matrix();
            let cutoff_squared = self.cutoff * self.cutoff;

            let mut energy = 0.0;
            for p in 0..pairs.size() {
                let i = pairs.i[p] as usize;
                let j = pairs.j[p] as usize;
                if pairs.full && i > j {
                    continue;
                }
                let epsilon_i = epsilons[i];
                let epsilon_j = epsilons[j];
                if epsilon_i <= 0.0 || epsilon_j <= 0.0 {
                    continue;
                }
                let s0 = pairs.shifts[3 * p];
                let s1 = pairs.shifts[3 * p + 1];
                let s2 = pairs.shifts[3 * p + 2];
                let home_cell = s0 == 0 && s1 == 0 && s2 == 0;
                if i == j && home_cell {
                    continue;
                }
                if home_cell && self.topology.excluded(i, j) {
                    continue;
                }

                let sf0 = s0 as f64;
                let sf1 = s1 as f64;
                let sf2 = s2 as f64;
                let sx = sf0 * cell.m[0] + sf1 * cell.m[3] + sf2 * cell.m[6];
                let sy = sf0 * cell.m[1] + sf1 * cell.m[4] + sf2 * cell.m[7];
                let sz = sf0 * cell.m[2] + sf1 * cell.m[5] + sf2 * cell.m[8];
                let dx = positions[3 * j] + sx - positions[3 * i];
                let dy = positions[3 * j + 1] + sy - positions[3 * i + 1];
                let dz = positions[3 * j + 2] + sz - positions[3 * i + 2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > cutoff_squared || !(r2 > 0.0) {
                    continue;
                }

                let sigma_ij = 0.5 * (sigmas[i] + sigmas[j]);
                let epsilon_ij = (epsilon_i * epsilon_j).sqrt();
                let ratio2 = sigma_ij * sigma_ij / r2;
                let ratio6 = ratio2 * ratio2 * ratio2;
                let ratio12 = ratio6 * ratio6;
                let weight = if pairs.full && i == j { 0.5 } else { 1.0 };

                let offset = if shift {
                    let cut2 = sigma_ij * sigma_ij / cutoff_squared;
                    let cut6 = cut2 * cut2 * cut2;
                    4.0 * epsilon_ij * (cut6 * cut6 - cut6)
                } else {
                    0.0
                };
                energy += weight * (4.0 * epsilon_ij * (ratio12 - ratio6) - offset);

                if need_forces || need_stress {
                    let magnitude =
                        weight * 24.0 * epsilon_ij * (2.0 * ratio12 - ratio6) / r2;
                    if need_forces {
                        forces[3 * i] -= magnitude * dx;
                        forces[3 * i + 1] -= magnitude * dy;
                        forces[3 * i + 2] -= magnitude * dz;
                        forces[3 * j] += magnitude * dx;
                        forces[3 * j + 1] += magnitude * dy;
                        forces[3 * j + 2] += magnitude * dz;
                    }
                    if need_stress {
                        let d = [dx, dy, dz];
                        for a in 0..3 {
                            for b in 0..3 {
                                virial[3 * a + b] -= magnitude * d[a] * d[b];
                            }
                        }
                    }
                }
            }
            self.breakdown.lennard_jones = energy;
            Ok(())
        }
    }

    impl Calculator for ForcefieldCalculator {
        fn name(&self) -> &str {
            "forcefield"
        }

        fn implemented_properties(&self) -> Vec<Property> {
            vec![
                Property::Energy,
                Property::FreeEnergy,
                Property::Forces,
                Property::Stress,
                Property::Charges,
            ]
        }

        fn state(&self) -> &CalculatorState {
            &self.state
        }

        fn state_mut(&mut self) -> &mut CalculatorState {
            &mut self.state
        }

        fn rigid_constraints(&self) -> Option<&[DistanceConstraint]> {
            if self.topology.empty() || self.topology.constraints().is_empty() {
                None
            } else {
                Some(self.topology.constraints())
            }
        }

        fn to_string(&self) -> String {
            let mut out = String::from("forcefield(");
            if let Some(m) = self.model {
                out.push_str(&format!("'{}'", m.name));
            } else if !self.topology.empty() {
                out.push_str(&format!("{} molecules", self.topology.molecules().len()));
            } else {
                out.push_str("not prepared");
            }
            if self.cutoff > 0.0 {
                out.push_str(&format!(", cutoff={} A", self.cutoff));
            }
            if self.ewald.prepared() {
                out.push_str(&format!(
                    ", alpha={}, {} k-vectors",
                    self.ewald.alpha(),
                    self.ewald.kvector_count()
                ));
            } else if self.prepared {
                out.push_str(", direct sum (not periodic)");
            }
            out.push(')');
            out
        }

        fn compute(&mut self, atoms: &Atoms, _properties: &[Property]) -> Result<()> {
            if atoms.empty() {
                return Err(self.fail("cannot evaluate an empty structure"));
            }
            self.prepare(atoms)?;
            self.topology.validate(atoms)?;

            let need_forces = true;
            let periodic = atoms.cell().any_pbc() && atoms.cell().is_invertible();
            let need_stress = periodic;
            let n = atoms.size();
            let mut forces = vec![0.0; 3 * n];
            let mut virial = [0.0f64; 9];

            let pairs = build_neighbor_list(
                atoms,
                &NeighborListOptions {
                    cutoff: self.cutoff,
                    full: false,
                    self_interaction: false,
                    store_vectors: false,
                    store_distances: false,
                    ..NeighborListOptions::default()
                },
            )?;

            let (shift, tail_enabled) = self.resolve_shift_and_tail()?;
            self.breakdown = EnergyBreakdown::default();
            self.lennard_jones(
                atoms,
                &pairs,
                shift,
                need_forces,
                need_stress,
                &mut forces,
                &mut virial,
            )?;

            let mut coulomb_stress = [0.0f64; 6];
            if periodic {
                let coulomb = self
                    .ewald
                    .compute(atoms, &self.topology, &pairs, need_forces, need_stress)?;
                self.breakdown.coulomb = coulomb.energy;
                coulomb_stress = coulomb.stress;
                for (dst, &src) in forces.iter_mut().zip(coulomb.forces.iter()) {
                    *dst += src;
                }
            } else {
                self.breakdown.coulomb =
                    self.direct_coulomb(atoms, &pairs, &mut forces, need_forces);
            }

            let volume = if periodic {
                atoms.cell().matrix().determinant().abs()
            } else {
                0.0
            };
            if tail_enabled && volume > 0.0 {
                if (self.tail_cached_cutoff - self.cutoff).abs() > 1e-15 {
                    let epsilons = self.topology.epsilons();
                    let sigmas = self.topology.sigmas();
                    let mut sum_u = 0.0;
                    let mut sum_p = 0.0;
                    let rc3 = self.cutoff * self.cutoff * self.cutoff;
                    let rc9 = rc3 * rc3 * rc3;
                    for i in 0..n {
                        if !(epsilons[i] > 0.0) {
                            continue;
                        }
                        for j in 0..n {
                            if !(epsilons[j] > 0.0) {
                                continue;
                            }
                            let sigma_ij = 0.5 * (sigmas[i] + sigmas[j]);
                            let epsilon_ij = (epsilons[i] * epsilons[j]).sqrt();
                            let s3 = sigma_ij * sigma_ij * sigma_ij;
                            let s9 = s3 * s3 * s3;
                            sum_u += epsilon_ij * s3 * (s9 / (9.0 * rc9) - s3 / (3.0 * rc3));
                            // Allen & Tildesley virial tail pressure coefficient:
                            // P_tail = (16π / 3V²) Σ ε σ³ [(2/3)(σ/rc)⁹ - (σ/rc)³]
                            sum_p += epsilon_ij * s3 * (2.0 * s9 / (3.0 * rc9) - s3 / rc3);
                        }
                    }
                    self.tail_u_coeff = 8.0 * PI * sum_u;
                    self.tail_p_coeff = (16.0 * PI / 3.0) * sum_p;
                    self.tail_cached_cutoff = self.cutoff;
                }
                self.breakdown.lennard_jones_tail = self.tail_u_coeff / volume;
                if need_stress {
                    // For unshifted LJ + tail, use exact Allen & Tildesley virial tail
                    // pressure; if user explicitly forced shift=true + tail=true, use
                    // thermodynamic derivative -U_tail.
                    let virial_tail = if shift {
                        -self.breakdown.lennard_jones_tail
                    } else {
                        -self.tail_p_coeff / volume
                    };
                    for a in 0..3 {
                        virial[3 * a + a] += virial_tail;
                    }
                }
            }

            if let Some(model) = self.model {
                if self.parameter("self_energy").value_or_bool(true)? {
                    self.breakdown.self_term =
                        (self.topology.molecules().len() as f64) * model.self_energy;
                }
            }

            self.state.results.clear();
            let total_e = self.breakdown.total();
            self.state.results.energy = Some(total_e);
            self.state.results.free_energy = Some(total_e);
            self.state.results.forces = forces;
            self.state.results.charges = self.topology.charges().to_vec();

            if need_stress {
                let inv_vol = 1.0 / volume;
                let mut stress = [
                    inv_vol * virial[0],
                    inv_vol * virial[4],
                    inv_vol * virial[8],
                    inv_vol * 0.5 * (virial[5] + virial[7]),
                    inv_vol * 0.5 * (virial[2] + virial[6]),
                    inv_vol * 0.5 * (virial[1] + virial[3]),
                ];
                for k in 0..6 {
                    stress[k] += coulomb_stress[k];
                }
                self.state.results.stress = Some(stress);
            }

            let mut extra = Value::empty_map();
            extra.insert("lennard_jones".to_string(), Value::Float(self.breakdown.lennard_jones))?;
            extra.insert(
                "lennard_jones_tail".to_string(),
                Value::Float(self.breakdown.lennard_jones_tail),
            )?;
            extra.insert("coulomb".to_string(), Value::Float(self.breakdown.coulomb.total()))?;
            extra.insert("coulomb_real".to_string(), Value::Float(self.breakdown.coulomb.real))?;
            extra.insert(
                "coulomb_reciprocal".to_string(),
                Value::Float(self.breakdown.coulomb.reciprocal),
            )?;
            extra.insert(
                "coulomb_self".to_string(),
                Value::Float(self.breakdown.coulomb.self_term),
            )?;
            extra.insert(
                "coulomb_excluded".to_string(),
                Value::Float(self.breakdown.coulomb.excluded),
            )?;
            extra.insert("self_energy".to_string(), Value::Float(self.breakdown.self_term))?;
            extra.insert(
                "alpha".to_string(),
                Value::Float(if periodic { self.ewald.alpha() } else { 0.0 }),
            )?;
            extra.insert("periodic".to_string(), Value::Bool(periodic))?;
            extra.insert("cutoff".to_string(), Value::Float(self.cutoff))?;
            extra.insert(
                "kvectors".to_string(),
                Value::Int(if periodic {
                    self.ewald.kvector_count() as i64
                } else {
                    0
                }),
            )?;
            extra.insert(
                "molecules".to_string(),
                Value::Int(self.topology.molecules().len() as i64),
            )?;
            self.state.results.extra = extra;
            Ok(())
        }

        fn as_any(&self) -> Option<&dyn std::any::Any> {
            Some(self)
        }

        fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
            Some(self)
        }
    }
}

pub mod carbon;
pub mod spme;

pub use carbon::*;
pub use ewald::*;
pub use forcefield::*;
pub use spme::*;
pub use topology::*;
pub use water::*;
