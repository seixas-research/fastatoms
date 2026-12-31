pub mod bands {
    use std::fmt;

    use crate::core::atoms::Atoms;
    use crate::core::vec3::Vec3;
    use crate::error::{FastAtomsError, Result};

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct BandGap {
        pub gap: f64,
        pub direct_gap: f64,
        pub metallic: bool,
        pub direct: bool,
        pub valence_maximum: f64,
        pub conduction_minimum: f64,
        pub valence_kpoint: usize,
        pub conduction_kpoint: usize,
        pub direct_kpoint: usize,
        pub valence_band: usize,
        pub conduction_band: usize,
    }

    impl BandGap {
        pub fn to_string_repr(&self) -> String {
            if self.metallic {
                return "BandGap(metallic)".to_string();
            }
            format!(
                "BandGap({} eV {}, direct {} eV)",
                self.gap,
                if self.direct { "direct" } else { "indirect" },
                self.direct_gap
            )
        }
    }

    impl fmt::Display for BandGap {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct BandStructure {
        kpoints: Vec<Vec3>,
        energies: Vec<f64>,
        weights: Vec<f64>,
        bands: usize,
        spins: usize,
        fermi_level: f64,
    }

    impl BandStructure {
        pub fn new(
            kpoints: Vec<Vec3>,
            energies: Vec<f64>,
            bands: usize,
            spins: usize,
            fermi_level: f64,
            mut weights: Vec<f64>,
        ) -> Result<Self> {
            if spins != 1 && spins != 2 {
                return Err(FastAtomsError::electronic(format!(
                    "spins must be 1 or 2, not {}",
                    spins
                )));
            }
            if kpoints.is_empty() {
                return Err(FastAtomsError::electronic(
                    "a band structure needs at least one k-point",
                ));
            }
            if bands == 0 {
                return Err(FastAtomsError::electronic(
                    "a band structure needs at least one band",
                ));
            }
            let expected = spins * kpoints.len() * bands;
            if energies.len() != expected {
                return Err(FastAtomsError::electronic(format!(
                    "expected {} energies for {} spin(s), {} k-points and {} bands, got {}",
                    expected,
                    spins,
                    kpoints.len(),
                    bands,
                    energies.len()
                )));
            }
            if weights.is_empty() {
                weights = vec![1.0 / (kpoints.len() as f64); kpoints.len()];
            } else if weights.len() != kpoints.len() {
                return Err(FastAtomsError::electronic(format!(
                    "there are {} weights for {} k-points",
                    weights.len(),
                    kpoints.len()
                )));
            } else {
                let mut total = 0.0;
                for &w in &weights {
                    if w < 0.0 {
                        return Err(FastAtomsError::electronic(
                            "k-point weights must not be negative",
                        ));
                    }
                    total += w;
                }
                if !(total > 0.0) {
                    return Err(FastAtomsError::electronic(
                        "the k-point weights sum to zero",
                    ));
                }
                for w in &mut weights {
                    *w /= total;
                }
            }
            Ok(Self {
                kpoints,
                energies,
                weights,
                bands,
                spins,
                fermi_level,
            })
        }

        pub fn nkpoints(&self) -> usize {
            self.kpoints.len()
        }

        pub fn nbands(&self) -> usize {
            self.bands
        }

        pub fn nspins(&self) -> usize {
            self.spins
        }

        pub fn empty(&self) -> bool {
            self.kpoints.is_empty() || self.bands == 0
        }

        pub fn kpoints(&self) -> &[Vec3] {
            &self.kpoints
        }

        pub fn energies(&self) -> &[f64] {
            &self.energies
        }

        pub fn weights(&self) -> &[f64] {
            &self.weights
        }

        pub fn energy(&self, spin: usize, kpoint: usize, band: usize) -> Result<f64> {
            if spin >= self.spins || kpoint >= self.kpoints.len() || band >= self.bands {
                return Err(FastAtomsError::electronic(format!(
                    "energy({}, {}, {}) is outside a band structure of {} x {} x {}",
                    spin,
                    kpoint,
                    band,
                    self.spins,
                    self.kpoints.len(),
                    self.bands
                )));
            }
            Ok(self.energies[(spin * self.kpoints.len() + kpoint) * self.bands + band])
        }

        pub fn band(&self, spin: usize, index: usize) -> Result<Vec<f64>> {
            let mut out = Vec::with_capacity(self.kpoints.len());
            for k in 0..self.kpoints.len() {
                out.push(self.energy(spin, k, index)?);
            }
            Ok(out)
        }

        pub fn fermi_level(&self) -> f64 {
            self.fermi_level
        }

        pub fn set_fermi_level(&mut self, value: f64) {
            self.fermi_level = value;
        }

        pub fn minimum(&self) -> Result<f64> {
            self.energies
                .iter()
                .copied()
                .min_by(|a, b| a.total_cmp(b))
                .ok_or_else(|| {
                    FastAtomsError::electronic("an empty band structure has no minimum")
                })
        }

        pub fn maximum(&self) -> Result<f64> {
            self.energies
                .iter()
                .copied()
                .max_by(|a, b| a.total_cmp(b))
                .ok_or_else(|| {
                    FastAtomsError::electronic("an empty band structure has no maximum")
                })
        }

        pub fn is_metal(&self, tolerance: f64) -> bool {
            for spin in 0..self.spins {
                for band in 0..self.bands {
                    let mut below = false;
                    let mut above = false;
                    for k in 0..self.kpoints.len() {
                        let e = self.energies[(spin * self.kpoints.len() + k) * self.bands + band];
                        below = below || e < self.fermi_level - tolerance;
                        above = above || e > self.fermi_level + tolerance;
                    }
                    if below && above {
                        return true;
                    }
                }
            }
            false
        }

        pub fn band_gap(&self) -> Result<BandGap> {
            if self.empty() {
                return Err(FastAtomsError::electronic(
                    "an empty band structure has no gap",
                ));
            }
            let mut gap = BandGap::default();
            if self.is_metal(1e-6) {
                gap.metallic = true;
                return Ok(gap);
            }

            let mut valence = f64::NEG_INFINITY;
            let mut conduction = f64::INFINITY;
            let mut any_occupied = false;
            let mut any_empty = false;
            let mut dirac_touch: Option<(usize, usize)> = None;
            const TOUCH_TOL: f64 = 1e-6;

            for spin in 0..self.spins {
                for k in 0..self.kpoints.len() {
                    let mut touching_at_k = 0usize;
                    let mut touch_band = 0usize;
                    for band in 0..self.bands {
                        let e = self.energy(spin, k, band)?;
                        if (e - self.fermi_level).abs() <= TOUCH_TOL {
                            touching_at_k += 1;
                            touch_band = band;
                        }
                        if e <= self.fermi_level {
                            if e > valence {
                                valence = e;
                                gap.valence_kpoint = k;
                                gap.valence_band = band;
                            }
                            any_occupied = true;
                        } else {
                            if e < conduction {
                                conduction = e;
                                gap.conduction_kpoint = k;
                                gap.conduction_band = band;
                            }
                            any_empty = true;
                        }
                    }
                    // Two or more bands degenerate right at the Fermi level (Dirac/Weyl semimetal)
                    if touching_at_k >= 2 && dirac_touch.is_none() {
                        dirac_touch = Some((k, touch_band));
                    }
                }
            }
            if let Some((dk, db)) = dirac_touch {
                gap.valence_maximum = self.fermi_level;
                gap.conduction_minimum = self.fermi_level;
                gap.valence_kpoint = dk;
                gap.conduction_kpoint = dk;
                gap.direct_kpoint = dk;
                gap.valence_band = db.saturating_sub(1);
                gap.conduction_band = db;
                gap.gap = 0.0;
                gap.direct_gap = 0.0;
                gap.direct = true;
                return Ok(gap);
            }
            if !any_occupied || !any_empty {
                return Err(FastAtomsError::electronic(
                    "every state is on the same side of the Fermi level; the level is probably not set",
                ));
            }

            gap.valence_maximum = valence;
            gap.conduction_minimum = conduction;
            gap.gap = conduction - valence;

            // Optical direct gap must conserve spin (ΔS = 0): compute within each spin channel.
            gap.direct_gap = f64::INFINITY;
            for spin in 0..self.spins {
                for k in 0..self.kpoints.len() {
                    let mut highest = f64::NEG_INFINITY;
                    let mut lowest = f64::INFINITY;
                    for band in 0..self.bands {
                        let e = self.energy(spin, k, band)?;
                        if e <= self.fermi_level {
                            highest = highest.max(e);
                        } else {
                            lowest = lowest.min(e);
                        }
                    }
                    if highest > f64::NEG_INFINITY
                        && lowest < f64::INFINITY
                        && (lowest - highest) < gap.direct_gap
                    {
                        gap.direct_gap = lowest - highest;
                        gap.direct_kpoint = k;
                    }
                }
            }
            gap.direct = (gap.direct_gap - gap.gap).abs() < 1e-9;
            Ok(gap)
        }

        pub fn shifted(&self) -> Result<Self> {
            let moved: Vec<f64> = self.energies.iter().map(|&v| v - self.fermi_level).collect();
            Self::new(
                self.kpoints.clone(),
                moved,
                self.bands,
                self.spins,
                0.0,
                self.weights.clone(),
            )
        }

        pub fn from_calculator(atoms: &mut Atoms) -> Result<Self> {
            if !atoms.has_calculator() {
                return Err(FastAtomsError::electronic(
                    "no calculator is attached to read eigenvalues from",
                ));
            }
            let _ = atoms.get_potential_energy(false)?;
            let calc_arc = atoms.calculator().unwrap().clone();
            let guard = calc_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("calculator mutex poisoned"))?;
            let extra = &guard.results().extra;

            let eigenvalues = extra.get_path("eigenvalues");
            if eigenvalues.is_null() {
                return Err(FastAtomsError::electronic(
                    "this calculator reported no eigenvalues; none of the calculators shipped with FastAtoms produce them yet, so build the band structure from arrays instead",
                ));
            }
            let flat = eigenvalues.as_doubles()?;

            let points = extra.get_path("kpoints");
            if points.is_null() {
                return Err(FastAtomsError::electronic(
                    "eigenvalues were reported without the k-points they belong to",
                ));
            }
            let coordinates = points.as_doubles()?;
            if coordinates.len() % 3 != 0 {
                return Err(FastAtomsError::electronic(
                    "the k-point list is not a multiple of three",
                ));
            }
            let mut kpoints = Vec::with_capacity(coordinates.len() / 3);
            for chunk in coordinates.chunks_exact(3) {
                kpoints.push(Vec3::new(chunk[0], chunk[1], chunk[2]));
            }

            let spins = extra.get_path("spins").value_or_i64(1)? as usize;
            if kpoints.is_empty() || spins == 0 || flat.len() % (kpoints.len() * spins) != 0 {
                return Err(FastAtomsError::electronic(
                    "the eigenvalue array does not divide evenly among the k-points",
                ));
            }
            let bands = flat.len() / (kpoints.len() * spins);
            let fermi = extra.get_path("fermi_level").value_or_f64(0.0)?;
            Self::new(kpoints, flat, bands, spins, fermi, Vec::new())
        }

        pub fn to_string_repr(&self) -> String {
            let mut out = format!(
                "BandStructure({} k-points, {} bands",
                self.kpoints.len(),
                self.bands
            );
            if self.spins == 2 {
                out.push_str(", spin-polarised");
            }
            out.push_str(&format!(", E_F = {} eV)", self.fermi_level));
            out
        }
    }

    impl fmt::Display for BandStructure {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }
}

pub mod dos {
    use std::f64::consts::PI;
    use std::fmt;

    use crate::core::vec3::{Mat3, Vec3};
    use crate::electronic::bands::BandStructure;
    use crate::error::{FastAtomsError, Result};
    use crate::util::erfc;

    const SQRT_PI: f64 = 1.7724538509055159;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Smearing {
        Gaussian,
        MethfesselPaxton,
        FermiDirac,
    }

    pub fn smearing_name(smearing: Smearing) -> &'static str {
        match smearing {
            Smearing::Gaussian => "gaussian",
            Smearing::MethfesselPaxton => "methfessel-paxton",
            Smearing::FermiDirac => "fermi-dirac",
        }
    }

    pub fn smearing_from_string(name: &str) -> Result<Smearing> {
        let key: String = name
            .chars()
            .filter(|c| *c != '-' && *c != '_' && *c != ' ')
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match key.as_str() {
            "gaussian" | "gauss" => Ok(Smearing::Gaussian),
            "methfesselpaxton" | "mp" => Ok(Smearing::MethfesselPaxton),
            "fermidirac" | "fd" | "fermi" => Ok(Smearing::FermiDirac),
            _ => Err(FastAtomsError::electronic(format!(
                "'{}' is not a smearing; use gaussian, methfessel-paxton or fermi-dirac",
                name
            ))),
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct DOSOptions {
        pub emin: f64,
        pub emax: f64,
        pub points: i32,
        pub width: f64,
        pub smearing: Smearing,
        pub order: i32,
        pub spin_degeneracy: i32,
    }

    impl Default for DOSOptions {
        fn default() -> Self {
            Self {
                emin: 0.0,
                emax: 0.0,
                points: 600,
                width: 0.1,
                smearing: Smearing::Gaussian,
                order: 1,
                spin_degeneracy: 0,
            }
        }
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct DensityOfStates {
        pub energy: Vec<f64>,
        pub dos: Vec<f64>,
        pub integrated: Vec<f64>,
        pub spin_dos: Vec<f64>,
        pub fermi_level: f64,
        pub spins: usize,
        pub method: String,
    }

    impl DensityOfStates {
        pub fn size(&self) -> usize {
            self.energy.len()
        }

        pub fn at_fermi(&self) -> f64 {
            if self.energy.is_empty() {
                return 0.0;
            }
            if self.fermi_level <= self.energy[0] {
                return self.dos[0];
            }
            if self.fermi_level >= self.energy[self.energy.len() - 1] {
                return self.dos[self.dos.len() - 1];
            }
            let k = self.energy.partition_point(|&e| e < self.fermi_level);
            if k == 0 {
                return self.dos[0];
            }
            let span = self.energy[k] - self.energy[k - 1];
            let t = if span > 0.0 {
                (self.fermi_level - self.energy[k - 1]) / span
            } else {
                0.0
            };
            self.dos[k - 1] + t * (self.dos[k] - self.dos[k - 1])
        }

        pub fn to_string_repr(&self) -> String {
            let mut out = format!("DensityOfStates({}, {} points", self.method, self.size());
            if self.spins == 2 {
                out.push_str(", spin-resolved");
            }
            out.push(')');
            out
        }
    }

    impl fmt::Display for DensityOfStates {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    fn hermite(n: i32, x: f64) -> f64 {
        let mut previous = 1.0;
        if n == 0 {
            return previous;
        }
        let mut current = 2.0 * x;
        for k in 2..=n {
            let next = 2.0 * x * current - 2.0 * ((k - 1) as f64) * previous;
            previous = current;
            current = next;
        }
        current
    }

    fn factorial(n: i32) -> f64 {
        let mut out = 1.0;
        for k in 2..=n {
            out *= k as f64;
        }
        out
    }

    fn default_spin_degeneracy(spins: usize) -> i32 {
        if spins == 1 { 2 } else { 1 }
    }

    fn window(bands: &BandStructure, options: &DOSOptions) -> Result<(f64, f64)> {
        if options.emax > options.emin {
            return Ok((options.emin, options.emax));
        }
        let margin = (5.0 * options.width).max(0.5);
        Ok((bands.minimum()? - margin, bands.maximum()? + margin))
    }

    pub fn smearing_delta(x: f64, smearing: Smearing, order: i32) -> Result<f64> {
        match smearing {
            Smearing::Gaussian => Ok((-x * x).exp() / SQRT_PI),
            Smearing::FermiDirac => {
                let e = (-x.abs()).exp();
                let denom = (1.0 + e) * (1.0 + e);
                Ok(e / denom)
            }
            Smearing::MethfesselPaxton => {
                if order < 0 {
                    return Err(FastAtomsError::electronic(
                        "the Methfessel-Paxton order must not be negative",
                    ));
                }
                let gaussian = (-x * x).exp();
                let mut sum = 0.0;
                for n in 0..=order {
                    let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                    let a = sign / (factorial(n) * 4.0f64.powi(n) * SQRT_PI);
                    sum += a * hermite(2 * n, x);
                }
                Ok(sum * gaussian)
            }
        }
    }

    pub fn smearing_occupation(x: f64, smearing: Smearing, order: i32) -> Result<f64> {
        match smearing {
            Smearing::Gaussian => Ok(0.5 * erfc(x)),
            Smearing::FermiDirac => Ok(1.0 / (1.0 + x.exp())),
            Smearing::MethfesselPaxton => {
                if order < 0 {
                    return Err(FastAtomsError::electronic(
                        "the Methfessel-Paxton order must not be negative",
                    ));
                }
                let mut sum = 0.5 * erfc(x);
                let gaussian = (-x * x).exp();
                for n in 1..=order {
                    let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                    let a = sign / (factorial(n) * 4.0f64.powi(n) * SQRT_PI);
                    sum += a * hermite(2 * n - 1, x) * gaussian;
                }
                Ok(sum)
            }
        }
    }

    pub fn monkhorst_pack(n1: i32, n2: i32, n3: i32, gamma_centred: bool) -> Result<Vec<Vec3>> {
        if n1 < 1 || n2 < 1 || n3 < 1 {
            return Err(FastAtomsError::electronic(
                "a k-point grid needs at least one point in each direction",
            ));
        }
        let mut out = Vec::with_capacity((n1 as usize) * (n2 as usize) * (n3 as usize));
        let coord = |index: i32, n: i32| -> f64 {
            if gamma_centred {
                (index as f64) / (n as f64)
            } else {
                (2.0 * (index as f64) - (n as f64) + 1.0) / (2.0 * (n as f64))
            }
        };
        for i in 0..n1 {
            for j in 0..n2 {
                for k in 0..n3 {
                    out.push(Vec3::new(coord(i, n1), coord(j, n2), coord(k, n3)));
                }
            }
        }
        Ok(out)
    }

    pub fn density_of_states(
        bands: &BandStructure,
        options: DOSOptions,
    ) -> Result<DensityOfStates> {
        if bands.empty() {
            return Err(FastAtomsError::electronic(
                "an empty band structure has no density of states",
            ));
        }
        if options.points < 2 {
            return Err(FastAtomsError::electronic(
                "a density of states needs at least two energy points",
            ));
        }
        if !(options.width > 0.0) {
            return Err(FastAtomsError::electronic(
                "the smearing width must be positive",
            ));
        }

        let degeneracy = if options.spin_degeneracy > 0 {
            options.spin_degeneracy
        } else {
            default_spin_degeneracy(bands.nspins())
        };

        let (emin, emax) = window(bands, &options)?;
        let npts = options.points as usize;
        let step = (emax - emin) / ((options.points - 1) as f64);
        let energy: Vec<f64> = (0..npts).map(|k| emin + (k as f64) * step).collect();
        let mut dos = vec![0.0; npts];
        let mut spin_dos = if bands.nspins() == 2 {
            vec![0.0; 2 * npts]
        } else {
            Vec::new()
        };

        for spin in 0..bands.nspins() {
            for k in 0..bands.nkpoints() {
                let weight = bands.weights()[k] * (degeneracy as f64);
                for band in 0..bands.nbands() {
                    let eigenvalue = bands.energy(spin, k, band)?;
                    for (point, &e) in energy.iter().enumerate() {
                        let x = (e - eigenvalue) / options.width;
                        if x.abs() > 20.0 {
                            continue;
                        }
                        let value =
                            weight * smearing_delta(x, options.smearing, options.order)?
                                / options.width;
                        dos[point] += value;
                        if !spin_dos.is_empty() {
                            spin_dos[spin * npts + point] += value;
                        }
                    }
                }
            }
        }

        let mut integrated = vec![0.0; npts];
        let mut running = 0.0;
        for point in 0..npts {
            if point > 0 {
                running += 0.5 * (dos[point] + dos[point - 1]) * step;
            }
            integrated[point] = running;
        }

        Ok(DensityOfStates {
            energy,
            dos,
            integrated,
            spin_dos,
            fermi_level: bands.fermi_level(),
            spins: bands.nspins(),
            method: smearing_name(options.smearing).to_string(),
        })
    }

    fn corner_offset(corner: usize) -> [i32; 3] {
        [((corner >> 2) & 1) as i32, ((corner >> 1) & 1) as i32, (corner & 1) as i32]
    }

    const TETRAHEDRA: [[usize; 4]; 6] = [
        [0, 1, 3, 7],
        [0, 1, 5, 7],
        [0, 2, 3, 7],
        [0, 2, 6, 7],
        [0, 4, 5, 7],
        [0, 4, 6, 7],
    ];

    fn tetrahedron_dos(energy: f64, e: [f64; 4], w: f64) -> f64 {
        let [e1, e2, e3, e4] = e;
        if energy <= e1 || energy >= e4 {
            return 0.0;
        }
        let tiny = 1e-12;
        if energy < e2 {
            let d = (e2 - e1) * (e3 - e1) * (e4 - e1);
            return if d > tiny {
                3.0 * w * (energy - e1) * (energy - e1) / d
            } else {
                0.0
            };
        }
        if energy < e3 {
            let d = (e3 - e1) * (e4 - e1);
            if !(d > tiny) {
                return 0.0;
            }
            let inner = (e3 - e2) * (e4 - e2);
            let t = energy - e2;
            let mut value = 3.0 * (e2 - e1) + 6.0 * t;
            if inner > tiny {
                value -= 3.0 * (e3 - e1 + e4 - e2) * t * t / inner;
            }
            return w * value / d;
        }
        let d = (e4 - e1) * (e4 - e2) * (e4 - e3);
        if d > tiny {
            3.0 * w * (e4 - energy) * (e4 - energy) / d
        } else {
            0.0
        }
    }

    pub fn density_of_states_tetrahedron(
        bands: &BandStructure,
        grid: [i32; 3],
        options: DOSOptions,
        reciprocal: Mat3,
    ) -> Result<DensityOfStates> {
        if bands.empty() {
            return Err(FastAtomsError::electronic(
                "an empty band structure has no density of states",
            ));
        }
        if grid[0] < 1 || grid[1] < 1 || grid[2] < 1 {
            return Err(FastAtomsError::electronic(
                "a k-point grid needs at least one point in each direction",
            ));
        }
        let expected = (grid[0] as usize) * (grid[1] as usize) * (grid[2] as usize);
        if bands.nkpoints() != expected {
            return Err(FastAtomsError::electronic(format!(
                "the tetrahedron method needs the bands on the regular grid {}x{}x{}, which is {} k-points, but there are {}",
                grid[0],
                grid[1],
                grid[2],
                expected,
                bands.nkpoints()
            )));
        }
        if options.points < 2 {
            return Err(FastAtomsError::electronic(
                "a density of states needs at least two energy points",
            ));
        }

        let degeneracy = if options.spin_degeneracy > 0 {
            options.spin_degeneracy
        } else {
            default_spin_degeneracy(bands.nspins())
        };

        let mut windowed = options;
        windowed.width = options.width.max(0.0);
        let (emin, emax) = window(bands, &windowed)?;
        let npts = options.points as usize;
        let step = (emax - emin) / ((options.points - 1) as f64);
        let energy: Vec<f64> = (0..npts).map(|k| emin + (k as f64) * step).collect();
        let mut dos = vec![0.0; npts];
        let mut spin_dos = if bands.nspins() == 2 {
            vec![0.0; 2 * npts]
        } else {
            Vec::new()
        };

        let mut diagonal = 0usize;
        let mut shortest = -1.0f64;
        for candidate in 0..4 {
            let a = corner_offset(candidate);
            let b = corner_offset(7 - candidate);
            let step_vec = Vec3::new(
                ((b[0] - a[0]) as f64) / (grid[0] as f64),
                ((b[1] - a[1]) as f64) / (grid[1] as f64),
                ((b[2] - a[2]) as f64) / (grid[2] as f64),
            );
            let length = (step_vec * reciprocal).norm();
            if shortest < 0.0 || length < shortest {
                shortest = length;
                diagonal = candidate;
            }
        }

        let weight = 1.0 / (6.0 * (expected as f64)) * (degeneracy as f64);
        let index_of = |i: i32, j: i32, k: i32| -> usize {
            let a = i.rem_euclid(grid[0]) as usize;
            let b = j.rem_euclid(grid[1]) as usize;
            let c = k.rem_euclid(grid[2]) as usize;
            (a * (grid[1] as usize) + b) * (grid[2] as usize) + c
        };

        for spin in 0..bands.nspins() {
            for i in 0..grid[0] {
                for j in 0..grid[1] {
                    for k in 0..grid[2] {
                        let mut corners = [0usize; 8];
                        for corner in 0..8 {
                            let offset = corner_offset(corner ^ diagonal);
                            corners[corner] = index_of(i + offset[0], j + offset[1], k + offset[2]);
                        }
                        for band in 0..bands.nbands() {
                            for tet in &TETRAHEDRA {
                                let mut e = [
                                    bands.energy(spin, corners[tet[0]], band)?,
                                    bands.energy(spin, corners[tet[1]], band)?,
                                    bands.energy(spin, corners[tet[2]], band)?,
                                    bands.energy(spin, corners[tet[3]], band)?,
                                ];
                                e.sort_by(|a, b| a.total_cmp(b));
                                for (point, &en) in energy.iter().enumerate() {
                                    let value = tetrahedron_dos(en, e, weight);
                                    if value == 0.0 {
                                        continue;
                                    }
                                    dos[point] += value;
                                    if !spin_dos.is_empty() {
                                        spin_dos[spin * npts + point] += value;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut integrated = vec![0.0; npts];
        let mut running = 0.0;
        for point in 0..npts {
            if point > 0 {
                running += 0.5 * (dos[point] + dos[point - 1]) * step;
            }
            integrated[point] = running;
        }
        let _ = PI;

        Ok(DensityOfStates {
            energy,
            dos,
            integrated,
            spin_dos,
            fermi_level: bands.fermi_level(),
            spins: bands.nspins(),
            method: "tetrahedron".to_string(),
        })
    }
}

pub mod bandpath {
    use std::collections::BTreeMap;
    use std::f64::consts::PI;
    use std::fmt;

    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::vec3::Vec3;
    use crate::error::{FastAtomsError, Result};
    use crate::symmetry::pointgroup::CrystalSystem;
    use crate::symmetry::standardize::{analyse_cell, Centring};

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum BravaisLattice {
        CUB,
        FCC,
        BCC,
        TET,
        BCT,
        ORC,
        ORCF,
        ORCI,
        ORCC,
        HEX,
        RHL,
        MCL,
        MCLC,
        TRI,
    }

    pub fn bravais_name(lattice: BravaisLattice) -> &'static str {
        match lattice {
            BravaisLattice::CUB => "CUB",
            BravaisLattice::FCC => "FCC",
            BravaisLattice::BCC => "BCC",
            BravaisLattice::TET => "TET",
            BravaisLattice::BCT => "BCT",
            BravaisLattice::ORC => "ORC",
            BravaisLattice::ORCF => "ORCF",
            BravaisLattice::ORCI => "ORCI",
            BravaisLattice::ORCC => "ORCC",
            BravaisLattice::HEX => "HEX",
            BravaisLattice::RHL => "RHL",
            BravaisLattice::MCL => "MCL",
            BravaisLattice::MCLC => "MCLC",
            BravaisLattice::TRI => "TRI",
        }
    }

    pub fn tabulated_lattices() -> Vec<BravaisLattice> {
        vec![
            BravaisLattice::CUB,
            BravaisLattice::FCC,
            BravaisLattice::BCC,
            BravaisLattice::TET,
            BravaisLattice::BCT,
            BravaisLattice::ORC,
            BravaisLattice::ORCF,
            BravaisLattice::ORCI,
            BravaisLattice::ORCC,
            BravaisLattice::HEX,
            BravaisLattice::RHL,
            BravaisLattice::MCL,
            BravaisLattice::MCLC,
            BravaisLattice::TRI,
        ]
    }

    struct Tabulated {
        points: BTreeMap<String, Vec3>,
        path: String,
    }

    fn make_map(entries: &[(&str, [f64; 3])]) -> BTreeMap<String, Vec3> {
        entries
            .iter()
            .map(|(k, v)| ((*k).to_string(), Vec3::new(v[0], v[1], v[2])))
            .collect()
    }

    fn cubic() -> Tabulated {
        Tabulated {
            points: make_map(&[
                ("G", [0.0, 0.0, 0.0]),
                ("X", [0.0, 0.5, 0.0]),
                ("M", [0.5, 0.5, 0.0]),
                ("R", [0.5, 0.5, 0.5]),
            ]),
            path: "GXMGRX,MR".to_string(),
        }
    }

    fn face_centred_cubic() -> Tabulated {
        Tabulated {
            points: make_map(&[
                ("G", [0.0, 0.0, 0.0]),
                ("X", [0.5, 0.0, 0.5]),
                ("L", [0.5, 0.5, 0.5]),
                ("W", [0.5, 0.25, 0.75]),
                ("K", [0.375, 0.375, 0.75]),
                ("U", [0.625, 0.25, 0.625]),
            ]),
            path: "GXWKGLUWLK,UX".to_string(),
        }
    }

    fn body_centred_cubic() -> Tabulated {
        Tabulated {
            points: make_map(&[
                ("G", [0.0, 0.0, 0.0]),
                ("H", [0.5, -0.5, 0.5]),
                ("P", [0.25, 0.25, 0.25]),
                ("N", [0.0, 0.0, 0.5]),
            ]),
            path: "GHNGPH,PN".to_string(),
        }
    }

    fn tetragonal() -> Tabulated {
        Tabulated {
            points: make_map(&[
                ("G", [0.0, 0.0, 0.0]),
                ("X", [0.0, 0.5, 0.0]),
                ("M", [0.5, 0.5, 0.0]),
                ("Z", [0.0, 0.0, 0.5]),
                ("R", [0.0, 0.5, 0.5]),
                ("A", [0.5, 0.5, 0.5]),
            ]),
            path: "GXMGZRAZ,XR,MA".to_string(),
        }
    }

    fn orthorhombic() -> Tabulated {
        Tabulated {
            points: make_map(&[
                ("G", [0.0, 0.0, 0.0]),
                ("X", [0.5, 0.0, 0.0]),
                ("Y", [0.0, 0.5, 0.0]),
                ("Z", [0.0, 0.0, 0.5]),
                ("S", [0.5, 0.5, 0.0]),
                ("T", [0.0, 0.5, 0.5]),
                ("U", [0.5, 0.0, 0.5]),
                ("R", [0.5, 0.5, 0.5]),
            ]),
            path: "GXSYGZURTZ,YT,UX,SR".to_string(),
        }
    }

    fn hexagonal() -> Tabulated {
        Tabulated {
            points: make_map(&[
                ("G", [0.0, 0.0, 0.0]),
                ("A", [0.0, 0.0, 0.5]),
                ("K", [1.0 / 3.0, 1.0 / 3.0, 0.0]),
                ("H", [1.0 / 3.0, 1.0 / 3.0, 0.5]),
                ("M", [0.5, 0.0, 0.0]),
                ("L", [0.5, 0.0, 0.5]),
            ]),
            path: "GMKGALHA,LM,KH".to_string(),
        }
    }

    fn rhombohedral(alpha_degrees: f64) -> Tabulated {
        let alpha = alpha_degrees * PI / 180.0;
        if alpha_degrees < 90.0 {
            let eta = (1.0 + 4.0 * alpha.cos()) / (2.0 + 4.0 * alpha.cos());
            let nu = 0.75 - eta / 2.0;
            Tabulated {
                points: make_map(&[
                    ("G", [0.0, 0.0, 0.0]),
                    ("B", [eta, 0.5, 1.0 - eta]),
                    ("B1", [0.5, 1.0 - eta, eta - 1.0]),
                    ("F", [0.5, 0.5, 0.0]),
                    ("L", [0.5, 0.0, 0.0]),
                    ("L1", [0.0, 0.0, -0.5]),
                    ("P", [eta, nu, nu]),
                    ("P1", [1.0 - nu, 1.0 - nu, 1.0 - eta]),
                    ("P2", [nu, nu, eta - 1.0]),
                    ("Q", [1.0 - nu, nu, 0.0]),
                    ("X", [nu, 0.0, -nu]),
                    ("Z", [0.5, 0.5, 0.5]),
                ]),
                path: "GLB1,BZGX,QFP1Z,LP".to_string(),
            }
        } else {
            let half = (alpha / 2.0).tan();
            let eta = 1.0 / (2.0 * half * half);
            let nu = 0.75 - eta / 2.0;
            Tabulated {
                points: make_map(&[
                    ("G", [0.0, 0.0, 0.0]),
                    ("F", [0.5, -0.5, 0.0]),
                    ("L", [0.5, 0.0, 0.0]),
                    ("P", [1.0 - nu, -nu, 1.0 - nu]),
                    ("P1", [nu, nu - 1.0, nu - 1.0]),
                    ("Q", [eta, eta, eta]),
                    ("Q1", [1.0 - eta, -eta, -eta]),
                    ("Z", [0.5, -0.5, 0.5]),
                ]),
                path: "GPZQGFP1Q1LZ".to_string(),
            }
        }
    }

    /// Setyawan & Curtarolo (2010) BCT1 (c < a) / BCT2 (c > a) special points.
    fn body_centred_tetragonal(cell: &Cell) -> Tabulated {
        let l = cell.lengths();
        let a = l.x.max(1e-6);
        let c = l.z.max(1e-6);
        if c < a {
            let eta = (1.0 + (c * c) / (a * a)) / 4.0;
            Tabulated {
                points: make_map(&[
                    ("G", [0.0, 0.0, 0.0]),
                    ("M", [-0.5, 0.5, 0.5]),
                    ("N", [0.0, 0.5, 0.0]),
                    ("P", [0.25, 0.25, 0.25]),
                    ("X", [0.0, 0.0, 0.5]),
                    ("Z", [eta, eta, -eta]),
                    ("Z1", [-eta, 1.0 - eta, eta]),
                ]),
                path: "GXMGZPNZ1M,XP".to_string(),
            }
        } else {
            let eta = (1.0 + (a * a) / (c * c)) / 4.0;
            let zeta = (a * a) / (2.0 * c * c);
            Tabulated {
                points: make_map(&[
                    ("G", [0.0, 0.0, 0.0]),
                    ("N", [0.0, 0.5, 0.0]),
                    ("P", [0.25, 0.25, 0.25]),
                    ("S", [-eta, eta, eta]),
                    ("S1", [eta, 1.0 - eta, -eta]),
                    ("X", [0.0, 0.0, 0.5]),
                    ("Y", [-zeta, zeta, 0.5]),
                    ("Y1", [0.5, 0.5, -zeta]),
                    ("Z", [0.5, 0.5, -0.5]),
                ]),
                path: "GXYSS1X,ZGY1NPG".to_string(),
            }
        }
    }

    /// Setyawan & Curtarolo (2010) ORCF (face-centred orthorhombic).
    fn face_centred_orthorhombic(cell: &Cell) -> Tabulated {
        let mut s = [cell.lengths().x, cell.lengths().y, cell.lengths().z];
        s.sort_by(|a, b| a.total_cmp(b));
        let (a, b, c) = (s[0].max(1e-6), s[1].max(1e-6), s[2].max(1e-6));
        let zeta = (1.0 + (a * a) / (b * b) - (a * a) / (c * c)) / 4.0;
        let eta = (1.0 + (a * a) / (b * b) + (a * a) / (c * c)) / 4.0;
        Tabulated {
            points: make_map(&[
                ("G", [0.0, 0.0, 0.0]),
                ("A", [0.5, 0.5 + zeta, zeta]),
                ("A1", [0.5, 0.5 - zeta, 1.0 - zeta]),
                ("L", [0.5, 0.5, 0.5]),
                ("T", [1.0, 0.5, 0.5]),
                ("X", [0.0, eta, eta]),
                ("X1", [1.0, 1.0 - eta, 1.0 - eta]),
                ("Y", [0.5, 0.0, 0.5]),
                ("Z", [0.5, 0.5, 0.0]),
            ]),
            path: "GYTZGX,A1Y,TX1,XAZ,LG".to_string(),
        }
    }

    /// Setyawan & Curtarolo (2010) ORCI (body-centred orthorhombic).
    fn body_centred_orthorhombic(cell: &Cell) -> Tabulated {
        let mut s = [cell.lengths().x, cell.lengths().y, cell.lengths().z];
        s.sort_by(|a, b| a.total_cmp(b));
        let (a, b, c) = (s[0].max(1e-6), s[1].max(1e-6), s[2].max(1e-6));
        let zeta = (1.0 + (a * a) / (c * c)) / 4.0;
        let eta = (1.0 + (b * b) / (c * c)) / 4.0;
        let delta = (b * b - a * a) / (4.0 * c * c);
        let mu = (a * a + b * b) / (4.0 * c * c);
        Tabulated {
            points: make_map(&[
                ("G", [0.0, 0.0, 0.0]),
                ("L", [-mu, mu, 0.5 - delta]),
                ("L1", [mu, -mu, 0.5 + delta]),
                ("L2", [0.5 - delta, 0.5 + delta, -mu]),
                ("R", [0.0, 0.5, 0.0]),
                ("S", [0.5, 0.0, 0.0]),
                ("T", [0.0, 0.0, 0.5]),
                ("W", [0.25, 0.25, 0.25]),
                ("X", [-zeta, zeta, zeta]),
                ("X1", [zeta, 1.0 - zeta, -zeta]),
                ("Y", [eta, -eta, eta]),
                ("Y1", [1.0 - eta, eta, -eta]),
                ("Z", [0.5, 0.5, -0.5]),
            ]),
            path: "GXLTL1ZG,X1Y,SW,RW,TW".to_string(),
        }
    }

    /// Setyawan & Curtarolo (2010) ORCC (base-centred orthorhombic).
    fn base_centred_orthorhombic(cell: &Cell) -> Tabulated {
        let l = cell.lengths();
        let a = l.x.max(1e-6);
        let b = l.y.max(1e-6);
        let zeta = (1.0 + (a * a) / (b * b)) / 4.0;
        Tabulated {
            points: make_map(&[
                ("G", [0.0, 0.0, 0.0]),
                ("A", [zeta, zeta, 0.5]),
                ("A1", [-zeta, 1.0 - zeta, 0.5]),
                ("R", [0.0, 0.5, 0.5]),
                ("S", [0.0, 0.5, 0.0]),
                ("T", [-0.5, 0.5, 0.5]),
                ("X", [zeta, zeta, 0.0]),
                ("X1", [-zeta, 1.0 - zeta, 0.0]),
                ("Y", [-0.5, 0.5, 0.0]),
                ("Z", [0.0, 0.0, 0.5]),
            ]),
            path: "GXSRAZGY,X1A1TY,ZT".to_string(),
        }
    }

    /// Setyawan & Curtarolo (2010) MCL (primitive monoclinic).
    fn monoclinic(cell: &Cell) -> Tabulated {
        let l = cell.lengths();
        let angles = cell.angles();
        let b = l.y.max(1e-6);
        let c = l.z.max(1e-6);
        let alpha = angles.x.to_radians();
        let eta = (1.0 - (b / c) * alpha.cos()) / (2.0 * alpha.sin().powi(2).max(1e-6));
        let nu = 0.5 - eta * (c / b) * alpha.cos();
        Tabulated {
            points: make_map(&[
                ("G", [0.0, 0.0, 0.0]),
                ("A", [0.5, 0.5, 0.0]),
                ("C", [0.0, 0.5, 0.5]),
                ("D", [0.5, 0.0, 0.5]),
                ("D1", [0.5, 0.0, -0.5]),
                ("E", [0.5, 0.5, 0.5]),
                ("H", [0.0, eta, 1.0 - nu]),
                ("H1", [0.0, 1.0 - eta, nu]),
                ("H2", [0.0, eta, -nu]),
                ("M", [0.5, eta, 1.0 - nu]),
                ("M1", [0.5, 1.0 - eta, nu]),
                ("M2", [0.5, eta, -nu]),
                ("X", [0.0, 0.5, 0.0]),
                ("Y", [0.0, 0.0, 0.5]),
                ("Y1", [0.0, 0.0, -0.5]),
                ("Z", [0.5, 0.0, 0.0]),
            ]),
            path: "GYHCEM1AXH1,MDZ,YD".to_string(),
        }
    }

    /// Setyawan & Curtarolo (2010) MCLC (base-centred monoclinic, MCLC1/3 form).
    fn base_centred_monoclinic(cell: &Cell) -> Tabulated {
        let l = cell.lengths();
        let angles = cell.angles();
        let a = l.x.max(1e-6);
        let b = l.y.max(1e-6);
        let c = l.z.max(1e-6);
        let alpha = angles.x.to_radians();
        let sin_a = alpha.sin().max(1e-6);
        let cos_a = alpha.cos();
        let zeta = (2.0 - b * cos_a / c) / (4.0 * sin_a * sin_a);
        let eta = 0.5 + 2.0 * zeta * c * cos_a / b;
        let psi = 0.75 - (a * a) / (4.0 * b * b * sin_a * sin_a);
        let phi = psi + (0.75 - psi) * b * cos_a / c;
        Tabulated {
            points: make_map(&[
                ("G", [0.0, 0.0, 0.0]),
                ("N", [0.5, 0.0, 0.0]),
                ("N1", [0.0, -0.5, 0.0]),
                ("F", [1.0 - zeta, 1.0 - zeta, 1.0 - eta]),
                ("F1", [zeta, zeta, eta]),
                ("F2", [-zeta, -zeta, 1.0 - eta]),
                ("I", [phi, 1.0 - phi, 0.5]),
                ("I1", [1.0 - phi, phi - 1.0, 0.5]),
                ("L", [0.5, 0.5, 0.5]),
                ("M", [0.5, 0.0, 0.5]),
                ("X", [1.0 - psi, psi - 1.0, 0.0]),
                ("X1", [psi, 1.0 - psi, 0.0]),
                ("Y", [0.5, 0.5, 0.0]),
                ("Y1", [-0.5, -0.5, 0.0]),
                ("Z", [0.0, 0.0, 0.5]),
            ]),
            path: "GYFLI,I1ZF1,YX1,XGN,MG".to_string(),
        }
    }

    /// Setyawan & Curtarolo (2010) TRI1a/TRI1b (triclinic).
    fn triclinic() -> Tabulated {
        Tabulated {
            points: make_map(&[
                ("G", [0.0, 0.0, 0.0]),
                ("X", [0.5, 0.0, 0.0]),
                ("Y", [0.0, 0.5, 0.0]),
                ("Z", [0.0, 0.0, 0.5]),
                ("L", [0.5, 0.5, 0.0]),
                ("M", [0.0, 0.5, 0.5]),
                ("N", [0.5, 0.0, 0.5]),
                ("R", [0.5, 0.5, 0.5]),
            ]),
            path: "XGY,LGZ,NGM,RG".to_string(),
        }
    }

    fn table_for(lattice: BravaisLattice, cell: &Cell) -> Option<Tabulated> {
        match lattice {
            BravaisLattice::CUB => Some(cubic()),
            BravaisLattice::FCC => Some(face_centred_cubic()),
            BravaisLattice::BCC => Some(body_centred_cubic()),
            BravaisLattice::TET => Some(tetragonal()),
            BravaisLattice::BCT => Some(body_centred_tetragonal(cell)),
            BravaisLattice::ORC => Some(orthorhombic()),
            BravaisLattice::ORCF => Some(face_centred_orthorhombic(cell)),
            BravaisLattice::ORCI => Some(body_centred_orthorhombic(cell)),
            BravaisLattice::ORCC => Some(base_centred_orthorhombic(cell)),
            BravaisLattice::HEX => Some(hexagonal()),
            BravaisLattice::RHL => Some(rhombohedral(cell.angles().x)),
            BravaisLattice::MCL => Some(monoclinic(cell)),
            BravaisLattice::MCLC => Some(base_centred_monoclinic(cell)),
            BravaisLattice::TRI => Some(triclinic()),
        }
    }

    pub fn identify_bravais(cell: &Cell, tolerance: f64) -> Result<BravaisLattice> {
        if !cell.is_invertible() {
            return Err(FastAtomsError::electronic(
                "identifying a lattice needs a cell that spans three dimensions",
            ));
        }
        let mut lattice_only = Atoms::from_symbols(&["H".into()], vec![0.0, 0.0, 0.0], *cell)?;
        lattice_only.set_pbc([true, true, true]);

        let analysis = analyse_cell(&lattice_only, tolerance).map_err(|e| {
            FastAtomsError::electronic(format!("could not identify the lattice: {}", e))
        })?;

        Ok(match analysis.system {
            CrystalSystem::Cubic => match analysis.centring {
                Centring::F => BravaisLattice::FCC,
                Centring::I => BravaisLattice::BCC,
                _ => BravaisLattice::CUB,
            },
            CrystalSystem::Tetragonal => {
                if analysis.centring == Centring::I {
                    BravaisLattice::BCT
                } else {
                    BravaisLattice::TET
                }
            }
            CrystalSystem::Orthorhombic => match analysis.centring {
                Centring::F => BravaisLattice::ORCF,
                Centring::I => BravaisLattice::ORCI,
                Centring::A | Centring::B | Centring::C => BravaisLattice::ORCC,
                _ => BravaisLattice::ORC,
            },
            CrystalSystem::Hexagonal => BravaisLattice::HEX,
            CrystalSystem::Trigonal => {
                if analysis.centring == Centring::R {
                    BravaisLattice::RHL
                } else {
                    BravaisLattice::HEX
                }
            }
            CrystalSystem::Monoclinic => {
                if analysis.centring == Centring::P {
                    BravaisLattice::MCL
                } else {
                    BravaisLattice::MCLC
                }
            }
            CrystalSystem::Triclinic => BravaisLattice::TRI,
        })
    }

    pub fn special_points(cell: &Cell, tolerance: f64) -> Result<BTreeMap<String, Vec3>> {
        let lattice = identify_bravais(cell, tolerance)?;
        let table = table_for(lattice, cell).ok_or_else(|| {
            FastAtomsError::electronic(format!(
                "the special points of the {} lattice are not tabulated in this build; give the path explicitly with bandpath_from_points",
                bravais_name(lattice)
            ))
        })?;
        Ok(table.points)
    }

    pub fn default_path(cell: &Cell, tolerance: f64) -> Result<String> {
        let lattice = identify_bravais(cell, tolerance)?;
        let table = table_for(lattice, cell).ok_or_else(|| {
            FastAtomsError::electronic(format!(
                "there is no conventional path for the {} lattice in this build",
                bravais_name(lattice)
            ))
        })?;
        Ok(table.path)
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct BandPath {
        pub kpoints: Vec<Vec3>,
        pub distances: Vec<f64>,
        pub labels: Vec<String>,
        pub special_distances: Vec<f64>,
        pub special_labels: Vec<String>,
        pub path: String,
        pub lattice: BravaisLattice,
    }

    impl Default for BandPath {
        fn default() -> Self {
            Self {
                kpoints: Vec::new(),
                distances: Vec::new(),
                labels: Vec::new(),
                special_distances: Vec::new(),
                special_labels: Vec::new(),
                path: String::new(),
                lattice: BravaisLattice::TRI,
            }
        }
    }

    impl BandPath {
        pub fn size(&self) -> usize {
            self.kpoints.len()
        }

        pub fn to_string_repr(&self) -> String {
            format!(
                "BandPath({}, {} points, {})",
                self.path,
                self.size(),
                bravais_name(self.lattice)
            )
        }
    }

    impl fmt::Display for BandPath {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    struct Run {
        corners: Vec<Vec3>,
        labels: Vec<String>,
    }

    fn sample(cell: &Cell, runs: &[Run], points: i32) -> Result<BandPath> {
        if !cell.is_invertible() {
            return Err(FastAtomsError::electronic(
                "a band path needs a cell that spans three dimensions",
            ));
        }
        let mut corner_count = 0usize;
        for run in runs {
            if run.corners.len() < 2 {
                return Err(FastAtomsError::electronic(
                    "each run of a path needs at least two points",
                ));
            }
            corner_count += run.corners.len();
        }
        if corner_count < 2 {
            return Err(FastAtomsError::electronic(
                "a path needs at least two points",
            ));
        }
        if points < (corner_count as i32) {
            return Err(FastAtomsError::electronic(format!(
                "asked for {} k-points on a path with {} corners",
                points, corner_count
            )));
        }

        let reciprocal = cell.reciprocal();
        let length_of = |a: Vec3, b: Vec3| -> f64 {
            let diff = b - a;
            (2.0 * PI * (diff * reciprocal)).norm()
        };

        let mut total = 0.0;
        for run in runs {
            for k in 0..(run.corners.len() - 1) {
                total += length_of(run.corners[k], run.corners[k + 1]);
            }
        }

        let mut out = BandPath::default();
        let mut travelled = 0.0;
        for run in runs {
            for k in 0..(run.corners.len() - 1) {
                let length = length_of(run.corners[k], run.corners[k + 1]);
                let steps = if total > 0.0 && length > 0.0 {
                    (((points as f64) * length / total).round() as i32).max(1)
                } else {
                    1
                };
                for step in 0..steps {
                    let t = (step as f64) / (steps as f64);
                    let kp = run.corners[k] + (run.corners[k + 1] - run.corners[k]) * t;
                    out.kpoints.push(kp);
                    out.distances.push(travelled + t * length);
                    out.labels.push(if step == 0 && !run.labels.is_empty() {
                        run.labels[k].clone()
                    } else {
                        String::new()
                    });
                }
                travelled += length;
            }
            out.kpoints.push(*run.corners.last().unwrap());
            out.distances.push(travelled);
            out.labels.push(if run.labels.is_empty() {
                String::new()
            } else {
                run.labels.last().unwrap().clone()
            });
        }

        for (k, label) in out.labels.iter().enumerate() {
            if !label.is_empty() {
                out.special_distances.push(out.distances[k]);
                out.special_labels.push(label.clone());
            }
        }
        Ok(out)
    }

    pub fn bandpath_from_points(
        cell: &Cell,
        corners: &[Vec3],
        labels: &[String],
        points: i32,
    ) -> Result<BandPath> {
        if !labels.is_empty() && labels.len() != corners.len() {
            return Err(FastAtomsError::electronic(format!(
                "there are {} labels for {} points",
                labels.len(),
                corners.len()
            )));
        }
        sample(
            cell,
            &[Run {
                corners: corners.to_vec(),
                labels: labels.to_vec(),
            }],
            points,
        )
    }

    pub fn bandpath(cell: &Cell, path: &str, points: i32, tolerance: f64) -> Result<BandPath> {
        let lattice = identify_bravais(cell, tolerance)?;
        let table = table_for(lattice, cell).ok_or_else(|| {
            FastAtomsError::electronic(format!(
                "the {} lattice has no tabulated special points in this build; give the corners explicitly with bandpath_from_points",
                bravais_name(lattice)
            ))
        })?;
        let wanted = if path.is_empty() {
            table.path.clone()
        } else {
            path.to_string()
        };

        let mut runs = Vec::new();
        for piece in wanted.split(',') {
            let bytes = piece.as_bytes();
            let mut run = Run {
                corners: Vec::new(),
                labels: Vec::new(),
            };
            let mut k = 0usize;
            while k < bytes.len() {
                let mut label = String::new();
                label.push(bytes[k] as char);
                k += 1;
                while k < bytes.len() && (bytes[k] as char).is_ascii_digit() {
                    label.push(bytes[k] as char);
                    k += 1;
                }
                let pt = table.points.get(&label).ok_or_else(|| {
                    FastAtomsError::electronic(format!(
                        "'{}' is not a special point of the {} lattice",
                        label,
                        bravais_name(lattice)
                    ))
                })?;
                run.corners.push(*pt);
                run.labels.push(label);
            }
            if !run.corners.is_empty() {
                runs.push(run);
            }
        }

        let mut out = sample(cell, &runs, points)?;
        out.path = wanted;
        out.lattice = lattice;
        Ok(out)
    }
}

pub mod transport;

pub use bandpath::*;
pub use bands::*;
pub use dos::*;
pub use transport::*;
