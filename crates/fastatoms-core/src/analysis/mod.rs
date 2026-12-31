pub mod stress {
    use crate::calculators::results::voigt_to_matrix;
    use crate::core::atoms::Atoms;
    use crate::core::vec3::{Mat3, Vec3};
    use crate::error::Result;

    pub fn kinetic_stress(atoms: &Atoms) -> Mat3 {
        let mut stress = Mat3::default();
        if !atoms.cell().is_invertible() {
            return stress;
        }
        let velocities = atoms.velocities();
        let masses = atoms.masses();

        for i in 0..atoms.size() {
            let v = Vec3::load(&velocities[3 * i..3 * i + 3]);
            let m = masses[i];
            for a in 0..3 {
                for b in 0..3 {
                    stress[(a, b)] += m * v[a] * v[b];
                }
            }
        }

        let scale = -1.0 / atoms.volume();
        for value in &mut stress.m {
            *value *= scale;
        }
        stress
    }

    pub fn total_stress(atoms: &mut Atoms) -> Result<Mat3> {
        let mut stress = voigt_to_matrix(&atoms.get_stress()?);
        let kinetic = kinetic_stress(atoms);
        for k in 0..9 {
            stress.m[k] += kinetic.m[k];
        }
        Ok(stress)
    }

    pub fn instantaneous_pressure(atoms: &mut Atoms) -> Result<f64> {
        let stress = total_stress(atoms)?;
        Ok(-(stress[(0, 0)] + stress[(1, 1)] + stress[(2, 2)]) / 3.0)
    }
}

pub mod rdf {
    use std::f64::consts::PI;
    use std::fmt;

    use crate::core::atoms::Atoms;
    use crate::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
    use crate::error::{FastAtomsError, Result};

    #[derive(Clone, Debug, PartialEq)]
    pub struct RDFOptions {
        pub rmax: f64,
        pub bins: i32,
        pub first: Vec<String>,
        pub second: Vec<String>,
    }

    impl Default for RDFOptions {
        fn default() -> Self {
            Self {
                rmax: 10.0,
                bins: 200,
                first: Vec::new(),
                second: Vec::new(),
            }
        }
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct RadialDistribution {
        pub r: Vec<f64>,
        pub g: Vec<f64>,
        pub counts: Vec<f64>,
        pub coordination: Vec<f64>,
        pub rmax: f64,
        pub bin_width: f64,
        pub frames: i32,
        pub first_atoms: f64,
        pub second_atoms: f64,
        pub density: f64,
        pub volume: f64,
        pub reliable_rmax: f64,
        pub label: String,
    }

    impl RadialDistribution {
        pub fn size(&self) -> usize {
            self.r.len()
        }

        pub fn to_string_repr(&self) -> String {
            format!(
                "RadialDistribution({}, {} bins to {} A, {} frame{})",
                self.label,
                self.size(),
                self.rmax,
                self.frames,
                if self.frames == 1 { "" } else { "s" }
            )
        }
    }

    impl fmt::Display for RadialDistribution {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    fn selected(atoms: &Atoms, index: usize, species: &[String]) -> Result<bool> {
        if species.is_empty() {
            return Ok(true);
        }
        let symbol = atoms.symbol(index)?;
        Ok(species.iter().any(|s| s == &symbol))
    }

    fn selection_label(species: &[String]) -> String {
        if species.is_empty() {
            "all".to_string()
        } else {
            species.join(",")
        }
    }

    #[derive(Clone, Debug)]
    pub struct RadialDistributionAccumulator {
        options: RDFOptions,
        counts: Vec<f64>,
        frames: i32,
        first_atoms: f64,
        second_atoms: f64,
        volume: f64,
        reliable_rmax: f64,
        natoms: usize,
    }

    impl RadialDistributionAccumulator {
        pub fn new(options: RDFOptions) -> Result<Self> {
            if !(options.rmax > 0.0) {
                return Err(FastAtomsError::analysis("rmax must be positive"));
            }
            if options.bins < 1 {
                return Err(FastAtomsError::analysis("a histogram needs at least one bin"));
            }
            let counts = vec![0.0; options.bins as usize];
            Ok(Self {
                options,
                counts,
                frames: 0,
                first_atoms: 0.0,
                second_atoms: 0.0,
                volume: 0.0,
                reliable_rmax: 0.0,
                natoms: 0,
            })
        }

        pub fn frames(&self) -> i32 {
            self.frames
        }

        pub fn add(&mut self, frame: &Atoms) -> Result<()> {
            if frame.empty() {
                return Err(FastAtomsError::analysis("cannot bin an empty frame"));
            }
            if !frame.cell().is_invertible() {
                return Err(FastAtomsError::analysis(
                    "g(r) needs a cell: without one there is no density to normalise against",
                ));
            }
            if self.frames > 0 && frame.size() != self.natoms {
                return Err(FastAtomsError::analysis(format!(
                    "frame {} has {} atoms where the first had {}; g(r) averages over frames and needs them to match",
                    self.frames,
                    frame.size(),
                    self.natoms
                )));
            }
            self.natoms = frame.size();

            let mut in_first = vec![false; frame.size()];
            let mut in_second = vec![false; frame.size()];
            let mut first_count = 0.0;
            let mut second_count = 0.0;
            for k in 0..frame.size() {
                in_first[k] = selected(frame, k, &self.options.first)?;
                in_second[k] = selected(frame, k, &self.options.second)?;
                if in_first[k] {
                    first_count += 1.0;
                }
                if in_second[k] {
                    second_count += 1.0;
                }
            }

            let list = build_neighbor_list(
                frame,
                &NeighborListOptions {
                    cutoff: self.options.rmax,
                    full: false,
                    store_vectors: false,
                    store_distances: true,
                    ..NeighborListOptions::default()
                },
            )?;

            let scale = (self.options.bins as f64) / self.options.rmax;
            for p in 0..list.size() {
                let distance = list.distances[p];
                if !(distance < self.options.rmax) || distance <= 0.0 {
                    continue;
                }
                let bin = (distance * scale) as usize;
                if bin >= self.counts.len() {
                    continue;
                }
                let a = list.i[p] as usize;
                let b = list.j[p] as usize;
                if in_first[a] && in_second[b] {
                    self.counts[bin] += 1.0;
                }
                if in_first[b] && in_second[a] {
                    self.counts[bin] += 1.0;
                }
            }

            self.first_atoms += first_count;
            self.second_atoms += second_count;
            self.volume += frame.volume();
            let heights = frame.cell().heights();
            let half = 0.5 * heights.x.min(heights.y).min(heights.z);
            self.reliable_rmax = if self.frames == 0 {
                half
            } else {
                self.reliable_rmax.min(half)
            };
            self.frames += 1;
            Ok(())
        }

        pub fn result(&self) -> Result<RadialDistribution> {
            if self.frames == 0 {
                return Err(FastAtomsError::analysis("no frames have been added"));
            }
            let frames_f = self.frames as f64;
            let first_atoms = self.first_atoms / frames_f;
            let second_atoms = self.second_atoms / frames_f;
            let volume = self.volume / frames_f;
            let width = self.options.rmax / (self.options.bins as f64);
            let density = if volume > 0.0 { second_atoms / volume } else { 0.0 };

            let same = self.options.first == self.options.second;
            let partners = if same { second_atoms - 1.0 } else { second_atoms };
            let pair_density = if volume > 0.0 {
                first_atoms * partners / volume
            } else {
                0.0
            };

            let nbins = self.counts.len();
            let mut r = Vec::with_capacity(nbins);
            let mut g = Vec::with_capacity(nbins);
            let mut coordination = Vec::with_capacity(nbins);
            let mut running = 0.0;

            for (k, &count) in self.counts.iter().enumerate() {
                let inner = (k as f64) * width;
                let outer = inner + width;
                r.push(0.5 * (inner + outer));

                let shell = (4.0 / 3.0) * PI * (outer * outer * outer - inner * inner * inner);
                let ideal = pair_density * shell * frames_f;
                g.push(if ideal > 0.0 { count / ideal } else { 0.0 });

                running += if first_atoms > 0.0 {
                    count / (first_atoms * frames_f)
                } else {
                    0.0
                };
                coordination.push(running);
            }

            Ok(RadialDistribution {
                r,
                g,
                counts: self.counts.clone(),
                coordination,
                rmax: self.options.rmax,
                bin_width: width,
                frames: self.frames,
                first_atoms,
                second_atoms,
                density,
                volume,
                reliable_rmax: self.reliable_rmax,
                label: format!(
                    "{}-{}",
                    selection_label(&self.options.first),
                    selection_label(&self.options.second)
                ),
            })
        }
    }

    pub fn radial_distribution_frames(
        frames: &[Atoms],
        options: RDFOptions,
    ) -> Result<RadialDistribution> {
        if frames.is_empty() {
            return Err(FastAtomsError::analysis(
                "a trajectory needs at least one frame",
            ));
        }
        let mut accumulator = RadialDistributionAccumulator::new(options)?;
        for frame in frames {
            accumulator.add(frame)?;
        }
        accumulator.result()
    }

    pub fn radial_distribution(atoms: &Atoms, options: RDFOptions) -> Result<RadialDistribution> {
        let mut accumulator = RadialDistributionAccumulator::new(options)?;
        accumulator.add(atoms)?;
        accumulator.result()
    }
}

pub mod structure_factor {
    use std::f64::consts::PI;
    use std::fmt;

    use crate::analysis::rdf::RadialDistribution;
    use crate::core::atoms::Atoms;
    use crate::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
    use crate::core::vec3::dot;
    use crate::error::{FastAtomsError, Result};

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct StructureFactor {
        pub q: Vec<f64>,
        pub s: Vec<f64>,
        pub weight: Vec<f64>,
        pub frames: i32,
        pub method: String,
    }

    impl StructureFactor {
        pub fn size(&self) -> usize {
            self.q.len()
        }

        pub fn to_string_repr(&self) -> String {
            format!(
                "StructureFactor({}, {} points, {} frame{})",
                self.method,
                self.size(),
                self.frames,
                if self.frames == 1 { "" } else { "s" }
            )
        }
    }

    impl fmt::Display for StructureFactor {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct StructureFactorOptions {
        pub qmin: f64,
        pub qmax: f64,
        pub points: i32,
        pub lorch: bool,
        pub rmax: f64,
    }

    impl Default for StructureFactorOptions {
        fn default() -> Self {
            Self {
                qmin: 0.5,
                qmax: 15.0,
                points: 300,
                lorch: true,
                rmax: 0.0,
            }
        }
    }

    fn sinc(x: f64) -> f64 {
        if x.abs() < 1e-8 {
            1.0 - x * x / 6.0
        } else {
            x.sin() / x
        }
    }

    fn lorch(r: f64, rmax: f64) -> f64 {
        if rmax <= 0.0 {
            1.0
        } else {
            sinc(PI * r / rmax)
        }
    }

    fn q_grid(options: &StructureFactorOptions) -> Result<Vec<f64>> {
        if options.points < 1 {
            return Err(FastAtomsError::analysis(
                "S(q) needs at least one q point",
            ));
        }
        if !(options.qmax > options.qmin) || options.qmin < 0.0 {
            return Err(FastAtomsError::analysis(
                "the q range must run upwards from a non-negative qmin",
            ));
        }
        let step = if options.points == 1 {
            0.0
        } else {
            (options.qmax - options.qmin) / ((options.points - 1) as f64)
        };
        Ok((0..options.points)
            .map(|k| options.qmin + (k as f64) * step)
            .collect())
    }

    pub fn structure_factor_debye(
        frames: &[Atoms],
        options: StructureFactorOptions,
    ) -> Result<StructureFactor> {
        if frames.is_empty() {
            return Err(FastAtomsError::analysis(
                "a trajectory needs at least one frame",
            ));
        }
        let q_vec = q_grid(&options)?;
        let mut s_vec = vec![0.0; q_vec.len()];

        for frame in frames {
            if frame.empty() {
                return Err(FastAtomsError::analysis("cannot transform an empty frame"));
            }
            let pbc = frame.pbc();
            let periodic = pbc[0] || pbc[1] || pbc[2];
            let mut rmax = options.rmax;
            if rmax <= 0.0 {
                if periodic && frame.cell().is_invertible() {
                    let h = frame.cell().heights();
                    rmax = 0.5 * h.x.min(h.y).min(h.z);
                } else {
                    for i in 0..frame.size() {
                        for j in (i + 1)..frame.size() {
                            rmax = rmax.max((frame.position(i) - frame.position(j)).norm());
                        }
                    }
                    rmax *= 1.001;
                }
            }
            if !(rmax > 0.0) {
                return Err(FastAtomsError::analysis(
                    "no pairs to sum: the frame has no extent",
                ));
            }

            let distances = if periodic && frame.cell().is_invertible() {
                build_neighbor_list(
                    frame,
                    &NeighborListOptions {
                        cutoff: rmax,
                        full: false,
                        store_vectors: false,
                        store_distances: true,
                        ..NeighborListOptions::default()
                    },
                )?
                .distances
            } else {
                let mut dists = Vec::new();
                for i in 0..frame.size() {
                    for j in (i + 1)..frame.size() {
                        let d = (frame.position(i) - frame.position(j)).norm();
                        if d < rmax {
                            dists.push(d);
                        }
                    }
                }
                dists
            };

            let n = frame.size() as f64;
            let subtract_background = periodic && frame.cell().is_invertible();
            let density = if subtract_background {
                n / frame.volume()
            } else {
                0.0
            };

            for (k, &q) in q_vec.iter().enumerate() {
                let mut sum = 0.0;
                for &r in &distances {
                    let window = if options.lorch { lorch(r, rmax) } else { 1.0 };
                    sum += sinc(q * r) * window;
                }
                let mut value = 2.0 * sum / n;
                if subtract_background {
                    let ksteps = 2000;
                    let step = rmax / (ksteps as f64);
                    let mut background = 0.0;
                    for step_index in 0..ksteps {
                        let r = ((step_index as f64) + 0.5) * step;
                        let window = if options.lorch { lorch(r, rmax) } else { 1.0 };
                        background += r * r * sinc(q * r) * window * step;
                    }
                    value -= 4.0 * PI * density * background;
                }
                s_vec[k] += value;
            }
        }

        let nframes = frames.len() as f64;
        for value in &mut s_vec {
            *value = 1.0 + *value / nframes;
        }

        Ok(StructureFactor {
            q: q_vec,
            s: s_vec,
            weight: Vec::new(),
            frames: frames.len() as i32,
            method: "debye".to_string(),
        })
    }

    pub fn structure_factor_from_rdf(
        rdf: &RadialDistribution,
        options: StructureFactorOptions,
    ) -> Result<StructureFactor> {
        if rdf.size() == 0 {
            return Err(FastAtomsError::analysis("that g(r) is empty"));
        }
        let q_vec = q_grid(&options)?;
        let mut s_vec = Vec::with_capacity(q_vec.len());
        let rmax = if options.rmax > 0.0 {
            options.rmax
        } else {
            rdf.rmax
        };

        for &q in &q_vec {
            let mut integral = 0.0;
            for k in 0..rdf.size() {
                let r = rdf.r[k];
                if r > rmax {
                    break;
                }
                let window = if options.lorch { lorch(r, rmax) } else { 1.0 };
                integral += r * r * (rdf.g[k] - 1.0) * sinc(q * r) * window * rdf.bin_width;
            }
            s_vec.push(1.0 + 4.0 * PI * rdf.density * integral);
        }

        Ok(StructureFactor {
            q: q_vec,
            s: s_vec,
            weight: Vec::new(),
            frames: rdf.frames,
            method: "rdf".to_string(),
        })
    }

    pub fn structure_factor_reciprocal(
        frames: &[Atoms],
        qmax: f64,
        bins: i32,
    ) -> Result<StructureFactor> {
        if frames.is_empty() {
            return Err(FastAtomsError::analysis(
                "a trajectory needs at least one frame",
            ));
        }
        if !(qmax > 0.0) {
            return Err(FastAtomsError::analysis("qmax must be positive"));
        }
        if bins < 1 {
            return Err(FastAtomsError::analysis("a histogram needs at least one bin"));
        }

        let nbins = bins as usize;
        let mut sums = vec![0.0; nbins];
        let mut weights = vec![0.0; nbins];

        for frame in frames {
            if !frame.cell().is_invertible() {
                return Err(FastAtomsError::analysis(
                    "summing over the reciprocal lattice needs a cell",
                ));
            }
            let reciprocal = frame.cell().reciprocal();
            let b1 = reciprocal.row(0);
            let b2 = reciprocal.row(1);
            let b3 = reciprocal.row(2);
            let lengths = frame.cell().lengths();

            let n1 = (qmax * lengths.x / (2.0 * PI)).ceil() as i32 + 1;
            let n2 = (qmax * lengths.y / (2.0 * PI)).ceil() as i32 + 1;
            let n3 = (qmax * lengths.z / (2.0 * PI)).ceil() as i32 + 1;

            let scale = (bins as f64) / qmax;
            let natoms = frame.size() as f64;

            for h in -n1..=n1 {
                for k in -n2..=n2 {
                    for l in -n3..=n3 {
                        if h == 0 && k == 0 && l == 0 {
                            continue;
                        }
                        let q =
                            (b1 * (h as f64) + b2 * (k as f64) + b3 * (l as f64)) * (2.0 * PI);
                        let magnitude = q.norm();
                        if magnitude >= qmax {
                            continue;
                        }
                        let mut real = 0.0;
                        let mut imag = 0.0;
                        for a in 0..frame.size() {
                            let phase = dot(q, frame.position(a));
                            real += phase.cos();
                            imag += phase.sin();
                        }
                        let bin = (magnitude * scale) as usize;
                        if bin < sums.len() {
                            sums[bin] += (real * real + imag * imag) / natoms;
                            weights[bin] += 1.0;
                        }
                    }
                }
            }
        }

        let width = qmax / (bins as f64);
        let mut q = Vec::with_capacity(nbins);
        let mut s = Vec::with_capacity(nbins);
        for k in 0..nbins {
            q.push(((k as f64) + 0.5) * width);
            s.push(if weights[k] > 0.0 {
                sums[k] / weights[k]
            } else {
                0.0
            });
        }

        Ok(StructureFactor {
            q,
            s,
            weight: weights,
            frames: frames.len() as i32,
            method: "reciprocal".to_string(),
        })
    }
}

pub mod surface_tension {
    use std::fmt;

    use crate::analysis::stress::total_stress;
    use crate::core::atoms::Atoms;
    use crate::core::vec3::Mat3;
    use crate::error::{FastAtomsError, Result};

    pub const MILLI_NEWTON_PER_METRE: f64 = 16021.766208;

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct SurfaceTension {
        pub gamma: f64,
        pub gamma_m_n_per_m: f64,
        pub standard_error: f64,
        pub standard_error_m_n_per_m: f64,
        pub per_frame: Vec<f64>,
        pub mean_pressure: Mat3,
        pub normal: i32,
        pub frames: i32,
    }

    impl SurfaceTension {
        pub fn to_string_repr(&self) -> String {
            let axis = match self.normal {
                0 => 'x',
                1 => 'y',
                _ => 'z',
            };
            format!(
                "SurfaceTension({} +/- {} mN/m, normal={}, {} frame{})",
                self.gamma_m_n_per_m,
                self.standard_error_m_n_per_m,
                axis,
                self.frames,
                if self.frames == 1 { "" } else { "s" }
            )
        }
    }

    impl fmt::Display for SurfaceTension {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    fn check_axis(normal: i32) -> Result<()> {
        if !(0..=2).contains(&normal) {
            return Err(FastAtomsError::analysis(format!(
                "the interface normal must be 0, 1 or 2, not {}",
                normal
            )));
        }
        Ok(())
    }

    pub fn pressure_tensor(atoms: &mut Atoms) -> Result<Mat3> {
        let mut pressure = total_stress(atoms)?;
        for value in &mut pressure.m {
            *value = -*value;
        }
        Ok(pressure)
    }

    pub fn surface_tension_from_pressures(
        pressures: &[Mat3],
        lengths: &[f64],
        normal: i32,
    ) -> Result<SurfaceTension> {
        check_axis(normal)?;
        if pressures.is_empty() {
            return Err(FastAtomsError::analysis(
                "a trajectory needs at least one frame",
            ));
        }
        if pressures.len() != lengths.len() {
            return Err(FastAtomsError::analysis(format!(
                "there are {} pressure tensors but {} cell lengths",
                pressures.len(),
                lengths.len()
            )));
        }

        let n = normal as usize;
        let t1 = (n + 1) % 3;
        let t2 = (n + 2) % 3;

        let mut per_frame = Vec::with_capacity(pressures.len());
        let mut mean_pressure = Mat3::default();
        let inv_count = 1.0 / (pressures.len() as f64);

        for (f, p) in pressures.iter().enumerate() {
            let diff = p[(n, n)] - 0.5 * (p[(t1, t1)] + p[(t2, t2)]);
            per_frame.push(0.5 * lengths[f] * diff);
            for k in 0..9 {
                mean_pressure.m[k] += p.m[k] * inv_count;
            }
        }

        let gamma = per_frame.iter().sum::<f64>() * inv_count;
        let standard_error = if per_frame.len() > 1 {
            let mut variance = 0.0;
            for &value in &per_frame {
                let dev = value - gamma;
                variance += dev * dev;
            }
            variance /= (per_frame.len() - 1) as f64;
            (variance / (per_frame.len() as f64)).sqrt()
        } else {
            0.0
        };

        Ok(SurfaceTension {
            gamma,
            gamma_m_n_per_m: gamma * MILLI_NEWTON_PER_METRE,
            standard_error,
            standard_error_m_n_per_m: standard_error * MILLI_NEWTON_PER_METRE,
            per_frame,
            mean_pressure,
            normal,
            frames: pressures.len() as i32,
        })
    }

    pub fn surface_tension(frames: &mut [Atoms], normal: i32) -> Result<SurfaceTension> {
        check_axis(normal)?;
        if frames.is_empty() {
            return Err(FastAtomsError::analysis(
                "a trajectory needs at least one frame",
            ));
        }

        let mut pressures = Vec::with_capacity(frames.len());
        let mut lengths = Vec::with_capacity(frames.len());
        for frame in frames.iter_mut() {
            if !frame.cell().is_invertible() {
                return Err(FastAtomsError::analysis(
                    "surface tension needs a cell to measure the slab across",
                ));
            }
            pressures.push(pressure_tensor(frame)?);
            let h = frame.cell().heights();
            lengths.push(h[normal as usize]);
        }
        surface_tension_from_pressures(&pressures, &lengths, normal)
    }
}

pub mod diffraction;

/// Trajectory transport & vibrational analysis: PBC-unwrapped Mean Square
/// Displacement (`mean_square_displacement`), Velocity Autocorrelation
/// Function, and Vibrational Density of States (`vacf_vdos`).
pub mod trajectory_analysis {
    use std::f64::consts::PI;

    use crate::core::atoms::Atoms;
    use crate::core::units;
    use crate::core::vec3::Vec3;
    use crate::error::{FastAtomsError, Result};

    /// Mean Square Displacement `MSD(t)` and Einstein self-diffusion coefficient.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct MsdResult {
        /// Lag times in femtoseconds (`0, dt, 2*dt, ...`).
        pub times_fs: Vec<f64>,
        /// Isotropic MSD `⟨|r(t) - r(0)|²⟩` in `Å²`.
        pub msd_a2: Vec<f64>,
        /// Cartesian directional MSDs `[msd_x, msd_y, msd_z]` in `Å²`.
        pub msd_xyz_a2: Vec<[f64; 3]>,
        /// Self-diffusion coefficient `D = (1/6) d(MSD)/dt` in `Å²/fs`.
        pub diffusion_a2_per_fs: f64,
        /// Self-diffusion coefficient in `cm²/s` (`= 0.1 * D[Å²/fs]`).
        pub diffusion_cm2_per_s: f64,
        /// Number of selected atoms averaged over.
        pub natoms: usize,
    }

    /// Compute PBC-unwrapped Mean Square Displacement `MSD(t)` across a
    /// uniformly sampled trajectory `frames` separated by `timestep_fs` fs.
    ///
    /// - Automatically unwraps periodic boundary crossings between consecutive
    ///   frames using minimum-image increments so atoms diffusing across cell
    ///   boundaries produce continuous trajectories.
    /// - If `species` is `Some(Z)`, restricts the average to atoms with atomic
    ///   number `Z`.
    /// - Fits the Einstein diffusion coefficient `D = slope / 6` over the second
    ///   half of the lag window (`[n_lags/2 .. n_lags)`).
    pub fn mean_square_displacement(
        frames: &[Atoms],
        timestep_fs: f64,
        species: Option<i32>,
        max_lag: Option<usize>,
    ) -> Result<MsdResult> {
        if frames.len() < 2 {
            return Err(FastAtomsError::analysis(
                "msd: trajectory requires at least 2 frames",
            ));
        }
        if !(timestep_fs > 0.0) || !timestep_fs.is_finite() {
            return Err(FastAtomsError::analysis(
                "msd: timestep_fs must be positive and finite",
            ));
        }
        let nframes = frames.len();
        let nat_total = frames[0].size();
        for (fi, f) in frames.iter().enumerate() {
            if f.size() != nat_total {
                return Err(FastAtomsError::analysis(format!(
                    "msd: frame {} has {} atoms, expected {}",
                    fi,
                    f.size(),
                    nat_total
                )));
            }
        }
        let selected: Vec<usize> = match species {
            Some(z) => frames[0]
                .numbers()
                .iter()
                .enumerate()
                .filter_map(|(i, &num)| if num == z { Some(i) } else { None })
                .collect(),
            None => (0..nat_total).collect(),
        };
        if selected.is_empty() {
            return Err(FastAtomsError::analysis(
                "msd: no atoms match the requested species filter",
            ));
        }
        let nsel = selected.len();

        // Unwrap positions continuously across periodic boundaries
        let mut unwrapped: Vec<Vec<Vec3>> = Vec::with_capacity(nframes);
        unwrapped.push(selected.iter().map(|&i| frames[0].position(i)).collect());
        for t in 1..nframes {
            let cell = frames[t].cell();
            let pbc = cell.pbc();
            let use_pbc = (pbc[0] || pbc[1] || pbc[2]) && cell.is_invertible();
            let inv_cell = if use_pbc { *cell.inverse_matrix() } else { Default::default() };
            let mat_cell = if use_pbc { *cell.matrix() } else { Default::default() };
            let mut cur = Vec::with_capacity(nsel);
            for (si, &atom_idx) in selected.iter().enumerate() {
                let mut dr = frames[t].position(atom_idx) - frames[t - 1].position(atom_idx);
                if use_pbc {
                    let mut f = dr * inv_cell;
                    if pbc[0] { f.x -= f.x.round(); }
                    if pbc[1] { f.y -= f.y.round(); }
                    if pbc[2] { f.z -= f.z.round(); }
                    dr = f * mat_cell;
                }
                cur.push(unwrapped[t - 1][si] + dr);
            }
            unwrapped.push(cur);
        }

        let nlags = max_lag
            .unwrap_or(nframes / 2 + 1)
            .clamp(2, nframes);
        let mut times_fs = Vec::with_capacity(nlags);
        let mut msd_a2 = vec![0.0; nlags];
        let mut msd_xyz_a2 = vec![[0.0; 3]; nlags];

        for lag in 0..nlags {
            times_fs.push((lag as f64) * timestep_fs);
            if lag == 0 {
                continue;
            }
            let n_orig = nframes - lag;
            let mut sx = 0.0;
            let mut sy = 0.0;
            let mut sz = 0.0;
            for t0 in 0..n_orig {
                let r0 = &unwrapped[t0];
                let r1 = &unwrapped[t0 + lag];
                for i in 0..nsel {
                    let d = r1[i] - r0[i];
                    sx += d.x * d.x;
                    sy += d.y * d.y;
                    sz += d.z * d.z;
                }
            }
            let denom = (n_orig * nsel) as f64;
            sx /= denom;
            sy /= denom;
            sz /= denom;
            msd_xyz_a2[lag] = [sx, sy, sz];
            msd_a2[lag] = sx + sy + sz;
        }

        // Ordinary least-squares linear fit over [start..nlags) for D = slope / 6
        let start = (nlags / 2).min(nlags.saturating_sub(2));
        let mut mean_t = 0.0;
        let mut mean_y = 0.0;
        let count = (nlags - start) as f64;
        for i in start..nlags {
            mean_t += times_fs[i];
            mean_y += msd_a2[i];
        }
        mean_t /= count;
        mean_y /= count;
        let mut cov = 0.0;
        let mut var_t = 0.0;
        for i in start..nlags {
            let dt = times_fs[i] - mean_t;
            cov += dt * (msd_a2[i] - mean_y);
            var_t += dt * dt;
        }
        let slope = if var_t > 0.0 { cov / var_t } else { 0.0 };
        let diffusion_a2_per_fs = slope / 6.0;
        // 1 Å²/fs = 1e-16 cm² / 1e-15 s = 0.1 cm²/s
        let diffusion_cm2_per_s = diffusion_a2_per_fs * 0.1;

        Ok(MsdResult {
            times_fs,
            msd_a2,
            msd_xyz_a2,
            diffusion_a2_per_fs,
            diffusion_cm2_per_s,
            natoms: nsel,
        })
    }

    /// Velocity Autocorrelation Function `C_vv(t)` and Vibrational Density of States.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct VacfResult {
        /// Lag times in femtoseconds.
        pub times_fs: Vec<f64>,
        /// Normalized VACF `C_vv(t) / C_vv(0)` (`vacf[0] == 1.0`).
        pub vacf: Vec<f64>,
        /// Raw (unnormalized) VACF `⟨v(0)·v(t)⟩` in `(Å/fs)²`.
        pub raw_vacf_a2_per_fs2: Vec<f64>,
        /// Frequencies in THz (up to Nyquist `1 / (2 dt)`).
        pub frequencies_thz: Vec<f64>,
        /// Normalized vibrational density of states `g(ν)` (`∫ g(ν) dν ≈ 1`).
        pub vdos: Vec<f64>,
        /// Green–Kubo self-diffusion coefficient `D = (1/3) ∫ C_vv(t) dt` in `cm²/s`.
        pub green_kubo_cm2_per_s: f64,
    }

    /// Compute the Velocity Autocorrelation Function (`VACF`) and Vibrational
    /// Density of States (`VDOS`) via Hann-windowed cosine Fourier transform.
    ///
    /// Uses stored frame velocities (`atoms.velocities()` converted to `Å/fs`)
    /// when non-zero, and falls back to PBC-unwrapped finite-difference
    /// velocities if the trajectory frames do not store momenta/velocities.
    pub fn vacf_vdos(
        frames: &[Atoms],
        timestep_fs: f64,
        species: Option<i32>,
        max_lag: Option<usize>,
    ) -> Result<VacfResult> {
        if frames.len() < 3 {
            return Err(FastAtomsError::analysis(
                "vacf_vdos: trajectory requires at least 3 frames",
            ));
        }
        if !(timestep_fs > 0.0) || !timestep_fs.is_finite() {
            return Err(FastAtomsError::analysis(
                "vacf_vdos: timestep_fs must be positive and finite",
            ));
        }
        let nframes = frames.len();
        let nat_total = frames[0].size();
        let selected: Vec<usize> = match species {
            Some(z) => frames[0]
                .numbers()
                .iter()
                .enumerate()
                .filter_map(|(i, &num)| if num == z { Some(i) } else { None })
                .collect(),
            None => (0..nat_total).collect(),
        };
        if selected.is_empty() {
            return Err(FastAtomsError::analysis(
                "vacf_vdos: no atoms match the requested species filter",
            ));
        }
        let nsel = selected.len();

        // Check whether stored velocities are non-zero (convert internal Å/t_int -> Å/fs).
        let has_vel = frames.iter().any(|f| {
            f.velocities().iter().any(|&v| v.abs() > 1e-15)
        });
        let mut vels: Vec<Vec<Vec3>> = Vec::with_capacity(nframes);
        if has_vel {
            for f in frames {
                let v = f.velocities();
                vels.push(
                    selected
                        .iter()
                        .map(|&i| {
                            Vec3::new(v[3 * i], v[3 * i + 1], v[3 * i + 2]) * units::fs
                        })
                        .collect(),
                );
            }
        } else {
            // Central/forward finite-difference velocities in Å/fs
            for t in 0..nframes {
                let (t_prev, t_next, dt_eff) = if t == 0 {
                    (0, 1, timestep_fs)
                } else if t + 1 == nframes {
                    (nframes - 2, nframes - 1, timestep_fs)
                } else {
                    (t - 1, t + 1, 2.0 * timestep_fs)
                };
                let cell = frames[t].cell();
                let use_pbc = cell.any_pbc() && cell.is_invertible();
                let mut row = Vec::with_capacity(nsel);
                for &i in &selected {
                    let mut dr = frames[t_next].position(i) - frames[t_prev].position(i);
                    if use_pbc {
                        dr = cell.minimum_image(dr);
                    }
                    row.push(dr / dt_eff);
                }
                vels.push(row);
            }
        }

        let nlags = max_lag
            .unwrap_or(nframes / 2)
            .clamp(2, nframes);
        let mut times_fs = Vec::with_capacity(nlags);
        let mut raw_vacf_a2_per_fs2 = vec![0.0; nlags];
        for lag in 0..nlags {
            times_fs.push((lag as f64) * timestep_fs);
            let n_orig = nframes - lag;
            let mut sum = 0.0;
            for t0 in 0..n_orig {
                let v0 = &vels[t0];
                let v1 = &vels[t0 + lag];
                for i in 0..nsel {
                    sum += v0[i].dot(v1[i]);
                }
            }
            raw_vacf_a2_per_fs2[lag] = sum / ((n_orig * nsel) as f64);
        }

        let c0 = raw_vacf_a2_per_fs2[0];
        let vacf: Vec<f64> = if c0 > 1e-30 {
            raw_vacf_a2_per_fs2.iter().map(|&c| c / c0).collect()
        } else {
            vec![0.0; nlags]
        };

        // Green–Kubo D = (1/3) ∫ C_vv(t) dt (trapezoidal rule)
        let mut gk = 0.0;
        for lag in 1..nlags {
            gk += 0.5 * (raw_vacf_a2_per_fs2[lag - 1] + raw_vacf_a2_per_fs2[lag]) * timestep_fs;
        }
        let green_kubo_cm2_per_s = (gk / 3.0) * 0.1;

        // Cosine Fourier transform with Hann window for VDOS (frequencies in THz: 1000 / fs)
        let nyquist_thz = 500.0 / timestep_fs;
        let nfreq = nlags.max(32);
        let mut frequencies_thz = Vec::with_capacity(nfreq);
        let mut vdos = Vec::with_capacity(nfreq);
        let denom_win = (nlags - 1).max(1) as f64;
        for fi in 0..nfreq {
            let nu_thz = nyquist_thz * (fi as f64) / ((nfreq - 1) as f64);
            frequencies_thz.push(nu_thz);
            let omega_per_fs = 2.0 * PI * nu_thz * 1e-3;
            let mut acc = 0.5 * vacf[0];
            for lag in 1..nlags {
                let hann = 0.5 * (1.0 + (PI * (lag as f64) / denom_win).cos());
                let w = if lag + 1 == nlags { 0.5 } else { 1.0 };
                acc += w * vacf[lag] * hann * (omega_per_fs * times_fs[lag]).cos();
            }
            vdos.push((2.0 * acc * timestep_fs).max(0.0));
        }
        // Normalize VDOS integral to 1
        let df = if nfreq > 1 {
            frequencies_thz[1] - frequencies_thz[0]
        } else {
            1.0
        };
        let mut area = 0.0;
        for i in 1..nfreq {
            area += 0.5 * (vdos[i - 1] + vdos[i]) * df;
        }
        if area > 1e-30 {
            for v in &mut vdos {
                *v /= area;
            }
        }

        Ok(VacfResult {
            times_fs,
            vacf,
            raw_vacf_a2_per_fs2,
            frequencies_thz,
            vdos,
            green_kubo_cm2_per_s,
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::core::cell::Cell;

        #[test]
        fn msd_unwraps_pbc_crossings_and_recovers_ballistic_trajectory() {
            // Single atom drifting across a 10 A cubic box at v = 0.1 A/fs
            let dt = 1.0;
            let mut frames = Vec::new();
            for step in 0..40 {
                let x = ((step as f64) * 0.6).rem_euclid(10.0);
                frames.push(
                    Atoms::from_symbols(&["Ar".into()], vec![x, 0.0, 0.0], Cell::cubic(10.0))
                        .unwrap(),
                );
            }
            let res = mean_square_displacement(&frames, dt, None, Some(15)).unwrap();
            // After lag k, unwrapped displacement is 0.6 * k => MSD = 0.36 * k^2
            for k in 0..15 {
                let expected = (0.6 * k as f64).powi(2);
                assert!(
                    (res.msd_a2[k] - expected).abs() < 1e-9,
                    "lag {} msd={} expected={}",
                    k,
                    res.msd_a2[k],
                    expected
                );
            }
        }

        #[test]
        fn vacf_vdos_recovers_exact_harmonic_oscillator_frequency() {
            // Exact 1D harmonic oscillator at nu0 = 10 THz (period = 100 fs)
            let nu0_thz = 10.0_f64;
            let omega = 2.0 * PI * nu0_thz * 1e-3; // rad/fs
            let dt = 2.0_f64;
            let mut frames = Vec::new();
            for step in 0..256 {
                let t = (step as f64) * dt;
                let mut a = Atoms::from_symbols(
                    &["C".into()],
                    vec![(omega * t).sin(), 0.0, 0.0],
                    Cell::cubic(20.0),
                )
                .unwrap();
                // Velocity in internal units = v[Å/fs] / units::fs
                let vx_a_per_fs = omega * (omega * t).cos();
                a.set_velocities(&[vx_a_per_fs / units::fs, 0.0, 0.0]).unwrap();
                frames.push(a);
            }
            let res = vacf_vdos(&frames, dt, None, Some(128)).unwrap();
            assert!((res.vacf[0] - 1.0).abs() < 1e-12);
            let peak_idx = res
                .vdos
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let peak_nu = res.frequencies_thz[peak_idx];
            assert!(
                (peak_nu - nu0_thz).abs() < 2.5,
                "expected VDOS peak near {} THz, got {} THz",
                nu0_thz,
                peak_nu
            );
        }
    }
}

pub mod cna;

pub use cna::*;
pub use diffraction::*;
pub use rdf::*;
pub use stress::*;
pub use structure_factor::*;
pub use surface_tension::*;
pub use trajectory_analysis::*;
