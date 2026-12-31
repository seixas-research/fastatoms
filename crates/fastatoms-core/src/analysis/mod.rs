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

            let n1 = (qmax / (2.0 * PI * b1.norm())).ceil() as i32 + 1;
            let n2 = (qmax / (2.0 * PI * b2.norm())).ceil() as i32 + 1;
            let n3 = (qmax / (2.0 * PI * b3.norm())).ceil() as i32 + 1;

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
            let l = frame.cell().lengths();
            lengths.push(l[normal as usize]);
        }
        surface_tension_from_pressures(&pressures, &lengths, normal)
    }
}

pub mod diffraction;

pub use diffraction::*;
pub use rdf::*;
pub use stress::*;
pub use structure_factor::*;
pub use surface_tension::*;
