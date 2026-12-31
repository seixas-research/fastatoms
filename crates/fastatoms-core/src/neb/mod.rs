pub mod neb {
    use std::fmt;

    use crate::core::atoms::Atoms;
    use crate::core::vec3::Vec3;
    use crate::error::{FastAtomsError, Result};
    use crate::optimize::line_search::LineSearchKind;
    use crate::optimize::optimizer::Optimizer;
    use crate::optimize::types_math::{Evaluation, OptimizationResult};
    use crate::util::text::{format_general, lowercase};

    fn vec_dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    fn vec_norm(a: &[f64]) -> f64 {
        vec_dot(a, a).sqrt()
    }

    fn normalize(a: &mut [f64]) {
        let length = vec_norm(a);
        if length > 0.0 {
            for value in a {
                *value /= length;
            }
        }
    }

    fn max_row_norm(forces: &[f64]) -> f64 {
        let mut worst = 0.0f64;
        for chunk in forces.chunks_exact(3) {
            let mag = (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt();
            worst = worst.max(mag);
        }
        worst
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Tangent {
        Improved,
        Bisect,
        Upwind,
    }

    impl Default for Tangent {
        fn default() -> Self {
            Self::Improved
        }
    }

    pub fn tangent_name(tangent: Tangent) -> &'static str {
        match tangent {
            Tangent::Bisect => "bisect",
            Tangent::Upwind => "upwind",
            Tangent::Improved => "improved",
        }
    }

    pub fn tangent_from_string(name: &str) -> Result<Tangent> {
        match lowercase(name).as_str() {
            "improved" | "henkelman" => Ok(Tangent::Improved),
            "bisect" | "central" | "simple" => Ok(Tangent::Bisect),
            "upwind" => Ok(Tangent::Upwind),
            _ => Err(FastAtomsError::neb(format!(
                "neb: unknown tangent '{}'; expected improved, bisect or upwind",
                name
            ))),
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct NEBParameters {
        pub spring_constant: f64,
        pub climbing: bool,
        pub climb_threshold: f64,
        pub tangent: Tangent,
        pub variable_springs: bool,
        pub spring_softening: f64,
        pub minimum_image: bool,
        pub fixed_atoms: Vec<usize>,
    }

    impl Default for NEBParameters {
        fn default() -> Self {
            Self {
                spring_constant: 0.1,
                climbing: false,
                climb_threshold: 0.0,
                tangent: Tangent::Improved,
                variable_springs: false,
                spring_softening: 0.5,
                minimum_image: true,
                fixed_atoms: Vec::new(),
            }
        }
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct BandProfile {
        pub energies: Vec<f64>,
        pub distances: Vec<f64>,
        pub image_fmax: Vec<f64>,
        /// Parallel true-force projection `F_i · τ_i = -dE/ds` at each image (in `eV/Å`).
        pub tangent_forces: Vec<f64>,
        pub highest: usize,
        pub forward_barrier: f64,
        pub reverse_barrier: f64,
        pub reaction_energy: f64,
        pub climbing: bool,
    }

    impl BandProfile {
        /// Henkelman–Jónsson (2000) cubic Hermite spline interpolation of the
        /// minimum-energy path using both image energies `E_i` and parallel
        /// slopes `E'_i = -F_i · τ_i`. Returns `samples` `(s, E(s))` points.
        pub fn hermite_spline(&self, samples: usize) -> Vec<(f64, f64)> {
            let n = self.energies.len();
            if n < 2 || self.distances.len() != n || samples < 2 {
                return self
                    .distances
                    .iter()
                    .copied()
                    .zip(self.energies.iter().copied())
                    .collect();
            }
            let slopes: Vec<f64> = if self.tangent_forces.len() == n {
                self.tangent_forces.iter().map(|&f| -f).collect()
            } else {
                vec![0.0; n]
            };
            let s_total = *self.distances.last().unwrap();
            if !(s_total > 0.0) {
                return vec![(0.0, self.energies[0]); samples];
            }
            let mut out = Vec::with_capacity(samples);
            for k in 0..samples {
                let s = s_total * (k as f64) / ((samples - 1) as f64);
                let mut seg = 0usize;
                while seg + 2 < n && self.distances[seg + 1] < s {
                    seg += 1;
                }
                let s0 = self.distances[seg];
                let s1 = self.distances[seg + 1];
                let ds = s1 - s0;
                let e = if ds > 1e-14 {
                    let t = ((s - s0) / ds).clamp(0.0, 1.0);
                    let t2 = t * t;
                    let t3 = t2 * t;
                    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                    let h10 = t3 - 2.0 * t2 + t;
                    let h01 = -2.0 * t3 + 3.0 * t2;
                    let h11 = t3 - t2;
                    h00 * self.energies[seg]
                        + h10 * ds * slopes[seg]
                        + h01 * self.energies[seg + 1]
                        + h11 * ds * slopes[seg + 1]
                } else {
                    self.energies[seg]
                };
                out.push((s, e));
            }
            out
        }

        /// Estimate the interpolated saddle point `(s_saddle, E_saddle)` from
        /// the exact cubic Hermite spline (analytical critical points on each segment).
        pub fn hermite_saddle(&self) -> (f64, f64) {
            let curve = self.hermite_spline(401);
            curve
                .into_iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or((0.0, 0.0))
        }

        pub fn to_string_repr(&self) -> String {
            format!(
                "BandProfile({} images, forward barrier {} eV, reverse {} eV, reaction {} eV, highest image {}{}",
                self.energies.len(),
                format_general(self.forward_barrier, 6),
                format_general(self.reverse_barrier, 6),
                format_general(self.reaction_energy, 6),
                self.highest,
                if self.climbing { ", climbing)" } else { ")" }
            )
        }
    }

    impl fmt::Display for BandProfile {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    #[derive(Clone, Debug)]
    pub struct NEB {
        images: Vec<Atoms>,
        parameters: NEBParameters,
        natoms: usize,
        energies: Vec<f64>,
        forces: Vec<f64>,
        evaluated: bool,
        endpoints_evaluated: bool,
        climbing_active: bool,
    }

    impl NEB {
        pub fn new(images: Vec<Atoms>, parameters: NEBParameters) -> Result<Self> {
            Self::validate(&images, &parameters)?;
            let natoms = images[0].size();
            let nimages = images.len();
            Ok(Self {
                images,
                parameters,
                natoms,
                energies: vec![0.0; nimages],
                forces: vec![0.0; 3 * natoms * nimages],
                evaluated: false,
                endpoints_evaluated: false,
                climbing_active: false,
            })
        }

        fn validate(images: &[Atoms], parameters: &NEBParameters) -> Result<()> {
            if images.len() < 3 {
                return Err(FastAtomsError::neb(format!(
                    "neb: a band needs at least three images - two endpoints and something between them - but was given {}",
                    images.len()
                )));
            }
            let count = images[0].size();
            if count == 0 {
                return Err(FastAtomsError::neb("neb: the images have no atoms"));
            }
            for &atom in &parameters.fixed_atoms {
                if atom >= count {
                    return Err(FastAtomsError::neb(format!(
                        "neb: fixed atom {} does not exist in a system of {} atoms",
                        atom, count
                    )));
                }
            }
            for (index, atoms) in images.iter().enumerate() {
                if atoms.size() != count {
                    return Err(FastAtomsError::neb(format!(
                        "neb: image {} has {} atoms but image 0 has {}; every image must be the same system",
                        index,
                        atoms.size(),
                        count
                    )));
                }
                if atoms.numbers() != images[0].numbers() {
                    return Err(FastAtomsError::neb(format!(
                        "neb: image {} has different species from image 0; a band interpolates one system between two geometries, not one system into another",
                        index
                    )));
                }
                if !atoms.has_calculator() {
                    return Err(FastAtomsError::neb(format!(
                        "neb: image {} has no calculator; every image is evaluated independently, so each one needs one",
                        index
                    )));
                }
            }
            Ok(())
        }

        pub fn interpolate(
            initial: &Atoms,
            final_atoms: &Atoms,
            intermediate: usize,
            minimum_image: bool,
        ) -> Result<Vec<Atoms>> {
            if initial.size() != final_atoms.size() {
                return Err(FastAtomsError::neb(
                    "neb: the endpoints have different numbers of atoms",
                ));
            }
            if intermediate == 0 {
                return Err(FastAtomsError::neb(
                    "neb: interpolation needs at least one intermediate image",
                ));
            }

            let start = initial.positions();
            let stop = final_atoms.positions();

            let mut delta = vec![0.0; start.len()];
            let periodic =
                minimum_image && initial.cell().any_pbc() && initial.cell().is_invertible();
            for atom in 0..initial.size() {
                let mut step = Vec3::new(
                    stop[3 * atom] - start[3 * atom],
                    stop[3 * atom + 1] - start[3 * atom + 1],
                    stop[3 * atom + 2] - start[3 * atom + 2],
                );
                if periodic {
                    step = initial.cell().minimum_image(step);
                }
                step.store(&mut delta[3 * atom..3 * atom + 3]);
            }

            let mut band = Vec::with_capacity(intermediate + 2);
            band.push(initial.clone());
            for k in 1..=intermediate {
                let fraction = (k as f64) / ((intermediate + 1) as f64);
                let mut image = initial.clone();
                let mut positions = start.to_vec();
                for (p, &d) in positions.iter_mut().zip(delta.iter()) {
                    *p += fraction * d;
                }
                image.set_positions(&positions)?;
                band.push(image);
            }
            band.push(final_atoms.clone());
            Ok(band)
        }

        pub fn from_endpoints(
            initial: &Atoms,
            final_atoms: &Atoms,
            intermediate: usize,
            parameters: NEBParameters,
        ) -> Result<Self> {
            let mut band = Self::interpolate(
                initial,
                final_atoms,
                intermediate,
                parameters.minimum_image,
            )?;
            if let Some(calc) = initial.calculator().cloned() {
                for image in &mut band {
                    image.set_calculator(Some(calc.clone()));
                }
            }
            Self::new(band, parameters)
        }

        pub fn size(&self) -> usize {
            self.images.len()
        }

        pub fn movable(&self) -> usize {
            self.images.len() - 2
        }

        pub fn natoms(&self) -> usize {
            self.natoms
        }

        pub fn image(&self, index: usize) -> Result<&Atoms> {
            self.images.get(index).ok_or_else(|| {
                FastAtomsError::neb(format!(
                    "neb: image {} is out of range for a band of {}",
                    index,
                    self.images.len()
                ))
            })
        }

        pub fn image_mut(&mut self, index: usize) -> Result<&mut Atoms> {
            let count = self.images.len();
            if index < count {
                self.evaluated = false;
                if index == 0 || index + 1 == count {
                    self.endpoints_evaluated = false;
                }
            }
            self.images.get_mut(index).ok_or_else(|| {
                FastAtomsError::neb(format!(
                    "neb: image {} is out of range for a band of {}",
                    index, count
                ))
            })
        }

        pub fn images(&self) -> &[Atoms] {
            &self.images
        }

        pub fn parameters(&self) -> &NEBParameters {
            &self.parameters
        }

        pub fn set_parameters(&mut self, parameters: NEBParameters) {
            self.parameters = parameters;
        }

        pub fn ndof(&self) -> usize {
            3 * self.natoms * self.movable()
        }

        pub fn positions(&self) -> Vec<f64> {
            let mut x = vec![0.0; self.ndof()];
            let stride = 3 * self.natoms;
            for k in 1..(self.images.len() - 1) {
                let p = self.images[k].positions();
                x[(k - 1) * stride..k * stride].copy_from_slice(p);
            }
            x
        }

        pub fn set_positions(&mut self, x: &[f64]) -> Result<()> {
            if x.len() != self.ndof() {
                return Err(FastAtomsError::neb(format!(
                    "neb: expected {} coordinates for {} movable images, got {}",
                    self.ndof(),
                    self.movable(),
                    x.len()
                )));
            }
            let stride = 3 * self.natoms;
            for k in 1..(self.images.len() - 1) {
                let slice = &x[(k - 1) * stride..k * stride];
                self.images[k].move_to(slice)?;
            }
            self.evaluated = false;
            Ok(())
        }

        fn displacement(&self, a: usize, b: usize) -> Vec<f64> {
            let from = self.images[a].positions();
            let to = self.images[b].positions();
            let periodic = self.parameters.minimum_image
                && self.images[a].cell().any_pbc()
                && self.images[a].cell().is_invertible();

            let mut delta = vec![0.0; from.len()];
            for atom in 0..self.natoms {
                let mut step = Vec3::new(
                    to[3 * atom] - from[3 * atom],
                    to[3 * atom + 1] - from[3 * atom + 1],
                    to[3 * atom + 2] - from[3 * atom + 2],
                );
                if periodic {
                    step = self.images[a].cell().minimum_image(step);
                }
                step.store(&mut delta[3 * atom..3 * atom + 3]);
            }
            delta
        }

        /// Evaluate one image with a single atomic `[Energy, Forces]` request
        /// (preventing double DFT SCF calls from separate energy/force queries)
        /// and apply any attached constraints to forces.
        fn evaluate_single_image(atoms: &mut Atoms) -> Result<(f64, Vec<f64>)> {
            let calc_arc = atoms
                .calculator()
                .ok_or_else(|| {
                    FastAtomsError::neb(
                        "neb: image has no calculator attached",
                    )
                })?
                .clone();
            let (energy, mut forces) = {
                let mut guard = calc_arc
                    .lock()
                    .map_err(|_| FastAtomsError::runtime("calculator mutex poisoned"))?;
                guard.calculate(
                    atoms,
                    &[
                        crate::calculators::results::Property::Energy,
                        crate::calculators::results::Property::Forces,
                    ],
                )?;
                let res = guard.results();
                let e = res.energy.ok_or_else(|| {
                    FastAtomsError::neb("neb: calculator produced no potential energy")
                })?;
                (e, res.forces.clone())
            };
            atoms.adjust_forces(&mut forces)?;
            Ok((energy, forces))
        }

        /// Evaluate all movable images (and endpoints if not yet cached) using
        /// an explicit [`BatchCalculator`].
        pub fn evaluate_images_with_batch(
            &mut self,
            batch: &mut dyn crate::calculators::batch::BatchCalculator,
        ) -> Result<()> {
            let stride = 3 * self.natoms;
            let n = self.images.len();
            let props = crate::calculators::batch::PropertySet::ENERGY_FORCES;

            if !self.endpoints_evaluated {
                let mut endpoints = vec![self.images[0].clone(), self.images[n - 1].clone()];
                let res = batch.calculate_batch(&mut endpoints, props)?;
                for (slot, (ep_idx, r)) in [(0usize, &res[0]), (n - 1, &res[1])].into_iter().enumerate() {
                    self.energies[ep_idx] = r.energy.ok_or_else(|| {
                        FastAtomsError::neb("neb: batch calculator produced no endpoint energy")
                    })?;
                    let mut f = r.forces.clone();
                    endpoints[slot].adjust_forces(&mut f)?;
                    self.forces[ep_idx * stride..(ep_idx + 1) * stride].copy_from_slice(&f);
                }
                self.endpoints_evaluated = true;
            }

            if n > 2 {
                let results = batch.calculate_batch(&mut self.images[1..n - 1], props)?;
                for (offset, r) in results.into_iter().enumerate() {
                    let k = offset + 1;
                    self.energies[k] = r.energy.ok_or_else(|| {
                        FastAtomsError::neb("neb: batch calculator produced no image energy")
                    })?;
                    let mut f = r.forces;
                    self.images[k].adjust_forces(&mut f)?;
                    self.forces[k * stride..(k + 1) * stride].copy_from_slice(&f);
                }
            }
            self.evaluated = true;
            Ok(())
        }

        fn evaluate_images(&mut self) -> Result<()> {
            let stride = 3 * self.natoms;
            let n = self.images.len();

            // Check if all movable images share a single cloneable calculator
            // so we can run them in parallel via ParallelBatchCalculator.
            let shared_calc = self.images[1].calculator().cloned();
            let all_share_same = shared_calc.as_ref().is_some_and(|c0| {
                self.images[1..n - 1].iter().all(|img| {
                    img.calculator()
                        .is_some_and(|ci| std::sync::Arc::ptr_eq(c0, ci))
                })
            });

            if !self.endpoints_evaluated {
                for ep in [0usize, n - 1] {
                    let (e, f) = Self::evaluate_single_image(&mut self.images[ep])?;
                    self.energies[ep] = e;
                    self.forces[ep * stride..(ep + 1) * stride].copy_from_slice(&f);
                }
                self.endpoints_evaluated = true;
            }

            if all_share_same && n > 3 {
                if let Some(calc) = shared_calc {
                    use crate::calculators::batch::BatchCalculator;
                    let mut batch = crate::calculators::batch::ParallelBatchCalculator::new(calc);
                    let results = batch.calculate_batch(
                        &mut self.images[1..n - 1],
                        crate::calculators::batch::PropertySet::ENERGY_FORCES,
                    )?;
                    for (offset, r) in results.into_iter().enumerate() {
                        let k = offset + 1;
                        self.energies[k] = r.energy.ok_or_else(|| {
                            FastAtomsError::neb("neb: calculator produced no potential energy")
                        })?;
                        let mut f = r.forces;
                        self.images[k].adjust_forces(&mut f)?;
                        self.forces[k * stride..(k + 1) * stride].copy_from_slice(&f);
                    }
                    self.evaluated = true;
                    return Ok(());
                }
            }

            for k in 1..(n - 1) {
                let (e, f) = Self::evaluate_single_image(&mut self.images[k])?;
                self.energies[k] = e;
                self.forces[k * stride..(k + 1) * stride].copy_from_slice(&f);
            }
            self.evaluated = true;
            Ok(())
        }

        fn improved_tangent(&self, index: usize) -> Vec<f64> {
            let forward = self.displacement(index, index + 1);
            let backward = self.displacement(index - 1, index);

            let mut tau = vec![0.0; forward.len()];
            let previous = self.energies[index - 1];
            let current = self.energies[index];
            let next = self.energies[index + 1];

            if self.parameters.tangent == Tangent::Bisect {
                for k in 0..tau.len() {
                    tau[k] = forward[k] + backward[k];
                }
            } else if self.parameters.tangent == Tangent::Upwind {
                tau = if next > previous { forward } else { backward };
            } else if next > current && current > previous {
                tau = forward;
            } else if next < current && current < previous {
                tau = backward;
            } else {
                let up = (next - current).abs();
                let down = (previous - current).abs();
                let larger = up.max(down);
                let smaller = up.min(down);
                if larger == 0.0 {
                    // Flat energy plateau (V_{i-1} == V_i == V_{i+1}): fall back to bisect tangent.
                    for k in 0..tau.len() {
                        tau[k] = forward[k] + backward[k];
                    }
                } else {
                    let (a, b) = if next > previous {
                        (larger, smaller)
                    } else {
                        (smaller, larger)
                    };
                    for k in 0..tau.len() {
                        tau[k] = a * forward[k] + b * backward[k];
                    }
                }
            }

            normalize(&mut tau);
            tau
        }

        pub fn tangent(&mut self, index: usize) -> Result<Vec<f64>> {
            if index == 0 || index + 1 >= self.images.len() {
                return Err(FastAtomsError::neb(
                    "neb: the tangent is only defined for a movable image, not the endpoints",
                ));
            }
            if !self.evaluated {
                self.evaluate_images()?;
            }
            Ok(self.improved_tangent(index))
        }

        pub fn true_forces(&mut self) -> Result<Vec<f64>> {
            if !self.evaluated {
                self.evaluate_images()?;
            }
            Ok(self.forces.clone())
        }

        pub fn highest_image(&mut self) -> Result<usize> {
            if !self.evaluated {
                self.evaluate_images()?;
            }
            let mut best = 1usize;
            for k in 2..(self.images.len() - 1) {
                if self.energies[k] > self.energies[best] {
                    best = k;
                }
            }
            Ok(best)
        }

        fn project(&self, climbing: bool, climber: usize) -> Result<Vec<f64>> {
            let stride = 3 * self.natoms;
            let mut out = vec![0.0; self.ndof()];

            let reference = self.energies[0].max(*self.energies.last().unwrap());
            let mut highest_energy = self.energies[1];
            for k in 2..(self.images.len() - 1) {
                highest_energy = highest_energy.max(self.energies[k]);
            }

            let spring_between = |lower: usize| -> f64 {
                if !self.parameters.variable_springs {
                    return self.parameters.spring_constant;
                }
                let k_max = self.parameters.spring_constant;
                let k_min = k_max * self.parameters.spring_softening.clamp(0.0, 1.0);
                let energy = self.energies[lower].max(self.energies[lower + 1]);
                if energy <= reference || highest_energy <= reference {
                    return k_min;
                }
                let weight = (highest_energy - energy) / (highest_energy - reference);
                k_max - (k_max - k_min) * weight
            };

            for k in 1..(self.images.len() - 1) {
                let tau = self.improved_tangent(k);
                let f = &self.forces[k * stride..(k + 1) * stride];
                let parallel = vec_dot(f, &tau);

                let mut projected = vec![0.0; stride];
                if climbing && k == climber {
                    for c in 0..stride {
                        projected[c] = f[c] - 2.0 * parallel * tau[c];
                    }
                } else {
                    let forward = vec_norm(&self.displacement(k, k + 1));
                    let backward = vec_norm(&self.displacement(k - 1, k));
                    let spring =
                        spring_between(k) * forward - spring_between(k - 1) * backward;
                    for c in 0..stride {
                        projected[c] = f[c] - parallel * tau[c] + spring * tau[c];
                    }
                }

                for &atom in &self.parameters.fixed_atoms {
                    if 3 * atom + 2 < projected.len() {
                        projected[3 * atom] = 0.0;
                        projected[3 * atom + 1] = 0.0;
                        projected[3 * atom + 2] = 0.0;
                    }
                }
                self.images[k].adjust_forces(&mut projected)?;
                out[(k - 1) * stride..k * stride].copy_from_slice(&projected);
            }
            Ok(out)
        }

        pub fn forces(&mut self) -> Result<Vec<f64>> {
            if !self.evaluated {
                self.evaluate_images()?;
            }
            if !self.parameters.climbing {
                self.climbing_active = false;
                return self.project(false, 0);
            }

            let climber = self.highest_image()?;
            if !self.climbing_active && self.parameters.climb_threshold > 0.0 {
                let plain = self.project(false, climber)?;
                if max_row_norm(&plain) > self.parameters.climb_threshold {
                    return Ok(plain);
                }
            }
            self.climbing_active = true;
            self.project(true, climber)
        }

        pub fn fmax(&mut self) -> Result<f64> {
            Ok(max_row_norm(&self.forces()?))
        }

        pub fn is_climbing(&self) -> bool {
            self.climbing_active
        }

        pub fn evaluate(&mut self, x: &[f64]) -> Result<Evaluation> {
            self.set_positions(x)?;
            let f = self.forces()?;
            let gradient = f.into_iter().map(|v| -v).collect();
            let total: f64 = self.energies[1..(self.images.len() - 1)].iter().sum();
            Ok(Evaluation {
                energy: total,
                gradient,
            })
        }

        pub fn run(&mut self, optimizer: &mut dyn Optimizer) -> Result<OptimizationResult> {
            if optimizer.line_search_kind()? != LineSearchKind::None {
                return Err(FastAtomsError::neb(format!(
                    "neb: '{}' is configured with a line search, which the band force cannot support: it is not the gradient of any energy, so there is nothing for the search to decrease. Use the 'fire' optimizer, or pass line_search='none'.",
                    optimizer.name()
                )));
            }
            let mut x = self.positions();
            let result = {
                let mut objective = |trial: &[f64]| self.evaluate(trial);
                optimizer.minimize(&mut objective, &mut x)?
            };
            self.set_positions(&x)?;
            let _ = self.forces()?;
            Ok(result)
        }

        pub fn profile(&mut self) -> Result<BandProfile> {
            if !self.evaluated {
                self.evaluate_images()?;
            }
            let n = self.images.len();
            let mut distances = vec![0.0; n];
            for k in 1..n {
                distances[k] = distances[k - 1] + vec_norm(&self.displacement(k - 1, k));
            }

            let band = self.forces()?;
            let stride = 3 * self.natoms;
            let movable = self.movable();
            let mut image_fmax = vec![0.0; movable];
            for k in 0..movable {
                image_fmax[k] = max_row_norm(&band[k * stride..(k + 1) * stride]);
            }

            let mut tangent_forces = vec![0.0; n];
            for k in 0..n {
                let mut tau = if k == 0 {
                    self.displacement(0, 1)
                } else if k + 1 == n {
                    self.displacement(n - 2, n - 1)
                } else {
                    self.improved_tangent(k)
                };
                normalize(&mut tau);
                let f = &self.forces[k * stride..(k + 1) * stride];
                tangent_forces[k] = vec_dot(f, &tau);
            }

            let highest = self.highest_image()?;
            let forward_barrier = self.energies[highest] - self.energies[0];
            let reverse_barrier = self.energies[highest] - *self.energies.last().unwrap();
            let reaction_energy = *self.energies.last().unwrap() - self.energies[0];

            Ok(BandProfile {
                energies: self.energies.clone(),
                distances,
                image_fmax,
                tangent_forces,
                highest,
                forward_barrier,
                reverse_barrier,
                reaction_energy,
                climbing: self.climbing_active,
            })
        }

        pub fn to_string_repr(&self) -> String {
            let mut out = format!(
                "NEB({} images, {} atoms, k={}, tangent='{}'",
                self.images.len(),
                self.natoms,
                format_general(self.parameters.spring_constant, 6),
                tangent_name(self.parameters.tangent)
            );
            if self.parameters.climbing {
                if self.climbing_active {
                    out.push_str(", climbing");
                } else if self.parameters.climb_threshold > 0.0 {
                    out.push_str(&format!(
                        ", climbing once below {} eV/A",
                        format_general(self.parameters.climb_threshold, 6)
                    ));
                } else {
                    out.push_str(", climbing from the first step");
                }
            }
            out.push(')');
            out
        }
    }

    impl fmt::Display for NEB {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }
}

pub mod idpp {
    use std::sync::{Arc, Mutex};

    use crate::calculators::calculator::{Calculator, CalculatorState};
    use crate::calculators::results::Property;
    use crate::core::atoms::Atoms;
    use crate::core::vec3::Vec3;
    use crate::error::{FastAtomsError, Result};
    use crate::io::parameters::Value;
    use crate::neb::neb::{NEBParameters, NEB};
    use crate::optimize::algorithms::Fire;

    fn distance_matrix(atoms: &Atoms, mic: bool) -> Vec<f64> {
        atoms.all_distances(mic)
    }

    #[derive(Clone, Debug)]
    pub struct IDPPCalculator {
        state: CalculatorState,
        targets: Vec<f64>,
        natoms: usize,
        mic: bool,
        scale: f64,
    }

    impl IDPPCalculator {
        pub fn new(targets: Vec<f64>, natoms: usize, mic: bool) -> Self {
            let mut total = 0.0;
            for i in 0..natoms {
                for j in (i + 1)..natoms {
                    let target = targets[i * natoms + j];
                    if target > 0.0 {
                        total += 1.0 / (target * target * target * target);
                    }
                }
            }
            let scale = if total > 0.0 { 1.0 / total } else { 1.0 };
            Self {
                state: CalculatorState::new(Value::empty_map()).expect("empty map is valid"),
                targets,
                natoms,
                mic,
                scale,
            }
        }

        pub fn targets(&self) -> &[f64] {
            &self.targets
        }
    }

    impl Calculator for IDPPCalculator {
        fn name(&self) -> &str {
            "idpp"
        }

        fn implemented_properties(&self) -> Vec<Property> {
            vec![Property::Energy, Property::Forces]
        }

        fn state(&self) -> &CalculatorState {
            &self.state
        }

        fn state_mut(&mut self) -> &mut CalculatorState {
            &mut self.state
        }

        fn compute(&mut self, atoms: &Atoms, _properties: &[Property]) -> Result<()> {
            let n = atoms.size();
            if n != self.natoms {
                return Err(self.fail("the structure changed size between images"));
            }

            let mut energy = 0.0;
            let mut forces = vec![0.0; 3 * n];

            for i in 0..n {
                for j in (i + 1)..n {
                    let target = self.targets[i * n + j];
                    if target <= 0.0 {
                        continue;
                    }
                    let mut dr = atoms.distance_vector(i, j, self.mic)?;
                    let mut d = dr.norm();
                    if d < 1e-9 {
                        let axis = (i + j) % 3;
                        dr = Vec3::new(
                            if axis == 0 { 1e-6 } else { 0.0 },
                            if axis == 1 { 1e-6 } else { 0.0 },
                            if axis == 2 { 1e-6 } else { 0.0 },
                        );
                        d = 1e-6;
                    }
                    let weight = self.scale / (target * target * target * target);
                    let gap = d - target;
                    energy += weight * gap * gap;

                    let s = 2.0 * weight * gap / d;
                    forces[3 * i] += s * dr.x;
                    forces[3 * i + 1] += s * dr.y;
                    forces[3 * i + 2] += s * dr.z;
                    forces[3 * j] -= s * dr.x;
                    forces[3 * j + 1] -= s * dr.y;
                    forces[3 * j + 2] -= s * dr.z;
                }
            }

            self.state.results.energy = Some(energy);
            self.state.results.free_energy = Some(energy);
            self.state.results.forces = forces;
            Ok(())
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct IDPPOptions {
        pub fmax: f64,
        pub max_steps: i32,
        pub spring_constant: f64,
        pub minimum_image: bool,
    }

    impl Default for IDPPOptions {
        fn default() -> Self {
            Self {
                fmax: 0.1,
                max_steps: 200,
                spring_constant: 1.0,
                minimum_image: true,
            }
        }
    }

    pub fn idpp_interpolate(
        initial: &Atoms,
        final_atoms: &Atoms,
        images: usize,
        options: &IDPPOptions,
    ) -> Result<Vec<Atoms>> {
        if images < 3 {
            return Err(FastAtomsError::neb(
                "idpp: a band needs at least 3 images, including the endpoints",
            ));
        }

        let mut band = NEB::interpolate(initial, final_atoms, images - 2, options.minimum_image)?;

        for k in 1..(band.len() - 1) {
            let n_k = band[k].size();
            for a in 0..n_k {
                let seed = 2654435761u64.wrapping_mul((k * n_k + a + 1) as u64);
                let nudge = Vec3::new(
                    1e-3 * ((((seed >> 3) % 1000) as f64) / 1000.0 - 0.5),
                    1e-3 * ((((seed >> 13) % 1000) as f64) / 1000.0 - 0.5),
                    1e-3 * ((((seed >> 23) % 1000) as f64) / 1000.0 - 0.5),
                );
                let pos = band[k].position(a) + nudge;
                band[k].set_position(a, pos);
            }
        }

        let n = initial.size();
        let first = distance_matrix(initial, options.minimum_image);
        let last = distance_matrix(final_atoms, options.minimum_image);
        let denom = (band.len() - 1) as f64;

        for (k, img) in band.iter_mut().enumerate() {
            let t = (k as f64) / denom;
            let mut targets = vec![0.0; n * n];
            for c in 0..(n * n) {
                targets[c] = (1.0 - t) * first[c] + t * last[c];
            }
            img.set_calculator(Some(Arc::new(Mutex::new(IDPPCalculator::new(
                targets,
                n,
                options.minimum_image,
            )))));
        }

        let parameters = NEBParameters {
            spring_constant: options.spring_constant,
            minimum_image: options.minimum_image,
            ..NEBParameters::default()
        };
        let mut relaxing = NEB::new(band, parameters)?;

        let mut optimizer = Fire::new(Value::Map(vec![
            ("fmax".to_string(), Value::Float(options.fmax)),
            (
                "max_steps".to_string(),
                Value::Int(options.max_steps as i64),
            ),
        ]))?;
        let _ = relaxing.run(&mut optimizer)?;

        let mut out = relaxing.images().to_vec();
        for image in &mut out {
            image.set_calculator(None);
        }
        Ok(out)
    }

    pub fn closest_approach(atoms: &Atoms, mic: bool) -> f64 {
        let mut best = f64::INFINITY;
        for i in 0..atoms.size() {
            for j in (i + 1)..atoms.size() {
                if let Ok(d) = atoms.distance(i, j, mic) {
                    best = best.min(d);
                }
            }
        }
        best
    }
}

pub mod autoneb {
    use std::fmt;
    use std::sync::{Arc, Mutex};

    use crate::core::atoms::Atoms;
    use crate::error::{FastAtomsError, Result};
    use crate::io::parameters::Value;
    use crate::neb::neb::{BandProfile, NEBParameters, NEB};
    use crate::optimize::optimizer::Optimizer;
    use crate::optimize::registry::make_optimizer;
    use crate::util::text::{format_general, lowercase};

    fn displacement_between(a: &Atoms, b: &Atoms, mic: bool) -> Vec<f64> {
        let from = a.positions();
        let to = b.positions();
        let mut diff = vec![0.0; from.len()];
        let use_mic = mic && a.cell().any_pbc() && a.cell().is_invertible();
        let cell = a.cell();
        for atom in 0..a.size() {
            let d = crate::core::vec3::Vec3::new(
                to[3 * atom] - from[3 * atom],
                to[3 * atom + 1] - from[3 * atom + 1],
                to[3 * atom + 2] - from[3 * atom + 2],
            );
            let v = if use_mic { cell.minimum_image(d) } else { d };
            diff[3 * atom] = v.x;
            diff[3 * atom + 1] = v.y;
            diff[3 * atom + 2] = v.z;
        }
        diff
    }

    fn distance_between(a: &Atoms, b: &Atoms, mic: bool) -> f64 {
        displacement_between(a, b, mic)
            .iter()
            .map(|&d| d * d)
            .sum::<f64>()
            .sqrt()
    }

    fn blend(a: &Atoms, b: &Atoms, fraction: f64, mic: bool) -> Atoms {
        let mut out = a.clone();
        let from = a.positions();
        let diff = displacement_between(a, b, mic);
        let positions: Vec<f64> = from
            .iter()
            .zip(diff.iter())
            .map(|(&f, &d)| f + fraction * d)
            .collect();
        let _ = out.set_positions(&positions);
        out
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Insertion {
        Energy,
        Distance,
    }

    impl Default for Insertion {
        fn default() -> Self {
            Self::Energy
        }
    }

    pub fn insertion_name(where_: Insertion) -> &'static str {
        match where_ {
            Insertion::Distance => "distance",
            Insertion::Energy => "energy",
        }
    }

    pub fn insertion_from_string(name: &str) -> Result<Insertion> {
        match lowercase(name).as_str() {
            "energy" => Ok(Insertion::Energy),
            "distance" | "spacing" => Ok(Insertion::Distance),
            _ => Err(FastAtomsError::neb(format!(
                "autoneb: unknown insertion rule '{}'; expected energy or distance",
                name
            ))),
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct AutoNEBParameters {
        pub initial_images: usize,
        pub max_images: usize,
        pub fmax: f64,
        pub coarse_fmax: f64,
        pub max_steps: i32,
        pub insert: Insertion,
        pub climb: bool,
        pub prune: bool,
        pub prune_tolerance: f64,
        pub redistribute: bool,
    }

    impl Default for AutoNEBParameters {
        fn default() -> Self {
            Self {
                initial_images: 5,
                max_images: 11,
                fmax: 0.05,
                coarse_fmax: 0.2,
                max_steps: 200,
                insert: Insertion::Energy,
                climb: true,
                prune: false,
                prune_tolerance: 0.01,
                redistribute: false,
            }
        }
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct AutoNEBResult {
        pub profile: BandProfile,
        pub stages: i32,
        pub steps: i32,
        pub evaluations: i32,
        pub converged: bool,
        pub history: Vec<usize>,
    }

    impl AutoNEBResult {
        pub fn to_string_repr(&self) -> String {
            format!(
                "AutoNEBResult({}, {} images, {} stages, {} steps, {} evaluations, barrier {} eV)",
                if self.converged {
                    "converged"
                } else {
                    "not converged"
                },
                self.profile.energies.len(),
                self.stages,
                self.steps,
                self.evaluations,
                format_general(self.profile.forward_barrier, 6)
            )
        }
    }

    impl fmt::Display for AutoNEBResult {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    pub type OptimizerFactory = Box<dyn Fn() -> Result<Arc<Mutex<dyn Optimizer>>> + Send + Sync>;

    pub fn optimizer_factory(algorithm: &str, parameters: Value) -> OptimizerFactory {
        let alg = algorithm.to_string();
        Box::new(move || {
            let mut settings = if parameters.is_map() {
                parameters.clone()
            } else {
                Value::empty_map()
            };
            settings.insert("line_search".to_string(), Value::String("none".to_string()))?;
            make_optimizer(&alg, &settings)
        })
    }

    #[derive(Clone, Debug)]
    pub struct AutoNEB {
        band: NEB,
        parameters: AutoNEBParameters,
        band_parameters: NEBParameters,
    }

    impl AutoNEB {
        pub fn new(
            initial: Atoms,
            final_atoms: Atoms,
            parameters: AutoNEBParameters,
            band_parameters: NEBParameters,
        ) -> Result<Self> {
            if parameters.initial_images < 3 {
                return Err(FastAtomsError::neb(
                    "autoneb: a band needs at least three images to start from",
                ));
            }
            if parameters.max_images < parameters.initial_images {
                return Err(FastAtomsError::neb(format!(
                    "autoneb: max_images ({}) is below initial_images ({})",
                    parameters.max_images, parameters.initial_images
                )));
            }
            let mut growing = band_parameters.clone();
            growing.climbing = false;
            let band = NEB::from_endpoints(
                &initial,
                &final_atoms,
                parameters.initial_images - 2,
                growing,
            )?;
            Ok(Self {
                band,
                parameters,
                band_parameters,
            })
        }

        pub fn band(&self) -> &NEB {
            &self.band
        }

        pub fn band_mut(&mut self) -> &mut NEB {
            &mut self.band
        }

        fn widest_gap(&mut self) -> Result<usize> {
            let count = self.band.size();
            let energies = if self.parameters.insert == Insertion::Energy {
                self.band.profile()?.energies
            } else {
                Vec::new()
            };
            let images = self.band.images();

            let mic = self.band_parameters.minimum_image;
            let mut best = 0usize;
            let mut worst = -1.0f64;
            for k in 0..(count - 1) {
                let measure = if self.parameters.insert == Insertion::Distance {
                    distance_between(&images[k], &images[k + 1], mic)
                } else {
                    (energies[k + 1] - energies[k]).abs()
                };
                if measure > worst {
                    worst = measure;
                    best = k;
                }
            }
            Ok(best)
        }

        pub fn insert_image(&mut self) -> Result<usize> {
            if self.band.size() >= self.parameters.max_images {
                return Ok(self.band.size());
            }
            let gap = self.widest_gap()?;
            let mut images = self.band.images().to_vec();
            let inserted = blend(
                &images[gap],
                &images[gap + 1],
                0.5,
                self.band_parameters.minimum_image,
            );
            images.insert(gap + 1, inserted);

            let mut growing = self.band_parameters.clone();
            growing.climbing = false;
            self.band = NEB::new(images, growing)?;
            Ok(gap + 1)
        }

        pub fn prune_image(&mut self) -> Result<usize> {
            if self.band.size() <= 3 {
                return Ok(self.band.size());
            }
            let profile = self.band.profile()?;
            let barrier = profile
                .forward_barrier
                .abs()
                .max(profile.reverse_barrier.abs())
                .max(1e-30);

            let size = self.band.size();
            let mut candidate = size;
            let mut smallest = 0.0f64;
            for k in 1..(size - 1) {
                if k == profile.highest {
                    continue;
                }
                let left = profile.distances[k] - profile.distances[k - 1];
                let right = profile.distances[k + 1] - profile.distances[k];
                let span = left + right;
                if !(span > 0.0) {
                    continue;
                }
                let interpolated = profile.energies[k - 1]
                    + (profile.energies[k + 1] - profile.energies[k - 1]) * (left / span);
                let miss = (profile.energies[k] - interpolated).abs() / barrier;
                if candidate == size || miss < smallest {
                    smallest = miss;
                    candidate = k;
                }
            }
            if candidate == size || smallest > self.parameters.prune_tolerance {
                return Ok(size);
            }

            let mut images = self.band.images().to_vec();
            images.remove(candidate);
            let mut growing = self.band_parameters.clone();
            growing.climbing = false;
            self.band = NEB::new(images, growing)?;
            Ok(candidate)
        }

        pub fn redistribute(&mut self) -> Result<()> {
            let images = self.band.images().to_vec();
            let count = images.len();
            let mic = self.band_parameters.minimum_image;

            let mut arc = vec![0.0; count];
            for k in 1..count {
                arc[k] = arc[k - 1] + distance_between(&images[k - 1], &images[k], mic);
            }
            let total_arc = *arc.last().unwrap();
            if !(total_arc > 0.0) {
                return Ok(());
            }

            let mut spaced = Vec::with_capacity(count);
            spaced.push(images[0].clone());
            for k in 1..(count - 1) {
                let target = total_arc * (k as f64) / ((count - 1) as f64);
                let mut segment = 0usize;
                while segment + 2 < count && arc[segment + 1] < target {
                    segment += 1;
                }
                let span = arc[segment + 1] - arc[segment];
                let fraction = if span > 0.0 {
                    (target - arc[segment]) / span
                } else {
                    0.0
                };
                spaced.push(blend(&images[segment], &images[segment + 1], fraction, mic));
            }
            spaced.push(images[count - 1].clone());

            let mut growing = self.band_parameters.clone();
            growing.climbing = false;
            self.band = NEB::new(spaced, growing)?;
            Ok(())
        }

        pub fn run_with_factory(&mut self, factory: &OptimizerFactory) -> Result<AutoNEBResult> {
            let mut result = AutoNEBResult::default();

            let relax = |autoneb: &mut AutoNEB,
                         res: &mut AutoNEBResult,
                         tolerance: f64,
                         climbing: bool|
             -> Result<crate::optimize::types_math::OptimizationResult> {
                let mut settings = autoneb.band_parameters.clone();
                settings.climbing = climbing;
                autoneb.band.set_parameters(settings);

                let opt_arc = factory()?;
                let mut opt = opt_arc
                    .lock()
                    .map_err(|_| FastAtomsError::runtime("optimizer mutex poisoned"))?;
                opt.set_parameter("fmax".to_string(), Value::Float(tolerance))?;
                opt.set_parameter(
                    "max_steps".to_string(),
                    Value::Int(autoneb.parameters.max_steps as i64),
                )?;
                let stage = autoneb.band.run(&mut *opt)?;
                res.stages += 1;
                res.steps += stage.steps;
                res.evaluations += stage.evaluations;
                res.history.push(autoneb.band.size());
                Ok(stage)
            };

            relax(self, &mut result, self.parameters.coarse_fmax, false)?;

            let max_cycles = (self.parameters.max_images.saturating_mul(4)).max(8);
            let mut cycles = 0usize;
            while self.band.size() < self.parameters.max_images && cycles < max_cycles {
                cycles += 1;
                let before = self.band.size();
                if self.parameters.prune {
                    let _ = self.prune_image()?;
                }
                let _ = self.insert_image()?;
                relax(self, &mut result, self.parameters.coarse_fmax, false)?;
                if self.band.size() <= before && cycles >= 2 * self.parameters.max_images {
                    break;
                }
            }

            if self.parameters.redistribute {
                self.redistribute()?;
                relax(self, &mut result, self.parameters.coarse_fmax, false)?;
            }

            let mut last = relax(self, &mut result, self.parameters.fmax, false)?;
            if self.parameters.climb {
                last = relax(self, &mut result, self.parameters.fmax, true)?;
            }
            result.converged = last.converged;
            result.profile = self.band.profile()?;
            Ok(result)
        }

        pub fn run(&mut self, algorithm: &str, parameters: Value) -> Result<AutoNEBResult> {
            let factory = optimizer_factory(algorithm, parameters);
            self.run_with_factory(&factory)
        }
    }
}

pub mod registry {
    use crate::core::atoms::Atoms;
    use crate::error::{FastAtomsError, Result};
    use crate::io::formats::{read, read_frames};
    use crate::io::parameters::{BandParameters, OptimizerParameters, SimulationParameters};
    use crate::io::yaml_input::atoms_from_value;
    use crate::neb::autoneb::{insertion_from_string, AutoNEB, AutoNEBParameters};
    use crate::neb::neb::{tangent_from_string, NEBParameters, NEB};

    fn to_indices(values: &[i64]) -> Vec<usize> {
        values.iter().map(|&v| v as usize).collect()
    }

    pub fn band_parameters(spec: &BandParameters) -> Result<NEBParameters> {
        Ok(NEBParameters {
            spring_constant: spec.spring_constant,
            climbing: spec.climbing,
            climb_threshold: spec.climb_threshold,
            tangent: tangent_from_string(&spec.tangent)?,
            variable_springs: spec.variable_springs,
            spring_softening: spec.spring_softening,
            minimum_image: spec.minimum_image,
            fixed_atoms: to_indices(&spec.fixed_atoms),
        })
    }

    pub fn autoneb_parameters(
        spec: &BandParameters,
        optimizer: &OptimizerParameters,
    ) -> Result<AutoNEBParameters> {
        Ok(AutoNEBParameters {
            initial_images: spec.images as usize,
            max_images: spec.max_images as usize,
            fmax: optimizer.fmax,
            coarse_fmax: spec.coarse_fmax,
            max_steps: optimizer.max_steps as i32,
            insert: insertion_from_string(&spec.insert)?,
            climb: spec.climbing,
            prune: spec.prune,
            prune_tolerance: spec.prune_tolerance,
            redistribute: spec.redistribute,
        })
    }

    pub fn band_images(spec: &BandParameters, structure: &Atoms) -> Result<Vec<Atoms>> {
        let mut images = if !spec.band.is_empty() {
            let frames = read_frames(&spec.band)?;
            if frames.len() < 3 {
                return Err(FastAtomsError::neb(format!(
                    "neb.band: '{}' holds {} frames; a band needs at least 3",
                    spec.band,
                    frames.len()
                )));
            }
            frames
        } else {
            let initial = if !spec.initial_structure.is_null() {
                atoms_from_value(&spec.initial_structure)?
            } else if spec.initial.is_empty() {
                structure.clone()
            } else {
                read(&spec.initial, -1)?
            };
            let final_atoms = if !spec.final_structure.is_null() {
                atoms_from_value(&spec.final_structure)?
            } else {
                read(&spec.final_path, -1)?
            };
            NEB::interpolate(
                &initial,
                &final_atoms,
                (spec.images - 2) as usize,
                spec.minimum_image,
            )?
        };

        if let Some(calc) = structure.calculator().cloned() {
            for image in &mut images {
                image.set_calculator(Some(calc.clone()));
            }
        }
        Ok(images)
    }

    pub fn make_band(structure: &Atoms, simulation: &SimulationParameters) -> Result<NEB> {
        NEB::new(
            band_images(&simulation.neb, structure)?,
            band_parameters(&simulation.neb)?,
        )
    }

    pub fn wants_autoneb(simulation: &SimulationParameters) -> bool {
        simulation.neb.automatic
    }

    pub fn make_autoneb(structure: &Atoms, simulation: &SimulationParameters) -> Result<AutoNEB> {
        let images = band_images(&simulation.neb, structure)?;
        AutoNEB::new(
            images[0].clone(),
            images.last().unwrap().clone(),
            autoneb_parameters(&simulation.neb, &simulation.optimizer)?,
            band_parameters(&simulation.neb)?,
        )
    }
}

pub mod ssneb;

pub use autoneb::*;
pub use idpp::*;
pub use neb::*;
pub use registry::*;
pub use ssneb::*;
