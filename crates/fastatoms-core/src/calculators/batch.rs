//! Property masks and batched/parallel calculator evaluation for multi-structure
//! workflows (NEB images, phonon displacements, PIMD beads, global optimization).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use crate::calculators::calculator::Calculator;
use crate::calculators::results::{Property, Results};
use crate::core::atoms::Atoms;
use crate::error::{FastAtomsError, Result};

/// Compact bitmask of requested [`Property`] values for single-shot calculator
/// evaluation (eliminating redundant SCF calls from separate energy/force queries).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PropertySet(u32);

impl PropertySet {
    pub const EMPTY: Self = Self(0);
    pub const ENERGY: Self = Self(1 << 0);
    pub const FREE_ENERGY: Self = Self(1 << 1);
    pub const FORCES: Self = Self(1 << 2);
    pub const STRESS: Self = Self(1 << 3);
    pub const CHARGES: Self = Self(1 << 4);
    pub const MAGMOM: Self = Self(1 << 5);
    pub const ENERGY_FORCES: Self = Self((1 << 0) | (1 << 2));
    pub const ALL: Self = Self(0b11_1111);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn from_slice(props: &[Property]) -> Self {
        let mut bits = 0u32;
        for &p in props {
            bits |= match p {
                Property::Energy => Self::ENERGY.0,
                Property::FreeEnergy => Self::FREE_ENERGY.0,
                Property::Forces => Self::FORCES.0,
                Property::Stress => Self::STRESS.0,
                Property::Charges => Self::CHARGES.0,
                Property::Magmom => Self::MAGMOM.0,
            };
        }
        Self(bits)
    }

    pub fn to_vec(self) -> Vec<Property> {
        let mut out = Vec::with_capacity(6);
        if self.contains(Self::ENERGY) {
            out.push(Property::Energy);
        }
        if self.contains(Self::FREE_ENERGY) {
            out.push(Property::FreeEnergy);
        }
        if self.contains(Self::FORCES) {
            out.push(Property::Forces);
        }
        if self.contains(Self::STRESS) {
            out.push(Property::Stress);
        }
        if self.contains(Self::CHARGES) {
            out.push(Property::Charges);
        }
        if self.contains(Self::MAGMOM) {
            out.push(Property::Magmom);
        }
        out
    }
}

/// Evaluates a batch of independent [`Atoms`] structures in one operation.
///
/// Backends may execute structures concurrently via `rayon`, stage isolated
/// per-structure DFT subdirectories, or forward the batch to a GPU MLIP worker.
pub trait BatchCalculator: Send + Sync {
    fn calculate_batch(
        &mut self,
        structures: &mut [Atoms],
        properties: PropertySet,
    ) -> Result<Vec<Results>>;
}

/// Default [`BatchCalculator`] adapter wrapping any [`Calculator`].
///
/// When the underlying calculator supports [`Calculator::clone_for_directory`],
/// structures are evaluated in parallel with `rayon` using isolated clones
/// (and isolated subdirectories under `work_dir` for file-based DFT codes).
/// Otherwise, structures are evaluated sequentially with a single atomic
/// `calculate(atoms, &props)` call per structure.
pub struct ParallelBatchCalculator {
    base: Arc<Mutex<dyn Calculator>>,
    work_dir: Option<PathBuf>,
    subdir_prefix: String,
    parallel: bool,
}

impl ParallelBatchCalculator {
    pub fn new(base: Arc<Mutex<dyn Calculator>>) -> Self {
        Self {
            base,
            work_dir: None,
            subdir_prefix: "item".to_string(),
            parallel: true,
        }
    }

    pub fn with_work_dir(mut self, work_dir: impl AsRef<Path>, prefix: impl Into<String>) -> Self {
        self.work_dir = Some(work_dir.as_ref().to_path_buf());
        self.subdir_prefix = prefix.into();
        self
    }

    pub fn with_parallel(mut self, parallel: bool) -> Self {
        self.parallel = parallel;
        self
    }
}

impl BatchCalculator for ParallelBatchCalculator {
    fn calculate_batch(
        &mut self,
        structures: &mut [Atoms],
        properties: PropertySet,
    ) -> Result<Vec<Results>> {
        if structures.is_empty() {
            return Ok(Vec::new());
        }
        let prop_vec = properties.to_vec();
        if prop_vec.is_empty() {
            return Ok(vec![Results::default(); structures.len()]);
        }

        // Try spawning isolated per-item clones for lock-free rayon parallelism.
        let mut isolated: Option<Vec<Box<dyn Calculator>>> = None;
        if self.parallel && structures.len() > 1 {
            let guard = self
                .base
                .lock()
                .map_err(|_| FastAtomsError::runtime("batch calculator mutex poisoned"))?;
            let mut clones = Vec::with_capacity(structures.len());
            let mut all_ok = true;
            for idx in 0..structures.len() {
                let subdir = self
                    .work_dir
                    .as_ref()
                    .map(|base| base.join(format!("{}_{:04}", self.subdir_prefix, idx)));
                match guard.clone_for_directory(subdir.as_deref())? {
                    Some(c) => clones.push(c),
                    None => {
                        all_ok = false;
                        break;
                    }
                }
            }
            if all_ok {
                isolated = Some(clones);
            }
        }

        if let Some(mut clones) = isolated {
            let results: Result<Vec<Results>> = structures
                .par_iter_mut()
                .zip(clones.par_iter_mut())
                .map(|(atoms, calc)| {
                    calc.calculate(atoms, &prop_vec)?;
                    Ok(calc.results().clone())
                })
                .collect();
            return results;
        }

        // Sequential fallback with atomic property request (prevents double SCF).
        let mut guard = self
            .base
            .lock()
            .map_err(|_| FastAtomsError::runtime("batch calculator mutex poisoned"))?;
        let mut out = Vec::with_capacity(structures.len());
        for atoms in structures.iter_mut() {
            guard.calculate(atoms, &prop_vec)?;
            out.push(guard.results().clone());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculators::LennardJonesCalculator;
    use crate::core::cell::Cell;
    use crate::io::parameters::Value;

    #[test]
    fn parallel_batch_calculator_matches_sequential_lj() {
        let mut params = Value::empty_map();
        params.insert("epsilon".to_string(), Value::Float(0.0103)).unwrap();
        params.insert("sigma".to_string(), Value::Float(3.40)).unwrap();
        params.insert("cutoff".to_string(), Value::Float(8.0)).unwrap();
        let calc: Arc<Mutex<dyn Calculator>> =
            Arc::new(Mutex::new(LennardJonesCalculator::new(params).unwrap()));

        let mut structures: Vec<Atoms> = (0..5)
            .map(|k| {
                Atoms::from_symbols(
                    &["Ar".into(), "Ar".into()],
                    vec![0.0, 0.0, 0.0, 3.5 + 0.1 * k as f64, 0.0, 0.0],
                    Cell::cubic(12.0),
                )
                .unwrap()
            })
            .collect();
        let mut seq_structures = structures.clone();

        let mut par_batch = ParallelBatchCalculator::new(calc.clone()).with_parallel(true);
        let mut seq_batch = ParallelBatchCalculator::new(calc).with_parallel(false);

        let par_res = par_batch
            .calculate_batch(&mut structures, PropertySet::ENERGY_FORCES)
            .unwrap();
        let seq_res = seq_batch
            .calculate_batch(&mut seq_structures, PropertySet::ENERGY_FORCES)
            .unwrap();

        assert_eq!(par_res.len(), 5);
        for (a, b) in par_res.iter().zip(seq_res.iter()) {
            approx::assert_abs_diff_eq!(a.energy.unwrap(), b.energy.unwrap(), epsilon = 1e-14);
            for (fa, fb) in a.forces.iter().zip(b.forces.iter()) {
                approx::assert_abs_diff_eq!(*fa, *fb, epsilon = 1e-14);
            }
        }
    }
}
