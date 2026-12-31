//! Composable [`BiasCalculator`] decorator wrapping any [`Calculator`] with
//! additive enhanced-sampling bias potentials (e.g., [`UmbrellaBias`],
//! [`MetadynamicsBias`]), integrating enhanced sampling seamlessly into
//! `Dynamics`, `Optimizer`, and `NEB`.

use std::sync::{Arc, Mutex};

use crate::calculators::calculator::{Calculator, CalculatorState};
use crate::calculators::results::Property;
use crate::core::atoms::Atoms;
use crate::core::constraint::DistanceConstraint;
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;

/// Additive potential energy and force bias `U_bias(R), F_bias(R) = -∇U_bias`.
pub trait BiasPotential: Send + Sync {
    fn name(&self) -> &str;
    /// Evaluate `(bias_energy_ev, bias_forces_flat_3n)`.
    fn evaluate_bias(&mut self, atoms: &Atoms) -> Result<(f64, Vec<f64>)>;
}

#[cfg(feature = "md")]
impl BiasPotential for crate::md::enhanced::UmbrellaBias {
    fn name(&self) -> &str {
        "umbrella"
    }

    fn evaluate_bias(&mut self, atoms: &Atoms) -> Result<(f64, Vec<f64>)> {
        let (_cv, e, f) = self.evaluate(atoms)?;
        Ok((e, f))
    }
}

#[cfg(feature = "md")]
impl BiasPotential for crate::md::enhanced::MetadynamicsBias {
    fn name(&self) -> &str {
        "metadynamics"
    }

    fn evaluate_bias(&mut self, atoms: &Atoms) -> Result<(f64, Vec<f64>)> {
        let (s, grads) = self.cv.evaluate(atoms)?;
        let (v, dv_ds) = self.potential_and_deriv(s);
        let mut forces = vec![0.0; 3 * atoms.size()];
        for (idx, g) in grads {
            forces[3 * idx] -= dv_ds * g.x;
            forces[3 * idx + 1] -= dv_ds * g.y;
            forces[3 * idx + 2] -= dv_ds * g.z;
        }
        Ok((v, forces))
    }
}

/// Calculator decorator adding one or more [`BiasPotential`] terms to a base
/// [`Calculator`].
pub struct BiasCalculator {
    base: Arc<Mutex<dyn Calculator>>,
    biases: Vec<Arc<Mutex<dyn BiasPotential>>>,
    state: CalculatorState,
    cached_constraints: Option<Vec<DistanceConstraint>>,
}

impl BiasCalculator {
    pub fn new(
        base: Arc<Mutex<dyn Calculator>>,
        biases: Vec<Arc<Mutex<dyn BiasPotential>>>,
    ) -> Self {
        let cached_constraints = base
            .lock()
            .ok()
            .and_then(|g| g.rigid_constraints().map(|s| s.to_vec()));
        Self {
            base,
            biases,
            state: CalculatorState::new(Value::empty_map()).expect("empty map is valid"),
            cached_constraints,
        }
    }

    pub fn add_bias(&mut self, bias: Arc<Mutex<dyn BiasPotential>>) {
        self.biases.push(bias);
        self.state.reset();
    }

    pub fn base(&self) -> &Arc<Mutex<dyn Calculator>> {
        &self.base
    }
}

impl Calculator for BiasCalculator {
    fn name(&self) -> &str {
        "bias"
    }

    fn implemented_properties(&self) -> Vec<Property> {
        self.base
            .lock()
            .map(|g| g.implemented_properties())
            .unwrap_or_else(|_| vec![Property::Energy, Property::Forces])
    }

    fn state(&self) -> &CalculatorState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut CalculatorState {
        &mut self.state
    }

    fn rigid_constraints(&self) -> Option<&[DistanceConstraint]> {
        self.cached_constraints.as_deref()
    }

    fn to_string(&self) -> String {
        let base_name = self
            .base
            .lock()
            .map(|g| g.to_string())
            .unwrap_or_else(|_| "unknown".to_string());
        format!("BiasCalculator({}, {} biases)", base_name, self.biases.len())
    }

    fn compute(&mut self, atoms: &Atoms, properties: &[Property]) -> Result<()> {
        let mut working = atoms.clone();
        let base_res = {
            let mut guard = self
                .base
                .lock()
                .map_err(|_| FastAtomsError::runtime("base calculator mutex poisoned"))?;
            guard.calculate(&mut working, properties)?;
            guard.results().clone()
        };

        let mut total_bias_e = 0.0;
        let mut total_bias_f = vec![0.0; 3 * atoms.size()];
        for b in &self.biases {
            let mut guard = b
                .lock()
                .map_err(|_| FastAtomsError::runtime("bias potential mutex poisoned"))?;
            let (be, bf) = guard.evaluate_bias(atoms)?;
            total_bias_e += be;
            for (dst, &src) in total_bias_f.iter_mut().zip(bf.iter()) {
                *dst += src;
            }
        }

        let mut combined = base_res;
        if let Some(e) = combined.energy.as_mut() {
            *e += total_bias_e;
        }
        if let Some(fe) = combined.free_energy.as_mut() {
            *fe += total_bias_e;
        }
        if !combined.forces.is_empty() {
            for (dst, &src) in combined.forces.iter_mut().zip(total_bias_f.iter()) {
                *dst += src;
            }
        }
        self.state.results = combined;
        Ok(())
    }
}

#[cfg(all(test, feature = "md"))]
mod tests {
    use super::*;
    use crate::calculators::LennardJonesCalculator;
    use crate::core::cell::Cell;
    use crate::md::enhanced::{CollectiveVariable, UmbrellaBias};

    #[test]
    fn bias_calculator_adds_umbrella_energy_and_forces_consistently() {
        let mut lj_params = Value::empty_map();
        lj_params.insert("epsilon".to_string(), Value::Float(0.0103)).unwrap();
        lj_params.insert("sigma".to_string(), Value::Float(3.40)).unwrap();
        lj_params.insert("cutoff".to_string(), Value::Float(8.0)).unwrap();
        let base: Arc<Mutex<dyn Calculator>> =
            Arc::new(Mutex::new(LennardJonesCalculator::new(lj_params).unwrap()));

        let umbrella = Arc::new(Mutex::new(UmbrellaBias::new(
            CollectiveVariable::Distance { i: 0, j: 1 },
            4.0,
            2.5,
        )));

        let mut atoms = Atoms::from_symbols(
            &["Ar".into(), "Ar".into()],
            vec![0.0, 0.0, 0.0, 3.6, 0.0, 0.0],
            Cell::cubic(15.0),
        )
        .unwrap();

        let e_base = base.lock().unwrap().get_potential_energy(&mut atoms, false).unwrap();
        let f_base = base.lock().unwrap().get_forces(&mut atoms).unwrap();

        let mut biased = BiasCalculator::new(base, vec![umbrella]);
        biased
            .calculate(&mut atoms, &[Property::Energy, Property::Forces])
            .unwrap();
        let e_tot = biased.results().energy.unwrap();
        let f_tot = &biased.results().forces;

        // U_bias = 0.5 * 2.5 * (3.6 - 4.0)^2 = 0.20 eV
        approx::assert_abs_diff_eq!(e_tot - e_base, 0.20, epsilon = 1e-12);
        // F_bias on atom 1 along +x = -2.5 * (3.6 - 4.0) = +1.0 eV/Å
        approx::assert_abs_diff_eq!(f_tot[3] - f_base[3], 1.0, epsilon = 1e-12);
        approx::assert_abs_diff_eq!(f_tot[0] - f_base[0], -1.0, epsilon = 1e-12);
    }
}
