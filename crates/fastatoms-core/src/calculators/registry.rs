use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::calculators::calculator::Calculator;
use crate::calculators::lennard_jones::LennardJonesCalculator;
use crate::calculators::mlip::{
    CHGNetCalculator, MACECalculator, MLIPCalculator, MatterSimCalculator, NequIPCalculator,
};
use crate::calculators::quantum_espresso::QuantumEspressoCalculator;
use crate::calculators::siesta::SiestaCalculator;
use crate::calculators::vasp::VaspCalculator;
use crate::error::{FastAtomsError, Result};
use crate::forcefield::forcefield::ForcefieldCalculator;
use crate::io::parameters::{CalculatorParameters, Value};
use crate::util::text::canonical_key as canonical;

pub type CalculatorFactory =
    Arc<dyn Fn(&Value) -> Result<Arc<Mutex<dyn Calculator>>> + Send + Sync>;

struct RegistryState {
    factories: BTreeMap<String, CalculatorFactory>,
    display_names: BTreeMap<String, String>,
}

fn registry() -> &'static Mutex<RegistryState> {
    static INSTANCE: OnceLock<Mutex<RegistryState>> = OnceLock::new();
    INSTANCE.get_or_init(|| {
        let mut state = RegistryState {
            factories: BTreeMap::new(),
            display_names: BTreeMap::new(),
        };

        let mut add = |name: &str, factory: CalculatorFactory| {
            let key = canonical(name);
            state.factories.insert(key.clone(), factory);
            state.display_names.insert(key, name.to_string());
        };

        add(
            "vasp",
            Arc::new(|p| Ok(Arc::new(Mutex::new(VaspCalculator::new(p.clone())?)))),
        );
        add(
            "espresso",
            Arc::new(|p| {
                Ok(Arc::new(Mutex::new(QuantumEspressoCalculator::new(
                    p.clone(),
                )?)))
            }),
        );
        add(
            "siesta",
            Arc::new(|p| Ok(Arc::new(Mutex::new(SiestaCalculator::new(p.clone())?)))),
        );
        add(
            "lennard_jones",
            Arc::new(|p| Ok(Arc::new(Mutex::new(LennardJonesCalculator::new(p.clone())?)))),
        );
        add(
            "forcefield",
            Arc::new(|p| Ok(Arc::new(Mutex::new(ForcefieldCalculator::new(p.clone())?)))),
        );
        add(
            "mace",
            Arc::new(|p| Ok(Arc::new(Mutex::new(MACECalculator::new(p.clone())?)))),
        );
        add(
            "mattersim",
            Arc::new(|p| Ok(Arc::new(Mutex::new(MatterSimCalculator::new(p.clone())?)))),
        );
        add(
            "chgnet",
            Arc::new(|p| Ok(Arc::new(Mutex::new(CHGNetCalculator::new(p.clone())?)))),
        );
        add(
            "nequip",
            Arc::new(|p| Ok(Arc::new(Mutex::new(NequIPCalculator::new(p.clone(), false)?)))),
        );
        add(
            "allegro",
            Arc::new(|p| Ok(Arc::new(Mutex::new(NequIPCalculator::new(p.clone(), true)?)))),
        );
        add(
            "mlip",
            Arc::new(|p| Ok(Arc::new(Mutex::new(MLIPCalculator::new(p.clone())?)))),
        );

        let espresso_fac = state.factories.get(&canonical("espresso")).unwrap().clone();
        for alias in ["quantum_espresso", "qe", "pw", "pwscf"] {
            state.factories.insert(canonical(alias), espresso_fac.clone());
        }

        let lj_fac = state
            .factories
            .get(&canonical("lennard_jones"))
            .unwrap()
            .clone();
        for alias in ["lj", "lennardjones"] {
            state.factories.insert(canonical(alias), lj_fac.clone());
        }

        for model in ["spc", "spce", "tip3p"] {
            let model_name = model.to_string();
            state.factories.insert(
                canonical(model),
                Arc::new(move |p| {
                    let mut params = if p.is_map() {
                        p.clone()
                    } else {
                        Value::empty_map()
                    };
                    if !params.contains("model") {
                        params.insert("model".to_string(), Value::String(model_name.clone()))?;
                    }
                    Ok(Arc::new(Mutex::new(ForcefieldCalculator::new(params)?)))
                }),
            );
        }

        let ff_fac = state.factories.get(&canonical("forcefield")).unwrap().clone();
        for alias in ["water", "classical"] {
            state.factories.insert(canonical(alias), ff_fac.clone());
        }

        let mace_fac = state.factories.get(&canonical("mace")).unwrap().clone();
        for alias in ["mace_mp", "mace_off", "maceoff", "macemp"] {
            state.factories.insert(canonical(alias), mace_fac.clone());
        }

        Mutex::new(state)
    })
}

pub fn register_calculator(name: &str, factory: CalculatorFactory) -> Result<()> {
    let key = canonical(name);
    let mut store = registry()
        .lock()
        .map_err(|_| FastAtomsError::runtime("calculator registry mutex poisoned"))?;
    store.factories.insert(key.clone(), factory);
    store.display_names.insert(key, name.to_string());
    Ok(())
}

pub fn unregister_calculator(name: &str) {
    let key = canonical(name);
    if let Ok(mut store) = registry().lock() {
        store.factories.remove(&key);
        store.display_names.remove(&key);
    }
}

pub fn make_calculator(name: &str, parameters: &Value) -> Result<Arc<Mutex<dyn Calculator>>> {
    let factory = {
        let store = registry()
            .lock()
            .map_err(|_| FastAtomsError::runtime("calculator registry mutex poisoned"))?;
        store.factories.get(&canonical(name)).cloned()
    };
    let Some(factory) = factory else {
        let known = registered_calculators().join(", ");
        return Err(FastAtomsError::calculator(format!(
            "unknown calculator '{}'; available: {}",
            name, known
        )));
    };
    factory(parameters)
}

pub fn make_calculator_from_spec(spec: &CalculatorParameters) -> Result<Arc<Mutex<dyn Calculator>>> {
    if spec.name.is_empty() {
        return Err(FastAtomsError::calculator(
            "the input file's calculator section has no name; add e.g. calculator: {name: vasp}",
        ));
    }
    make_calculator(&spec.name, &spec.parameters)
}

pub fn registered_calculators() -> Vec<String> {
    let Ok(store) = registry().lock() else {
        return Vec::new();
    };
    store.display_names.values().cloned().collect()
}
