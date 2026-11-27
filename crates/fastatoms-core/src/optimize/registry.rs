use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::error::{FastAtomsError, Result};
use crate::io::parameters::{OptimizerParameters, Value};
use crate::optimize::algorithms::{ConjugateGradient, Fire, SteepestDescent, BFGS, LBFGS};
use crate::optimize::optimizer::Optimizer;
use crate::util::text::canonical_key;

pub type OptimizerFactory =
    Arc<dyn Fn(&Value) -> Result<Arc<Mutex<dyn Optimizer>>> + Send + Sync>;

struct RegistryState {
    factories: BTreeMap<String, OptimizerFactory>,
    display_names: BTreeMap<String, String>,
}

fn registry() -> &'static Mutex<RegistryState> {
    static INSTANCE: OnceLock<Mutex<RegistryState>> = OnceLock::new();
    INSTANCE.get_or_init(|| {
        let mut state = RegistryState {
            factories: BTreeMap::new(),
            display_names: BTreeMap::new(),
        };

        let mut add = |name: &str, factory: OptimizerFactory| {
            let key = canonical_key(name);
            state.factories.insert(key.clone(), factory);
            state.display_names.insert(key, name.to_string());
        };

        add(
            "sd",
            Arc::new(|p| Ok(Arc::new(Mutex::new(SteepestDescent::new(p.clone())?)))),
        );
        add(
            "cg",
            Arc::new(|p| Ok(Arc::new(Mutex::new(ConjugateGradient::new(p.clone())?)))),
        );
        add(
            "bfgs",
            Arc::new(|p| Ok(Arc::new(Mutex::new(BFGS::new(p.clone())?)))),
        );
        add(
            "lbfgs",
            Arc::new(|p| Ok(Arc::new(Mutex::new(LBFGS::new(p.clone())?)))),
        );
        add(
            "fire",
            Arc::new(|p| Ok(Arc::new(Mutex::new(Fire::new(p.clone())?)))),
        );

        let sd = state.factories.get(&canonical_key("sd")).unwrap().clone();
        for alias in ["steepest_descent", "steepestdescent", "gd", "gradient_descent"] {
            state.factories.insert(canonical_key(alias), sd.clone());
        }
        let cg = state.factories.get(&canonical_key("cg")).unwrap().clone();
        for alias in ["conjugate_gradient", "conjugategradient"] {
            state.factories.insert(canonical_key(alias), cg.clone());
        }
        let lbfgs = state.factories.get(&canonical_key("lbfgs")).unwrap().clone();
        for alias in ["l-bfgs", "limited_memory_bfgs"] {
            state.factories.insert(canonical_key(alias), lbfgs.clone());
        }

        Mutex::new(state)
    })
}

pub fn register_optimizer(name: &str, factory: OptimizerFactory) -> Result<()> {
    let key = canonical_key(name);
    let mut store = registry()
        .lock()
        .map_err(|_| FastAtomsError::runtime("optimizer registry mutex poisoned"))?;
    store.factories.insert(key.clone(), factory);
    store.display_names.insert(key, name.to_string());
    Ok(())
}

pub fn unregister_optimizer(name: &str) {
    let key = canonical_key(name);
    if let Ok(mut store) = registry().lock() {
        store.factories.remove(&key);
        store.display_names.remove(&key);
    }
}

pub fn make_optimizer(name: &str, parameters: &Value) -> Result<Arc<Mutex<dyn Optimizer>>> {
    let factory = {
        let store = registry()
            .lock()
            .map_err(|_| FastAtomsError::runtime("optimizer registry mutex poisoned"))?;
        store.factories.get(&canonical_key(name)).cloned()
    };
    let Some(factory) = factory else {
        let known = registered_optimizers().join(", ");
        return Err(FastAtomsError::optimizer(format!(
            "unknown optimizer '{}'; available: {}",
            name, known
        )));
    };
    factory(parameters)
}

pub fn make_optimizer_from_spec(spec: &OptimizerParameters) -> Result<Arc<Mutex<dyn Optimizer>>> {
    let mut params = if spec.parameters.is_map() {
        spec.parameters.clone()
    } else {
        Value::empty_map()
    };
    if !params.contains("fmax") {
        params.insert("fmax".to_string(), Value::Float(spec.fmax))?;
    }
    if !params.contains("max_steps") {
        params.insert("max_steps".to_string(), Value::Int(spec.max_steps))?;
    }
    if !params.contains("relax_cell") {
        params.insert("relax_cell".to_string(), Value::Bool(spec.relax_cell))?;
    }
    let alg = if spec.algorithm.is_empty() {
        "bfgs"
    } else {
        &spec.algorithm
    };
    make_optimizer(alg, &params)
}

pub fn registered_optimizers() -> Vec<String> {
    let Ok(store) = registry().lock() else {
        return Vec::new();
    };
    store.display_names.values().cloned().collect()
}
