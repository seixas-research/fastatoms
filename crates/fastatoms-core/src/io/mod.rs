pub mod cif;
pub mod extxyz;
pub mod formats;
pub mod lammps;
pub mod mcif;
pub mod pdb;
pub mod schema;
pub mod vasp;
pub mod viz_export;
pub mod xsf;

pub mod parameters {
    use crate::core::units;
    use crate::error::{FastAtomsError, Result};
    use crate::util::text::lowercase;

    #[derive(Clone, Debug, PartialEq)]
    pub enum Value {
        Null,
        Bool(bool),
        Int(i64),
        Float(f64),
        String(String),
        List(Vec<Value>),
        Map(Vec<(String, Value)>),
    }

    impl Default for Value {
        fn default() -> Self {
            Self::Null
        }
    }

    static NULL_VALUE: Value = Value::Null;

    fn yaml_scalar(text: &str) -> String {
        if text.is_empty() {
            return "\"\"".to_string();
        }
        const SPECIALS: &str = ":{}[],&*#?|-<>=!%@`\"'\n";
        let first = text.as_bytes()[0] as char;
        let last = text.as_bytes()[text.len() - 1] as char;
        let needs_quotes = first.is_ascii_whitespace()
            || last.is_ascii_whitespace()
            || text.chars().any(|c| SPECIALS.contains(c))
            || matches!(text, "true" | "false" | "null" | "yes" | "no");
        if !needs_quotes {
            if text.parse::<f64>().is_ok() {
                return format!("\"{}\"", text);
            }
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len() + 2);
        out.push('"');
        for c in text.chars() {
            match c {
                '"' | '\\' => {
                    out.push('\\');
                    out.push(c);
                }
                '\n' => out.push_str("\\n"),
                _ => out.push(c),
            }
        }
        out.push('"');
        out
    }

    fn format_double(v: f64) -> String {
        if v.is_nan() {
            return ".nan".to_string();
        }
        if v.is_infinite() {
            return if v > 0.0 {
                ".inf".to_string()
            } else {
                "-.inf".to_string()
            };
        }
        let mut buf = ryu::Buffer::new();
        let mut text = buf.format(v).to_string();
        if !text.contains('.') && !text.contains('e') && !text.contains('E') && !text.contains('n') {
            text.push_str(".0");
        }
        text
    }

    const MAX_FLOW_WIDTH: usize = 96;

    impl Value {
        pub fn null() -> &'static Value {
            &NULL_VALUE
        }

        pub fn empty_map() -> Self {
            Self::Map(Vec::new())
        }

        pub fn type_name(&self) -> &'static str {
            match self {
                Self::Null => "null",
                Self::Bool(_) => "bool",
                Self::Int(_) => "int",
                Self::Float(_) => "float",
                Self::String(_) => "string",
                Self::List(_) => "list",
                Self::Map(_) => "map",
            }
        }

        #[inline]
        pub fn is_null(&self) -> bool {
            matches!(self, Self::Null)
        }
        #[inline]
        pub fn is_bool(&self) -> bool {
            matches!(self, Self::Bool(_))
        }
        #[inline]
        pub fn is_int(&self) -> bool {
            matches!(self, Self::Int(_))
        }
        #[inline]
        pub fn is_float(&self) -> bool {
            matches!(self, Self::Float(_))
        }
        #[inline]
        pub fn is_number(&self) -> bool {
            self.is_int() || self.is_float()
        }
        #[inline]
        pub fn is_string(&self) -> bool {
            matches!(self, Self::String(_))
        }
        #[inline]
        pub fn is_list(&self) -> bool {
            matches!(self, Self::List(_))
        }
        #[inline]
        pub fn is_map(&self) -> bool {
            matches!(self, Self::Map(_))
        }

        fn type_error<T>(&self, expected: &str) -> Result<T> {
            Err(FastAtomsError::input(format!(
                "expected a {} value but found {}",
                expected,
                self.type_name()
            )))
        }

        pub fn as_bool(&self) -> Result<bool> {
            match self {
                Self::Bool(v) => Ok(*v),
                _ => self.type_error("boolean"),
            }
        }

        pub fn as_int(&self) -> Result<i64> {
            match self {
                Self::Int(v) => Ok(*v),
                Self::Float(v) if v.is_finite() && *v == v.floor() => Ok(*v as i64),
                _ => self.type_error("integer"),
            }
        }

        pub fn as_double(&self) -> Result<f64> {
            match self {
                Self::Float(v) => Ok(*v),
                Self::Int(v) => Ok(*v as f64),
                _ => self.type_error("number"),
            }
        }

        pub fn as_string(&self) -> Result<&str> {
            match self {
                Self::String(s) => Ok(s.as_str()),
                _ => self.type_error("string"),
            }
        }

        pub fn as_list(&self) -> Result<&[Value]> {
            match self {
                Self::List(l) => Ok(l.as_slice()),
                _ => self.type_error("list"),
            }
        }

        pub fn as_map(&self) -> Result<&[(String, Value)]> {
            match self {
                Self::Map(m) => Ok(m.as_slice()),
                _ => self.type_error("map"),
            }
        }

        pub fn size(&self) -> usize {
            match self {
                Self::List(l) => l.len(),
                Self::Map(m) => m.len(),
                _ => 0,
            }
        }

        pub fn at(&self, index: usize) -> Result<&Value> {
            let list = self.as_list()?;
            list.get(index).ok_or_else(|| {
                FastAtomsError::input(format!(
                    "list index {} is out of range (size {})",
                    index,
                    list.len()
                ))
            })
        }

        pub fn find(&self, key: &str) -> Option<&Value> {
            match self {
                Self::Map(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }

        pub fn contains(&self, key: &str) -> bool {
            self.find(key).is_some()
        }

        pub fn at_key(&self, key: &str) -> Result<&Value> {
            let map = self.as_map()?;
            map.iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v)
                .ok_or_else(|| FastAtomsError::input(format!("missing required key '{}'", key)))
        }

        pub fn get_path(&self, path: &str) -> &Value {
            let mut current = self;
            for key in path.split('.') {
                if !key.is_empty() {
                    match current.find(key) {
                        Some(next) => current = next,
                        None => return Self::null(),
                    }
                }
            }
            current
        }

        pub fn value_or_bool(&self, fallback: bool) -> Result<bool> {
            if self.is_null() {
                Ok(fallback)
            } else {
                self.as_bool()
            }
        }

        pub fn value_or_i64(&self, fallback: i64) -> Result<i64> {
            if self.is_null() {
                Ok(fallback)
            } else {
                self.as_int()
            }
        }

        pub fn value_or_f64(&self, fallback: f64) -> Result<f64> {
            if self.is_null() {
                Ok(fallback)
            } else {
                self.as_double()
            }
        }

        pub fn value_or_str(&self, fallback: &str) -> Result<String> {
            if self.is_null() {
                Ok(fallback.to_string())
            } else {
                Ok(self.as_string()?.to_string())
            }
        }

        pub fn as_doubles(&self) -> Result<Vec<f64>> {
            if self.is_number() {
                return Ok(vec![self.as_double()?]);
            }
            let list = match self {
                Self::List(l) => l,
                _ => return self.type_error("list of numbers"),
            };
            let mut out = Vec::new();
            for item in list {
                if item.is_number() {
                    out.push(item.as_double()?);
                } else if item.is_list() {
                    out.extend(item.as_doubles()?);
                } else {
                    return Err(FastAtomsError::input(format!(
                        "expected a number in a numeric list but found {}",
                        item.type_name()
                    )));
                }
            }
            Ok(out)
        }

        pub fn as_strings(&self) -> Result<Vec<String>> {
            if let Self::String(s) = self {
                return Ok(vec![s.clone()]);
            }
            let list = match self {
                Self::List(l) => l,
                _ => return self.type_error("list of strings"),
            };
            let mut out = Vec::with_capacity(list.len());
            for item in list {
                out.push(item.as_string()?.to_string());
            }
            Ok(out)
        }

        pub fn push_back(&mut self, v: Value) -> Result<()> {
            if self.is_null() {
                *self = Self::List(Vec::new());
            }
            match self {
                Self::List(l) => {
                    l.push(v);
                    Ok(())
                }
                _ => self.type_error("list"),
            }
        }

        pub fn insert(&mut self, key: String, v: Value) -> Result<()> {
            if self.is_null() {
                *self = Self::Map(Vec::new());
            }
            match self {
                Self::Map(m) => {
                    for (existing_key, existing_val) in m.iter_mut() {
                        if existing_key == &key {
                            *existing_val = v;
                            return Ok(());
                        }
                    }
                    m.push((key, v));
                    Ok(())
                }
                _ => self.type_error("map"),
            }
        }

        pub fn remove_key(&mut self, key: &str) -> Option<Value> {
            if let Self::Map(m) = self {
                if let Some(pos) = m.iter().position(|(k, _)| k == key) {
                    return Some(m.remove(pos).1);
                }
            }
            None
        }

        pub fn entry_mut(&mut self, key: &str) -> Result<&mut Value> {
            if self.is_null() {
                *self = Self::Map(Vec::new());
            }
            match self {
                Self::Map(m) => {
                    if let Some(pos) = m.iter().position(|(k, _)| k == key) {
                        return Ok(&mut m[pos].1);
                    }
                    m.push((key.to_string(), Self::Null));
                    Ok(&mut m.last_mut().unwrap().1)
                }
                _ => self.type_error("map"),
            }
        }

        fn is_flow_list(&self) -> bool {
            match self {
                Self::List(l) if !l.is_empty() => l.iter().all(|v| !v.is_list() && !v.is_map()),
                _ => false,
            }
        }

        fn flow_or_empty(&self) -> String {
            match self {
                Self::List(l) if l.is_empty() => "[]".to_string(),
                Self::Map(m) if m.is_empty() => "{}".to_string(),
                Self::List(l) if self.is_flow_list() => {
                    let mut out = String::from("[");
                    for (k, item) in l.iter().enumerate() {
                        if k != 0 {
                            out.push_str(", ");
                        }
                        out.push_str(&item.scalar_text());
                        if out.len() > MAX_FLOW_WIDTH {
                            return String::new();
                        }
                    }
                    out.push(']');
                    out
                }
                _ => String::new(),
            }
        }

        fn scalar_text(&self) -> String {
            match self {
                Self::Null => "null".to_string(),
                Self::Bool(b) => if *b { "true" } else { "false" }.to_string(),
                Self::Int(i) => i.to_string(),
                Self::Float(f) => format_double(*f),
                Self::String(s) => yaml_scalar(s),
                _ => String::new(),
            }
        }

        pub fn to_yaml(&self, indent: usize) -> String {
            let pad = " ".repeat(indent * 2);
            match self {
                Self::Null | Self::Bool(_) | Self::Int(_) | Self::Float(_) | Self::String(_) => {
                    format!("{}{}\n", pad, self.scalar_text())
                }
                Self::List(l) => {
                    let flow = self.flow_or_empty();
                    if !flow.is_empty() {
                        return format!("{}{}\n", pad, flow);
                    }
                    let mut out = String::new();
                    for item in l {
                        let item_flow = item.flow_or_empty();
                        if !item_flow.is_empty() {
                            out.push_str(&format!("{}- {}\n", pad, item_flow));
                        } else if item.is_map() {
                            let block = item.to_yaml(indent + 1);
                            let prefix = format!("{}- ", pad);
                            let replace_len = (indent + 1) * 2;
                            if block.len() >= replace_len {
                                out.push_str(&prefix);
                                out.push_str(&block[replace_len..]);
                            } else {
                                out.push_str(&block);
                            }
                        } else if item.is_list() {
                            out.push_str(&format!("{}-\n{}", pad, item.to_yaml(indent + 1)));
                        } else {
                            out.push_str(&format!("{}- {}\n", pad, item.scalar_text()));
                        }
                    }
                    out
                }
                Self::Map(m) => {
                    if m.is_empty() {
                        return format!("{}{{}}\n", pad);
                    }
                    let mut out = String::new();
                    for (key, value) in m {
                        if value.is_list() || value.is_map() {
                            let flow = value.flow_or_empty();
                            if !flow.is_empty() {
                                out.push_str(&format!("{}{}: {}\n", pad, key, flow));
                            } else {
                                out.push_str(&format!(
                                    "{}{}:\n{}",
                                    pad,
                                    key,
                                    value.to_yaml(indent + 1)
                                ));
                            }
                        } else {
                            out.push_str(&format!("{}{}: {}\n", pad, key, value.scalar_text()));
                        }
                    }
                    out
                }
            }
        }

        pub fn to_string(&self) -> String {
            match self {
                Self::Null => "null".to_string(),
                Self::Bool(b) => if *b { "true" } else { "false" }.to_string(),
                Self::Int(i) => i.to_string(),
                Self::Float(f) => format_double(*f),
                Self::String(s) => format!("'{}'", s),
                Self::List(l) => {
                    let parts: Vec<String> = l.iter().map(Value::to_string).collect();
                    format!("[{}]", parts.join(", "))
                }
                Self::Map(m) => {
                    let parts: Vec<String> = m
                        .iter()
                        .map(|(k, v)| format!("{}: {}", k, v.to_string()))
                        .collect();
                    format!("{{{}}}", parts.join(", "))
                }
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Task {
        SinglePoint,
        MolecularDynamics,
        Optimization,
        Phonon,
        NEB,
        Custom,
    }

    impl Default for Task {
        fn default() -> Self {
            Self::SinglePoint
        }
    }

    pub fn task_from_string(name: &str) -> Task {
        let key = lowercase(name).replace('-', "_");
        match key.as_str() {
            "single_point" | "singlepoint" | "energy" | "static" => Task::SinglePoint,
            "md" | "molecular_dynamics" | "dynamics" => Task::MolecularDynamics,
            "optimize" | "optimization" | "relax" | "minimize" | "minimization" => {
                Task::Optimization
            }
            "phonon" | "phonons" | "vibrations" | "frequencies" => Task::Phonon,
            "neb" | "band" | "reaction_path" | "saddle" => Task::NEB,
            _ => Task::Custom,
        }
    }

    pub fn task_to_string(task: Task) -> &'static str {
        match task {
            Task::SinglePoint => "single_point",
            Task::MolecularDynamics => "md",
            Task::Optimization => "optimize",
            Task::Phonon => "phonon",
            Task::NEB => "neb",
            Task::Custom => "custom",
        }
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct CalculatorParameters {
        pub name: String,
        pub parameters: Value,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct MolecularDynamicsParameters {
        pub ensemble: String,
        pub timestep_fs: f64,
        pub steps: i64,
        pub temperature_k: f64,
        pub pressure_gpa: f64,
        pub thermostat: String,
        pub friction: f64,
        pub seed: i64,
        pub initialize_velocities: bool,
        pub parameters: Value,
    }

    impl Default for MolecularDynamicsParameters {
        fn default() -> Self {
            Self {
                ensemble: "nve".to_string(),
                timestep_fs: 1.0,
                steps: 0,
                temperature_k: 0.0,
                pressure_gpa: 0.0,
                thermostat: String::new(),
                friction: 0.01,
                seed: 0,
                initialize_velocities: false,
                parameters: Value::Null,
            }
        }
    }

    impl MolecularDynamicsParameters {
        pub fn timestep_internal(&self) -> f64 {
            self.timestep_fs * units::fs
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct OptimizerParameters {
        pub algorithm: String,
        pub fmax: f64,
        pub max_steps: i64,
        pub relax_cell: bool,
        pub parameters: Value,
    }

    impl Default for OptimizerParameters {
        fn default() -> Self {
            Self {
                algorithm: "bfgs".to_string(),
                fmax: 0.05,
                max_steps: 200,
                relax_cell: false,
                parameters: Value::Null,
            }
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct PhononParameters {
        pub supercell: Vec<f64>,
        pub displacement: f64,
        pub symmetry: bool,
        pub symmetry_tolerance: f64,
        pub parameters: Value,
    }

    impl Default for PhononParameters {
        fn default() -> Self {
            Self {
                supercell: vec![2.0, 2.0, 2.0],
                displacement: 0.01,
                symmetry: true,
                symmetry_tolerance: 1e-5,
                parameters: Value::Null,
            }
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct BandParameters {
        pub initial: String,
        pub final_path: String,
        pub initial_structure: Value,
        pub final_structure: Value,
        pub band: String,
        pub images: i64,
        pub spring_constant: f64,
        pub climbing: bool,
        pub climb_threshold: f64,
        pub tangent: String,
        pub variable_springs: bool,
        pub spring_softening: f64,
        pub minimum_image: bool,
        pub fixed_atoms: Vec<i64>,
        pub automatic: bool,
        pub max_images: i64,
        pub coarse_fmax: f64,
        pub insert: String,
        pub prune: bool,
        pub prune_tolerance: f64,
        pub redistribute: bool,
        pub parameters: Value,
    }

    impl Default for BandParameters {
        fn default() -> Self {
            Self {
                initial: String::new(),
                final_path: String::new(),
                initial_structure: Value::Null,
                final_structure: Value::Null,
                band: String::new(),
                images: 7,
                spring_constant: 0.1,
                climbing: false,
                climb_threshold: 0.0,
                tangent: "improved".to_string(),
                variable_springs: false,
                spring_softening: 0.5,
                minimum_image: true,
                fixed_atoms: Vec::new(),
                automatic: false,
                max_images: 11,
                coarse_fmax: 0.2,
                insert: "energy".to_string(),
                prune: false,
                prune_tolerance: 0.01,
                redistribute: false,
                parameters: Value::Null,
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct OutputParameters {
        pub trajectory: String,
        pub log: String,
        pub interval: i64,
    }

    impl Default for OutputParameters {
        fn default() -> Self {
            Self {
                trajectory: String::new(),
                log: String::new(),
                interval: 1,
            }
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct SimulationParameters {
        pub task: Task,
        pub task_name: String,
        pub calculator: CalculatorParameters,
        pub md: MolecularDynamicsParameters,
        pub optimizer: OptimizerParameters,
        pub phonon: PhononParameters,
        pub neb: BandParameters,
        pub output: OutputParameters,
        pub raw: Value,
    }

    impl Default for SimulationParameters {
        fn default() -> Self {
            Self {
                task: Task::SinglePoint,
                task_name: "single_point".to_string(),
                calculator: CalculatorParameters::default(),
                md: MolecularDynamicsParameters::default(),
                optimizer: OptimizerParameters::default(),
                phonon: PhononParameters::default(),
                neb: BandParameters::default(),
                output: OutputParameters::default(),
                raw: Value::Null,
            }
        }
    }
}

pub mod yaml_input {
    use std::fs;
    use std::sync::Arc;

    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::constraints::{Constraint, ConstraintList, FixAtoms, FixLine, FixPlane};
    use crate::core::elements::{atomic_mass, number_from_symbol, MAX_ATOMIC_NUMBER};
    use crate::core::vec3::{Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};
    use crate::io::parameters::{
        task_from_string, BandParameters, CalculatorParameters, MolecularDynamicsParameters,
        OptimizerParameters, OutputParameters, PhononParameters, SimulationParameters, Value,
    };
    use crate::util::text::lowercase;

    #[derive(Clone, Debug, Default)]
    pub struct InputDeck {
        pub atoms: Atoms,
        pub simulation: SimulationParameters,
        pub document: Value,
    }

    fn item_is_scalar(node: &Value) -> bool {
        node.is_string() || node.is_number()
    }

    fn parse_index_list(node: &Value, what: &str) -> Result<Vec<i64>> {
        let mut out = Vec::new();
        let add_range = |text: &str, out: &mut Vec<i64>| -> Result<()> {
            let search_start = if text.starts_with('-') { 1 } else { 0 };
            let Some(rel) = text[search_start..].find('-') else {
                return Err(FastAtomsError::input(format!(
                    "{}: '{}' is not an index or an 'first-last' range",
                    what, text
                )));
            };
            let dash = search_start + rel;
            let first = &text[..dash];
            let last = &text[dash + 1..];
            let lo: i64 = first.parse().map_err(|_| {
                FastAtomsError::input(format!("{}: '{}' is not a range of integers", what, text))
            })?;
            let hi: i64 = last.parse().map_err(|_| {
                FastAtomsError::input(format!("{}: '{}' is not a range of integers", what, text))
            })?;
            if lo < 0 || hi < lo {
                return Err(FastAtomsError::input(format!(
                    "{}: '{}' is not a forward range",
                    what, text
                )));
            }
            for k in lo..=hi {
                out.push(k);
            }
            Ok(())
        };

        let add = |item: &Value, out: &mut Vec<i64>| -> Result<()> {
            if let Ok(s) = item.as_string() {
                add_range(s, out)
            } else if item.is_number() {
                let v = item.as_double()?;
                if v != v.floor() || v < 0.0 {
                    return Err(FastAtomsError::input(format!(
                        "{}: indices must be whole and not negative",
                        what
                    )));
                }
                out.push(v as i64);
                Ok(())
            } else {
                Err(FastAtomsError::input(format!(
                    "{}: expected integers or 'first-last' ranges",
                    what
                )))
            }
        };

        if item_is_scalar(node) {
            add(node, &mut out)?;
        } else if let Ok(list) = node.as_list() {
            for item in list {
                add(item, &mut out)?;
            }
        } else {
            return Err(FastAtomsError::input(format!(
                "{}: expected a list of indices",
                what
            )));
        }

        out.sort_unstable();
        out.dedup();
        Ok(out)
    }

    fn yaml_key_to_string(key: &serde_yaml::Value) -> String {
        match key {
            serde_yaml::Value::String(s) => s.clone(),
            serde_yaml::Value::Bool(b) => b.to_string(),
            serde_yaml::Value::Number(n) => n.to_string(),
            serde_yaml::Value::Null => "null".to_string(),
            serde_yaml::Value::Tagged(t) => yaml_key_to_string(&t.value),
            _ => String::new(),
        }
    }

    fn yaml_to_value(node: serde_yaml::Value) -> Value {
        match node {
            serde_yaml::Value::Null => Value::Null,
            serde_yaml::Value::Bool(b) => Value::Bool(b),
            serde_yaml::Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Value::Int(i)
                } else if let Some(u) = n.as_u64() {
                    if let Ok(i) = i64::try_from(u) {
                        Value::Int(i)
                    } else {
                        Value::Float(u as f64)
                    }
                } else if let Some(f) = n.as_f64() {
                    Value::Float(f)
                } else {
                    Value::String(n.to_string())
                }
            }
            serde_yaml::Value::String(s) => Value::String(s),
            serde_yaml::Value::Sequence(seq) => {
                Value::List(seq.into_iter().map(yaml_to_value).collect())
            }
            serde_yaml::Value::Mapping(map) => Value::Map(
                map.into_iter()
                    .map(|(k, v)| (yaml_key_to_string(&k), yaml_to_value(v)))
                    .collect(),
            ),
            serde_yaml::Value::Tagged(tagged) => {
                let tag = tagged.tag.to_string();
                if tag == "!" {
                    if let serde_yaml::Value::String(s) = tagged.value {
                        return Value::String(s);
                    }
                }
                yaml_to_value(tagged.value)
            }
        }
    }

    fn first_of<'a>(node: &'a Value, names: &[&str]) -> &'a Value {
        for name in names {
            if let Some(found) = node.find(name) {
                return found;
            }
        }
        Value::null()
    }

    fn parse_direction(node: &Value, what: &str) -> Result<Vec3> {
        if node.is_null() {
            return Err(FastAtomsError::input(format!(
                "{}: a direction is required",
                what
            )));
        }
        if let Ok(name) = node.as_string() {
            return match lowercase(name).as_str() {
                "x" => Ok(Vec3::new(1.0, 0.0, 0.0)),
                "y" => Ok(Vec3::new(0.0, 1.0, 0.0)),
                "z" => Ok(Vec3::new(0.0, 0.0, 1.0)),
                _ => Err(FastAtomsError::input(format!(
                    "{}: '{}' is not an axis; use x, y, z or three numbers",
                    what, name
                ))),
            };
        }
        let values = node.as_doubles()?;
        if values.len() != 3 {
            return Err(FastAtomsError::input(format!(
                "{}: expected an axis name or three numbers",
                what
            )));
        }
        Ok(Vec3::new(values[0], values[1], values[2]))
    }

    fn parse_selection(entry: &Value, what: &str) -> Result<Vec<usize>> {
        let indices = first_of(entry, &["indices", "atoms", "index"]);
        let mask = first_of(entry, &["mask"]);
        if !indices.is_null() && !mask.is_null() {
            return Err(FastAtomsError::input(format!(
                "{}: give either indices or mask, not both",
                what
            )));
        }
        let mut out = Vec::new();
        if !mask.is_null() {
            let Ok(list) = mask.as_list() else {
                return Err(FastAtomsError::input(format!(
                    "{}.mask: expected a list of true/false",
                    what
                )));
            };
            for (pos, flag) in list.iter().enumerate() {
                if flag.as_bool()? {
                    out.push(pos);
                }
            }
            return Ok(out);
        }
        if indices.is_null() {
            return Err(FastAtomsError::input(format!(
                "{}: needs indices or a mask saying which atoms it holds",
                what
            )));
        }
        for idx in parse_index_list(indices, &format!("{}.indices", what))? {
            out.push(idx as usize);
        }
        Ok(out)
    }

    fn constraint_type_name(constraint: &dyn Constraint) -> Result<&'static str> {
        match constraint.name() {
            "FixAtoms" => Ok("fix_atoms"),
            "FixLine" => Ok("fix_line"),
            "FixPlane" => Ok("fix_plane"),
            other => Err(FastAtomsError::input(format!(
                "constraints: '{}' cannot be written to YAML",
                other
            ))),
        }
    }

    fn direction_value(v: Vec3) -> Value {
        let axis = |a: f64, b: f64, c: f64| {
            (v.x - a).abs() < 1e-12 && (v.y - b).abs() < 1e-12 && (v.z - c).abs() < 1e-12
        };
        if axis(1.0, 0.0, 0.0) {
            Value::String("x".to_string())
        } else if axis(0.0, 1.0, 0.0) {
            Value::String("y".to_string())
        } else if axis(0.0, 0.0, 1.0) {
            Value::String("z".to_string())
        } else {
            Value::List(vec![
                Value::Float(v.x),
                Value::Float(v.y),
                Value::Float(v.z),
            ])
        }
    }

    fn parse_constraint(entry: &Value, position: usize) -> Result<Arc<dyn Constraint>> {
        let what = format!("constraints[{}]", position);
        if !entry.is_map() {
            return Err(FastAtomsError::input(format!(
                "{}: expected a mapping with a type and the atoms it holds",
                what
            )));
        }
        let ctype = first_of(entry, &["type", "name", "kind"]);
        if ctype.is_null() {
            return Err(FastAtomsError::input(format!(
                "{}: needs a type (fix_atoms, fix_line or fix_plane)",
                what
            )));
        }
        let type_str = ctype.as_string()?;
        let key: String = lowercase(type_str)
            .chars()
            .filter(|&c| c != '_' && c != '-' && c != ' ')
            .collect();

        match key.as_str() {
            "fixatoms" | "fix" | "fixed" | "freeze" => {
                Ok(Arc::new(FixAtoms::new(parse_selection(entry, &what)?)))
            }
            "fixline" | "line" => {
                let sel = parse_selection(entry, &what)?;
                let dir = parse_direction(
                    first_of(entry, &["direction", "axis", "along"]),
                    &format!("{}.direction", what),
                )?;
                Ok(Arc::new(FixLine::new(sel, dir)?))
            }
            "fixplane" | "plane" => {
                let sel = parse_selection(entry, &what)?;
                let normal = parse_direction(
                    first_of(entry, &["normal", "axis", "perpendicular"]),
                    &format!("{}.normal", what),
                )?;
                Ok(Arc::new(FixPlane::new(sel, normal)?))
            }
            _ => Err(FastAtomsError::input(format!(
                "{}: '{}' is not a constraint; use fix_atoms, fix_line or fix_plane",
                what, type_str
            ))),
        }
    }

    fn parse_cell(node: &Value) -> Result<Cell> {
        if node.is_null() {
            return Ok(Cell::default());
        }
        if node.is_number() {
            return Ok(Cell::cubic(node.as_double()?));
        }
        if node.is_map() {
            let a = first_of(node, &["a"]).as_double()?;
            let b = first_of(node, &["b"]).as_double()?;
            let c = first_of(node, &["c"]).as_double()?;
            let alpha = first_of(node, &["alpha"]).value_or_f64(90.0)?;
            let beta = first_of(node, &["beta"]).value_or_f64(90.0)?;
            let gamma = first_of(node, &["gamma"]).value_or_f64(90.0)?;
            return Cell::from_parameters(a, b, c, alpha, beta, gamma, [true, true, true]);
        }
        let values = node.as_doubles()?;
        match values.len() {
            1 => Ok(Cell::cubic(values[0])),
            3 => Ok(Cell::orthorhombic(values[0], values[1], values[2])),
            6 => Cell::from_parameters(
                values[0],
                values[1],
                values[2],
                values[3],
                values[4],
                values[5],
                [true, true, true],
            ),
            9 => Ok(Cell::new(
                Mat3::new(
                    values[0], values[1], values[2], values[3], values[4], values[5], values[6],
                    values[7], values[8],
                ),
                [true, true, true],
            )),
            n => Err(FastAtomsError::input(format!(
                "cell: expected a single length, 3 lengths, 6 lattice parameters, or a 3x3 matrix, but got {} numbers",
                n
            ))),
        }
    }

    fn parse_pbc(node: &Value, fallback: [bool; 3]) -> Result<[bool; 3]> {
        if node.is_null() {
            return Ok(fallback);
        }
        if node.is_bool() {
            let v = node.as_bool()?;
            return Ok([v, v, v]);
        }
        if let Ok(text) = node.as_string() {
            let mut pbc = [false, false, false];
            for c in lowercase(text).chars() {
                match c {
                    'x' => pbc[0] = true,
                    'y' => pbc[1] = true,
                    'z' => pbc[2] = true,
                    'f' | 'n' | ' ' => {}
                    _ => {
                        return Err(FastAtomsError::input(format!(
                            "pbc: unexpected character '{}' (expected some combination of x, y and z)",
                            c
                        )));
                    }
                }
            }
            return Ok(pbc);
        }
        if let Ok(list) = node.as_list() {
            if list.len() == 3 {
                let mut pbc = [false; 3];
                for (k, item) in list.iter().enumerate() {
                    pbc[k] = if item.is_bool() {
                        item.as_bool()?
                    } else {
                        item.as_int()? != 0
                    };
                }
                return Ok(pbc);
            }
        }
        Err(FastAtomsError::input(
            "pbc: expected a boolean, a list of 3 booleans, or a string such as 'xy'",
        ))
    }

    fn parse_vector_array(node: &Value, natoms: usize, what: &str) -> Result<Vec<f64>> {
        if node.is_null() {
            return Ok(Vec::new());
        }
        let values = node.as_doubles()?;
        if values.len() != 3 * natoms {
            return Err(FastAtomsError::input(format!(
                "{}: expected {} numbers for {} atoms, got {}",
                what,
                3 * natoms,
                natoms,
                values.len()
            )));
        }
        Ok(values)
    }

    fn parse_scalar_array(node: &Value, natoms: usize, what: &str) -> Result<Vec<f64>> {
        if node.is_null() {
            return Ok(Vec::new());
        }
        let values = node.as_doubles()?;
        if values.len() != natoms {
            return Err(FastAtomsError::input(format!(
                "{}: expected {} numbers, got {}",
                what,
                natoms,
                values.len()
            )));
        }
        Ok(values)
    }

    struct AtomEntry {
        number: i32,
        position: Vec3,
        mass: Option<f64>,
        charge: Option<f64>,
        tag: Option<i32>,
        velocity: Option<Vec3>,
        momentum: Option<Vec3>,
    }

    fn species_to_number(node: &Value) -> Result<i32> {
        if let Ok(s) = node.as_string() {
            return number_from_symbol(s);
        }
        if node.is_int() {
            let z = node.as_int()?;
            if z < 0 || z > MAX_ATOMIC_NUMBER as i64 {
                return Err(FastAtomsError::input(format!(
                    "atomic number {} is out of range",
                    z
                )));
            }
            return Ok(z as i32);
        }
        Err(FastAtomsError::input(format!(
            "expected a chemical symbol or an atomic number, found {}",
            node.type_name()
        )))
    }

    fn parse_atom_entry(node: &Value, index: usize) -> Result<AtomEntry> {
        let where_str = format!("atoms[{}]", index);
        if let Ok(list) = node.as_list() {
            if list.len() != 4 {
                return Err(FastAtomsError::input(format!(
                    "{}: the compact form must be [symbol, x, y, z]",
                    where_str
                )));
            }
            return Ok(AtomEntry {
                number: species_to_number(&list[0])?,
                position: Vec3::new(
                    list[1].as_double()?,
                    list[2].as_double()?,
                    list[3].as_double()?,
                ),
                mass: None,
                charge: None,
                tag: None,
                velocity: None,
                momentum: None,
            });
        }
        if !node.is_map() {
            return Err(FastAtomsError::input(format!(
                "{}: expected a mapping or a [symbol, x, y, z] list",
                where_str
            )));
        }

        let species = first_of(node, &["symbol", "element", "species", "number", "Z"]);
        if species.is_null() {
            return Err(FastAtomsError::input(format!(
                "{}: missing 'symbol' (or 'number')",
                where_str
            )));
        }
        let number = species_to_number(species)?;

        let position_val = first_of(node, &["position", "positions", "xyz", "r"]);
        if position_val.is_null() {
            return Err(FastAtomsError::input(format!(
                "{}: missing 'position'",
                where_str
            )));
        }
        let r = position_val.as_doubles()?;
        if r.len() != 3 {
            return Err(FastAtomsError::input(format!(
                "{}: 'position' must have 3 components, got {}",
                where_str,
                r.len()
            )));
        }
        let position = Vec3::new(r[0], r[1], r[2]);

        let mass_v = first_of(node, &["mass"]);
        let mass = if !mass_v.is_null() {
            Some(mass_v.as_double()?)
        } else {
            None
        };
        let charge_v = first_of(node, &["charge", "q"]);
        let charge = if !charge_v.is_null() {
            Some(charge_v.as_double()?)
        } else {
            None
        };
        let tag_v = first_of(node, &["tag"]);
        let tag = if !tag_v.is_null() {
            Some(tag_v.as_int()? as i32)
        } else {
            None
        };
        let vel_v = first_of(node, &["velocity"]);
        let velocity = if !vel_v.is_null() {
            let vals = vel_v.as_doubles()?;
            if vals.len() != 3 {
                return Err(FastAtomsError::input(format!(
                    "{}: 'velocity' must have 3 components",
                    where_str
                )));
            }
            Some(Vec3::new(vals[0], vals[1], vals[2]))
        } else {
            None
        };
        let mom_v = first_of(node, &["momentum"]);
        let momentum = if !mom_v.is_null() {
            let vals = mom_v.as_doubles()?;
            if vals.len() != 3 {
                return Err(FastAtomsError::input(format!(
                    "{}: 'momentum' must have 3 components",
                    where_str
                )));
            }
            Some(Vec3::new(vals[0], vals[1], vals[2]))
        } else {
            None
        };

        Ok(AtomEntry {
            number,
            position,
            mass,
            charge,
            tag,
            velocity,
            momentum,
        })
    }

    fn as_input_error<T>(section: &str, res: Result<T>) -> Result<T> {
        match res {
            Ok(v) => Ok(v),
            Err(FastAtomsError::InputError(m)) => Err(FastAtomsError::InputError(m)),
            Err(FastAtomsError::InvalidArgument(m)) | Err(FastAtomsError::OutOfRange(m)) => {
                Err(FastAtomsError::InputError(format!("{}: {}", section, m)))
            }
            Err(e) => Err(e),
        }
    }

    pub fn atoms_from_value(structure: &Value) -> Result<Atoms> {
        as_input_error("structure", atoms_from_value_impl(structure))
    }

    pub fn simulation_from_value(node: &Value) -> Result<SimulationParameters> {
        as_input_error("simulation", simulation_from_value_impl(node))
    }

    fn atoms_from_value_impl(structure: &Value) -> Result<Atoms> {
        if structure.is_null() {
            return Err(FastAtomsError::input("structure: section is empty"));
        }
        if !structure.is_map() {
            return Err(FastAtomsError::input(format!(
                "structure: expected a mapping, found {}",
                structure.type_name()
            )));
        }

        let mut cell = parse_cell(first_of(structure, &["cell", "lattice", "unit_cell"]))?;
        let pbc_default = if cell.is_zero() {
            [false, false, false]
        } else {
            [true, true, true]
        };
        cell.set_pbc(parse_pbc(
            first_of(structure, &["pbc", "periodic", "boundary"]),
            pbc_default,
        )?);

        let coord_system = first_of(
            structure,
            &["coordinates", "coordinate_system", "positions_are"],
        );
        let mut scaled_input = false;
        if !coord_system.is_null() {
            let mode = lowercase(coord_system.as_string()?);
            if matches!(
                mode.as_str(),
                "scaled" | "fractional" | "direct" | "crystal" | "relative"
            ) {
                scaled_input = true;
            } else if !matches!(mode.as_str(), "cartesian" | "absolute" | "angstrom") {
                return Err(FastAtomsError::input(format!(
                    "coordinates: expected 'cartesian' or 'scaled', got '{}'",
                    mode
                )));
            }
        }

        let mut numbers = Vec::new();
        let mut positions = Vec::new();
        let mut masses = Vec::new();
        let mut charges = Vec::new();
        let mut velocities = Vec::new();
        let mut momenta = Vec::new();
        let mut tags = Vec::new();
        let mut have_masses = false;
        let mut have_charges = false;
        let mut have_tags = false;
        let mut have_velocities = false;
        let mut have_momenta = false;

        let atom_list = first_of(structure, &["atoms", "sites", "particles"]);
        if !atom_list.is_null() {
            let Ok(list) = atom_list.as_list() else {
                return Err(FastAtomsError::input("atoms: expected a list of atoms"));
            };
            let natoms = list.len();
            numbers.reserve(natoms);
            positions.reserve(3 * natoms);
            masses.resize(natoms, 0.0);
            charges.resize(natoms, 0.0);
            tags.resize(natoms, 0);
            velocities.resize(3 * natoms, 0.0);
            momenta.resize(3 * natoms, 0.0);

            for (i, item) in list.iter().enumerate() {
                let entry = parse_atom_entry(item, i)?;
                numbers.push(entry.number);
                positions.push(entry.position.x);
                positions.push(entry.position.y);
                positions.push(entry.position.z);
                if let Some(m) = entry.mass {
                    have_masses = true;
                    masses[i] = m;
                } else {
                    masses[i] = atomic_mass(entry.number)?;
                }
                if let Some(q) = entry.charge {
                    have_charges = true;
                    charges[i] = q;
                }
                if let Some(t) = entry.tag {
                    have_tags = true;
                    tags[i] = t;
                }
                if let Some(v) = entry.velocity {
                    have_velocities = true;
                    v.store(&mut velocities[3 * i..3 * i + 3]);
                }
                if let Some(p) = entry.momentum {
                    have_momenta = true;
                    p.store(&mut momenta[3 * i..3 * i + 3]);
                }
            }
        } else {
            let symbols = first_of(structure, &["symbols", "elements", "species"]);
            let numbers_node = first_of(structure, &["numbers", "atomic_numbers"]);
            if symbols.is_null() && numbers_node.is_null() {
                return Err(FastAtomsError::input(
                    "structure: expected either an 'atoms' list or 'symbols'/'numbers' arrays",
                ));
            }
            if !symbols.is_null() {
                for s in symbols.as_strings()? {
                    numbers.push(number_from_symbol(&s)?);
                }
            } else {
                for item in numbers_node.as_list()? {
                    numbers.push(species_to_number(item)?);
                }
            }

            let positions_node = first_of(structure, &["positions", "coords", "xyz"]);
            if positions_node.is_null() {
                return Err(FastAtomsError::input("structure: missing 'positions'"));
            }
            positions = parse_vector_array(positions_node, numbers.len(), "positions")?;

            masses = parse_scalar_array(first_of(structure, &["masses"]), numbers.len(), "masses")?;
            have_masses = !masses.is_empty();
            charges =
                parse_scalar_array(first_of(structure, &["charges"]), numbers.len(), "charges")?;
            have_charges = !charges.is_empty();
            velocities = parse_vector_array(
                first_of(structure, &["velocities"]),
                numbers.len(),
                "velocities",
            )?;
            have_velocities = !velocities.is_empty();
            momenta =
                parse_vector_array(first_of(structure, &["momenta"]), numbers.len(), "momenta")?;
            have_momenta = !momenta.is_empty();

            let tags_node = first_of(structure, &["tags"]);
            if !tags_node.is_null() {
                for t in parse_scalar_array(tags_node, numbers.len(), "tags")? {
                    tags.push(t as i32);
                }
                have_tags = true;
            }
        }

        if scaled_input && !cell.is_invertible() {
            return Err(FastAtomsError::input(
                "coordinates: fractional coordinates need a full 3x3 cell",
            ));
        }

        let mut atoms = Atoms::new(numbers, positions, cell)?;
        if scaled_input {
            let fractional = atoms.positions().to_vec();
            atoms.set_scaled_positions(&fractional)?;
        }
        if have_masses {
            atoms.set_masses(&masses)?;
        }
        if have_charges {
            atoms.set_charges(&charges)?;
        }
        if have_tags {
            atoms.set_tags(&tags)?;
        }
        if have_momenta {
            atoms.set_momenta(&momenta)?;
        } else if have_velocities {
            atoms.set_velocities(&velocities)?;
        }

        let arrays = first_of(structure, &["arrays"]);
        if !arrays.is_null() {
            let Ok(map) = arrays.as_map() else {
                return Err(FastAtomsError::input(
                    "arrays: expected a mapping of name to data",
                ));
            };
            for (name, data) in map {
                let values = data.as_doubles()?;
                if atoms.empty() || values.len() % atoms.size() != 0 {
                    return Err(FastAtomsError::input(format!(
                        "arrays.{}: {} values do not divide evenly among {} atoms",
                        name,
                        values.len(),
                        atoms.size()
                    )));
                }
                let ncols = values.len() / atoms.size();
                atoms.set_array(name, values, ncols)?;
            }
        }

        let constraints_node = first_of(structure, &["constraints", "constraint"]);
        if !constraints_node.is_null() {
            let mut constraints: ConstraintList = Vec::new();
            if constraints_node.is_map() {
                constraints.push(parse_constraint(constraints_node, 0)?);
            } else if let Ok(list) = constraints_node.as_list() {
                for (pos, entry) in list.iter().enumerate() {
                    constraints.push(parse_constraint(entry, pos)?);
                }
            } else {
                return Err(FastAtomsError::input(
                    "constraints: expected a list of constraints",
                ));
            }
            if let Err(err) = atoms.set_constraints(constraints) {
                if let FastAtomsError::ConstraintError(m) = err {
                    return Err(FastAtomsError::input(format!("constraints: {}", m)));
                }
                return Err(err);
            }
        }

        if first_of(structure, &["wrap"]).value_or_bool(false)? {
            atoms.wrap(1e-7);
        }
        Ok(atoms)
    }

    fn simulation_from_value_impl(node: &Value) -> Result<SimulationParameters> {
        let mut params = SimulationParameters {
            raw: node.clone(),
            ..SimulationParameters::default()
        };
        if node.is_null() {
            return Ok(params);
        }
        if !node.is_map() {
            return Err(FastAtomsError::input(format!(
                "simulation: expected a mapping, found {}",
                node.type_name()
            )));
        }

        params.task_name = first_of(node, &["task", "run", "mode"]).value_or_str("single_point")?;
        params.task = task_from_string(&params.task_name);

        let calc = first_of(node, &["calculator", "potential", "model"]);
        if !calc.is_null() {
            if let Ok(s) = calc.as_string() {
                params.calculator.name = s.to_string();
            } else if let Ok(map) = calc.as_map() {
                let mut cp = CalculatorParameters {
                    name: first_of(calc, &["name", "type"]).value_or_str("")?,
                    parameters: first_of(calc, &["parameters", "params", "options"]).clone(),
                };
                if cp.parameters.is_null() {
                    let rest: Vec<(String, Value)> = map
                        .iter()
                        .filter(|(k, _)| k != "name" && k != "type")
                        .cloned()
                        .collect();
                    if !rest.is_empty() {
                        cp.parameters = Value::Map(rest);
                    }
                }
                params.calculator = cp;
            } else {
                return Err(FastAtomsError::input(
                    "calculator: expected a name or a mapping",
                ));
            }
        }

        let md = first_of(node, &["md", "dynamics", "molecular_dynamics"]);
        if !md.is_null() {
            let mut m = MolecularDynamicsParameters {
                parameters: md.clone(),
                ensemble: lowercase(&first_of(md, &["ensemble"]).value_or_str("nve")?),
                timestep_fs: first_of(md, &["timestep", "dt", "time_step"]).value_or_f64(1.0)?,
                steps: first_of(md, &["steps", "n_steps", "nsteps", "num_steps"])
                    .value_or_i64(0)?,
                temperature_k: first_of(md, &["temperature", "temperature_K", "T"])
                    .value_or_f64(0.0)?,
                pressure_gpa: first_of(md, &["pressure", "pressure_GPa", "P"]).value_or_f64(0.0)?,
                thermostat: first_of(md, &["thermostat"]).value_or_str("")?,
                friction: first_of(md, &["friction", "damping"]).value_or_f64(0.01)?,
                seed: first_of(md, &["seed", "random_seed"]).value_or_i64(0)?,
                initialize_velocities: first_of(md, &["initialize_velocities", "init_velocities"])
                    .value_or_bool(false)?,
            };
            if m.timestep_fs <= 0.0 {
                return Err(FastAtomsError::input("md.timestep: must be positive"));
            }
            if m.steps < 0 {
                return Err(FastAtomsError::input("md.steps: must not be negative"));
            }
            params.md = std::mem::take(&mut m);
        }

        let opt = first_of(node, &["optimizer", "optimization", "relaxation"]);
        if !opt.is_null() {
            let o = OptimizerParameters {
                parameters: opt.clone(),
                algorithm: lowercase(
                    &first_of(opt, &["algorithm", "method", "name"]).value_or_str("bfgs")?,
                ),
                fmax: first_of(opt, &["fmax", "force_tolerance"]).value_or_f64(0.05)?,
                max_steps: first_of(opt, &["max_steps", "steps", "maxiter"]).value_or_i64(200)?,
                relax_cell: first_of(opt, &["relax_cell", "variable_cell", "cell"])
                    .value_or_bool(false)?,
            };
            if o.fmax <= 0.0 {
                return Err(FastAtomsError::input("optimizer.fmax: must be positive"));
            }
            params.optimizer = o;
        }

        let ph = first_of(node, &["phonons", "phonon", "vibrations"]);
        if !ph.is_null() {
            let mut p = PhononParameters {
                parameters: ph.clone(),
                ..PhononParameters::default()
            };
            let sc = first_of(ph, &["supercell", "supercell_matrix", "dim"]);
            if !sc.is_null() {
                let entries = if sc.is_number() {
                    vec![sc.as_double()?; 3]
                } else {
                    sc.as_doubles()?
                };
                if entries.len() != 3 && entries.len() != 9 {
                    return Err(FastAtomsError::input(
                        "phonons.supercell: expected 1, 3 or 9 integers",
                    ));
                }
                for &n in &entries {
                    if n != n.floor() {
                        return Err(FastAtomsError::input(
                            "phonons.supercell: entries must be whole numbers",
                        ));
                    }
                }
                p.supercell = entries;
            }
            p.displacement = first_of(ph, &["displacement", "distance", "delta"]).value_or_f64(0.01)?;
            p.symmetry = first_of(ph, &["symmetry", "use_symmetry"]).value_or_bool(true)?;
            p.symmetry_tolerance =
                first_of(ph, &["symmetry_tolerance", "symprec", "tolerance"]).value_or_f64(1e-5)?;
            if p.displacement <= 0.0 {
                return Err(FastAtomsError::input(
                    "phonons.displacement: must be positive",
                ));
            }
            if p.symmetry_tolerance <= 0.0 {
                return Err(FastAtomsError::input(
                    "phonons.symmetry_tolerance: must be positive",
                ));
            }
            params.phonon = p;
        }

        let band = first_of(node, &["neb", "band", "reaction_path"]);
        if !band.is_null() {
            let mut b = BandParameters {
                parameters: band.clone(),
                ..BandParameters::default()
            };
            let start = first_of(band, &["initial", "start", "reactant"]);
            if start.is_map() {
                b.initial_structure = start.clone();
            } else {
                b.initial = start.value_or_str("")?;
            }
            let stop = first_of(band, &["final", "end", "product"]);
            if stop.is_map() {
                b.final_structure = stop.clone();
            } else {
                b.final_path = stop.value_or_str("")?;
            }
            b.band = first_of(band, &["band", "images_file", "path"]).value_or_str("")?;
            b.images = first_of(band, &["images", "nimages"]).value_or_i64(7)?;
            b.spring_constant =
                first_of(band, &["spring_constant", "k", "spring"]).value_or_f64(0.1)?;
            b.climbing = first_of(band, &["climb", "climbing", "cineb"]).value_or_bool(false)?;
            b.climb_threshold =
                first_of(band, &["climb_threshold", "climbing_threshold"]).value_or_f64(0.0)?;
            b.tangent = lowercase(
                &first_of(band, &["tangent", "tangent_estimate"]).value_or_str("improved")?,
            );
            b.variable_springs =
                first_of(band, &["variable_springs", "variable_k"]).value_or_bool(false)?;
            b.spring_softening =
                first_of(band, &["spring_softening", "k_min_fraction"]).value_or_f64(0.5)?;
            b.minimum_image = first_of(band, &["minimum_image", "wrap"]).value_or_bool(true)?;

            let fix = first_of(band, &["fix", "fixed", "fixed_atoms", "constrain"]);
            if !fix.is_null() {
                b.fixed_atoms = parse_index_list(fix, "neb.fix")?;
            }

            b.automatic = first_of(band, &["auto", "autoneb", "adaptive"]).value_or_bool(false)?;
            b.max_images = first_of(band, &["max_images", "maximum_images"]).value_or_i64(11)?;
            b.coarse_fmax = first_of(band, &["coarse_fmax", "growing_fmax"]).value_or_f64(0.2)?;
            b.insert =
                lowercase(&first_of(band, &["insert", "insertion"]).value_or_str("energy")?);
            b.prune = first_of(band, &["prune", "remove"]).value_or_bool(false)?;
            b.prune_tolerance = first_of(band, &["prune_tolerance"]).value_or_f64(0.01)?;
            b.redistribute = first_of(band, &["redistribute", "respace"]).value_or_bool(false)?;

            if b.band.is_empty() && b.final_path.is_empty() && b.final_structure.is_null() {
                return Err(FastAtomsError::input(
                    "neb: needs a 'final' endpoint, or a 'band' file to start from",
                ));
            }
            if b.images < 3 {
                return Err(FastAtomsError::input(
                    "neb.images: a band needs at least 3 images",
                ));
            }
            if b.spring_constant <= 0.0 {
                return Err(FastAtomsError::input(
                    "neb.spring_constant: must be positive",
                ));
            }
            if b.max_images < b.images {
                return Err(FastAtomsError::input(
                    "neb.max_images: must not be smaller than neb.images",
                ));
            }
            params.neb = b;
        }

        let out = first_of(node, &["output", "io"]);
        if !out.is_null() {
            let op = OutputParameters {
                trajectory: first_of(out, &["trajectory", "traj"]).value_or_str("")?,
                log: first_of(out, &["log", "logfile"]).value_or_str("")?,
                interval: first_of(out, &["interval", "every", "write_every"]).value_or_i64(1)?,
            };
            if op.interval < 1 {
                return Err(FastAtomsError::input("output.interval: must be at least 1"));
            }
            params.output = op;
        }

        Ok(params)
    }

    pub fn parse_yaml_string(text: &str) -> Result<Value> {
        let parsed: serde_yaml::Value = serde_yaml::from_str(text).map_err(|err| {
            if let Some(loc) = err.location() {
                FastAtomsError::input(format!(
                    "YAML parse error at line {}, column {}: {}",
                    loc.line(),
                    loc.column(),
                    err
                ))
            } else {
                FastAtomsError::input(format!("YAML parse error: {}", err))
            }
        })?;
        Ok(yaml_to_value(parsed))
    }

    pub fn parse_yaml_file(path: &str) -> Result<Value> {
        let text = fs::read_to_string(path)
            .map_err(|_| FastAtomsError::input(format!("cannot open input file '{}'", path)))?;
        parse_yaml_string(&text).map_err(|e| match e {
            FastAtomsError::InputError(m) => FastAtomsError::input(format!("{}: {}", path, m)),
            other => other,
        })
    }

    pub fn read_yaml_string(text: &str) -> Result<InputDeck> {
        let document = parse_yaml_string(text)?;
        let structure = first_of(&document, &["structure", "system", "atoms_object"]);
        let target = if structure.is_null() {
            &document
        } else {
            structure
        };
        let atoms = atoms_from_value(target)?;
        let simulation =
            simulation_from_value(first_of(&document, &["simulation", "run", "calculation"]))?;
        Ok(InputDeck {
            atoms,
            simulation,
            document,
        })
    }

    pub fn read_yaml_file(path: &str) -> Result<InputDeck> {
        let text = fs::read_to_string(path)
            .map_err(|_| FastAtomsError::input(format!("cannot open input file '{}'", path)))?;
        read_yaml_string(&text).map_err(|e| match e {
            FastAtomsError::InputError(m) => FastAtomsError::input(format!("{}: {}", path, m)),
            other => other,
        })
    }

    pub fn write_yaml_string(atoms: &Atoms, scaled: bool) -> Result<String> {
        let mut structure = Value::empty_map();

        let cell_rows: Vec<Value> = (0..3)
            .map(|r| {
                let v = atoms.cell().matrix().row(r);
                Value::List(vec![
                    Value::Float(v.x),
                    Value::Float(v.y),
                    Value::Float(v.z),
                ])
            })
            .collect();
        structure.insert("cell".to_string(), Value::List(cell_rows))?;

        let pbc = atoms.pbc();
        structure.insert(
            "pbc".to_string(),
            Value::List(vec![
                Value::Bool(pbc[0]),
                Value::Bool(pbc[1]),
                Value::Bool(pbc[2]),
            ]),
        )?;
        structure.insert(
            "coordinates".to_string(),
            Value::String(if scaled { "scaled" } else { "cartesian" }.to_string()),
        )?;

        let coords = if scaled {
            atoms.scaled_positions(false)?
        } else {
            atoms.positions().to_vec()
        };
        let momenta = atoms.momenta();
        let charges = atoms.charges();
        let tags = atoms.tags();

        let mut entries = Vec::with_capacity(atoms.size());
        for i in 0..atoms.size() {
            let mut entry = Value::empty_map();
            entry.insert("symbol".to_string(), Value::String(atoms.symbol(i)?))?;
            entry.insert(
                "position".to_string(),
                Value::List(vec![
                    Value::Float(coords[3 * i]),
                    Value::Float(coords[3 * i + 1]),
                    Value::Float(coords[3 * i + 2]),
                ]),
            )?;
            if atoms.has_masses() {
                entry.insert("mass".to_string(), Value::Float(atoms.mass(i)?))?;
            }
            if atoms.has_charges() {
                entry.insert("charge".to_string(), Value::Float(charges[i]))?;
            }
            if atoms.has_tags() {
                entry.insert("tag".to_string(), Value::Int(tags[i] as i64))?;
            }
            if atoms.has_momenta() {
                entry.insert(
                    "momentum".to_string(),
                    Value::List(vec![
                        Value::Float(momenta[3 * i]),
                        Value::Float(momenta[3 * i + 1]),
                        Value::Float(momenta[3 * i + 2]),
                    ]),
                )?;
            }
            entries.push(entry);
        }
        structure.insert("atoms".to_string(), Value::List(entries))?;

        let extra = atoms.array_names();
        if !extra.is_empty() {
            let mut arrays = Value::empty_map();
            for name in extra {
                let array = atoms.array(&name)?;
                let mut rows = Vec::with_capacity(atoms.size());
                if array.ncols == 1 {
                    for &val in &array.data {
                        rows.push(Value::Float(val));
                    }
                } else {
                    for i in 0..atoms.size() {
                        let row: Vec<Value> = (0..array.ncols)
                            .map(|c| Value::Float(array.data[i * array.ncols + c]))
                            .collect();
                        rows.push(Value::List(row));
                    }
                }
                arrays.insert(name, Value::List(rows))?;
            }
            structure.insert("arrays".to_string(), arrays)?;
        }

        if atoms.has_constraints() {
            let mut written = Vec::with_capacity(atoms.constraints().len());
            for constraint in atoms.constraints() {
                let mut entry = Value::empty_map();
                entry.insert(
                    "type".to_string(),
                    Value::String(constraint_type_name(constraint.as_ref())?.to_string()),
                )?;
                let indices: Vec<Value> = constraint
                    .indices()
                    .iter()
                    .map(|&idx| Value::Int(idx as i64))
                    .collect();
                entry.insert("indices".to_string(), Value::List(indices))?;
                if let Some(line) = constraint.as_any().downcast_ref::<FixLine>() {
                    entry.insert("direction".to_string(), direction_value(line.direction()))?;
                } else if let Some(plane) = constraint.as_any().downcast_ref::<FixPlane>() {
                    entry.insert("normal".to_string(), direction_value(plane.normal()))?;
                }
                written.push(entry);
            }
            structure.insert("constraints".to_string(), Value::List(written))?;
        }

        let mut document = Value::empty_map();
        document.insert("structure".to_string(), structure)?;
        Ok(document.to_yaml(0))
    }

    pub fn write_yaml_file(path: &str, atoms: &Atoms, scaled: bool) -> Result<()> {
        let yaml = write_yaml_string(atoms, scaled)?;
        fs::write(path, yaml.as_bytes()).map_err(|_| {
            FastAtomsError::input(format!("cannot open or write '{}'", path))
        })
    }
}

pub use cif::*;
pub use extxyz::*;
pub use formats::*;
pub use parameters::*;
pub use vasp::*;
pub use yaml_input::*;
