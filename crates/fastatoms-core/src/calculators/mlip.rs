use std::env;
use std::fs;
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::calculators::calculator::{Calculator, CalculatorState};
use crate::calculators::registry::register_calculator;
use crate::calculators::results::Property;
use crate::core::atoms::Atoms;
use crate::core::elements::symbol_from_number;
use crate::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
use crate::core::vec3::Mat3;
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;
use crate::io::yaml_input::parse_yaml_string;
use crate::util::process::{environment_value, ProcessOptions, Subprocess};
use crate::util::text::canonical_key;

const REQUEST_MAGIC: &[u8; 4] = b"FAMR";
const REPLY_MAGIC: &[u8; 4] = b"FAMS";
const HELLO_MAGIC: &[u8; 4] = b"FAMH";
const PROTOCOL_VERSION: i32 = 2;

fn value_to_json(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) => {
            if f.is_finite() {
                let mut buf = ryu::Buffer::new();
                buf.format(*f).to_string()
            } else {
                "null".to_string()
            }
        }
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()),
        Value::List(l) => {
            let parts: Vec<String> = l.iter().map(value_to_json).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Map(m) => {
            let parts: Vec<String> = m
                .iter()
                .map(|(k, v)| {
                    let ks = serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string());
                    format!("{}:{}", ks, value_to_json(v))
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelInfo {
    pub family: String,
    pub path: String,
    pub backend: String,
    pub device: String,
    pub dtype: String,
    pub version: String,
    pub cutoff: f64,
    pub species: Vec<i32>,
    pub provides_forces: bool,
    pub provides_stress: bool,
}

impl Default for ModelInfo {
    fn default() -> Self {
        Self {
            family: String::new(),
            path: String::new(),
            backend: String::new(),
            device: "cpu".to_string(),
            dtype: "float64".to_string(),
            version: String::new(),
            cutoff: 0.0,
            species: Vec::new(),
            provides_forces: false,
            provides_stress: false,
        }
    }
}

impl ModelInfo {
    pub fn supports(&self, atomic_number: i32) -> bool {
        if self.species.is_empty() {
            true
        } else {
            self.species.contains(&atomic_number)
        }
    }

    pub fn to_string(&self) -> String {
        let mut out = if self.family.is_empty() {
            "mlip".to_string()
        } else {
            self.family.clone()
        };
        if !self.path.is_empty() {
            out.push_str(&format!("('{}', backend={}", self.path, self.backend));
            if self.cutoff > 0.0 {
                out.push_str(&format!(", cutoff={} A", self.cutoff));
            }
            if !self.species.is_empty() {
                out.push_str(&format!(", {} species", self.species.len()));
            }
            out.push(')');
        }
        out
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Graph {
    pub natoms: usize,
    pub positions: Vec<f64>,
    pub numbers: Vec<i64>,
    pub cell: Mat3,
    pub pbc: [bool; 3],
    pub magmoms: crate::core::atoms::MagneticMoments,
    pub edge_index: Vec<i64>,
    pub unit_shifts: Vec<f64>,
    pub cutoff: f64,
}

impl Graph {
    pub fn nedges(&self) -> usize {
        self.edge_index.len() / 2
    }

    pub fn receivers(&self) -> &[i64] {
        &self.edge_index[..self.nedges()]
    }

    pub fn senders(&self) -> &[i64] {
        &self.edge_index[self.nedges()..]
    }
}

pub fn build_graph(atoms: &Atoms, cutoff: f64, with_edges: bool) -> Result<Graph> {
    if atoms.empty() {
        return Err(FastAtomsError::mlip("mlip: cannot evaluate an empty structure"));
    }
    if with_edges && !(cutoff > 0.0) {
        return Err(FastAtomsError::mlip(format!(
            "mlip: the model cutoff must be positive, got {}",
            cutoff
        )));
    }

    let mut graph = Graph {
        natoms: atoms.size(),
        positions: atoms.positions().to_vec(),
        numbers: atoms.numbers().iter().map(|&z| z as i64).collect(),
        cell: *atoms.cell().matrix(),
        pbc: atoms.pbc(),
        magmoms: atoms.magmoms().clone(),
        edge_index: Vec::new(),
        unit_shifts: Vec::new(),
        cutoff: if with_edges { cutoff } else { 0.0 },
    };

    if !with_edges {
        return Ok(graph);
    }

    let pairs = build_neighbor_list(
        atoms,
        &NeighborListOptions {
            cutoff,
            full: true,
            self_interaction: false,
            store_vectors: false,
            store_distances: false,
            ..NeighborListOptions::default()
        },
    )?;

    let nedges = pairs.size();
    graph.edge_index.resize(2 * nedges, 0);
    graph.unit_shifts.resize(3 * nedges, 0.0);
    for e in 0..nedges {
        graph.edge_index[e] = pairs.i[e] as i64;
        graph.edge_index[nedges + e] = pairs.j[e] as i64;
        graph.unit_shifts[3 * e] = pairs.shifts[3 * e] as f64;
        graph.unit_shifts[3 * e + 1] = pairs.shifts[3 * e + 1] as f64;
        graph.unit_shifts[3 * e + 2] = pairs.shifts[3 * e + 2] as f64;
    }
    Ok(graph)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Prediction {
    pub energy: f64,
    pub forces: Vec<f64>,
    pub stress: [f64; 6],
    pub magmoms: crate::core::atoms::MagneticMoments,
    pub has_forces: bool,
    pub has_stress: bool,
}

impl Default for Prediction {
    fn default() -> Self {
        Self {
            energy: 0.0,
            forces: Vec::new(),
            stress: [0.0; 6],
            magmoms: crate::core::atoms::MagneticMoments::None,
            has_forces: false,
            has_stress: false,
        }
    }
}

pub trait Backend: Send + Sync {
    fn info(&self) -> &ModelInfo;
    fn evaluate(
        &mut self,
        graph: &Graph,
        need_forces: bool,
        need_stress: bool,
    ) -> Result<Prediction>;
    fn needs_edges(&self) -> bool {
        true
    }
    fn unload(&mut self) {}
}

pub fn torch_available() -> bool {
    false
}

pub fn torch_version() -> String {
    String::new()
}

pub fn make_torch_backend(
    _family: &str,
    _model: &str,
    _parameters: &Value,
) -> Result<Arc<Mutex<dyn Backend>>> {
    Err(FastAtomsError::mlip(
        "mlip: this build has no LibTorch, so TorchScript models cannot be evaluated in process. Export or use the Python worker backend instead (backend='worker').",
    ))
}

fn conda_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let prefix = environment_value("CONDA_PREFIX", "");
    if !prefix.is_empty() {
        let path = PathBuf::from(prefix);
        if path.parent().and_then(|p| p.file_name()) == Some(std::ffi::OsStr::new("envs")) {
            if let Some(root) = path.parent().and_then(|p| p.parent()) {
                roots.push(root.to_path_buf());
            }
        } else {
            roots.push(path);
        }
    }
    let exe = environment_value("CONDA_EXE", "");
    if !exe.is_empty() {
        if let Some(root) = Path::new(&exe).parent().and_then(|p| p.parent()) {
            roots.push(root.to_path_buf());
        }
    }
    let home = environment_value("HOME", "");
    if !home.is_empty() {
        for name in [
            "miniconda3",
            "anaconda3",
            "miniforge3",
            "mambaforge",
            "micromamba",
            "conda",
            "opt/miniconda3",
            "opt/anaconda3",
        ] {
            roots.push(Path::new(&home).join(name));
        }
    }
    roots.push(PathBuf::from("/opt/conda"));
    roots.push(PathBuf::from("/usr/local/conda"));
    roots
}

fn first_existing(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|p| p.is_file()).cloned()
}

pub fn conda_python(environment: &str) -> PathBuf {
    if environment.is_empty() {
        return PathBuf::new();
    }
    let given = Path::new(environment);
    if given.is_absolute() || environment.contains('/') {
        if given.is_dir() {
            let candidates = [
                given.join("bin").join("python"),
                given.join("bin").join("python3"),
                given.join("python.exe"),
            ];
            if let Some(found) = first_existing(&candidates) {
                return found;
            }
        }
        if given.exists() {
            return given.to_path_buf();
        }
    }

    let mut candidates = Vec::new();
    for root in conda_roots() {
        candidates.push(root.join("envs").join(environment).join("bin").join("python"));
        candidates.push(root.join("envs").join(environment).join("bin").join("python3"));
        candidates.push(root.join("envs").join(environment).join("python.exe"));
    }
    first_existing(&candidates).unwrap_or_default()
}

pub fn worker_script_path() -> PathBuf {
    let configured = environment_value("FASTATOMS_MLIP_WORKER", "");
    if !configured.is_empty() {
        return PathBuf::from(configured);
    }
    let mut candidates = Vec::new();
    // 1. Installed conda / virtualenv share directory (matches conda/build.sh).
    for env_var in ["CONDA_PREFIX", "VIRTUAL_ENV"] {
        let prefix = environment_value(env_var, "");
        if !prefix.is_empty() {
            candidates.push(
                Path::new(&prefix)
                    .join("share")
                    .join("fastatoms")
                    .join("mlip")
                    .join("worker.py"),
            );
        }
    }
    // 2. Relative to the running executable (e.g. <prefix>/bin/fastatoms -> <prefix>/share/...).
    if let Ok(exe) = env::current_exe() {
        if let Some(prefix) = exe.parent().and_then(|p| p.parent()) {
            candidates.push(
                prefix
                    .join("share")
                    .join("fastatoms")
                    .join("mlip")
                    .join("worker.py"),
            );
        }
    }
    // 3. Development checkout paths.
    candidates.push(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("python")
            .join("fastatoms")
            .join("mlip")
            .join("worker.py"),
    );
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd.join("python").join("fastatoms").join("mlip").join("worker.py"));
    }
    first_existing(&candidates).unwrap_or_default()
}

struct WorkerBackend {
    process: Option<Subprocess>,
    info: ModelInfo,
}

impl WorkerBackend {
    fn new(family: &str, model: &str, parameters: &Value) -> Result<Self> {
        let mut info = ModelInfo {
            family: family.to_string(),
            path: model.to_string(),
            backend: "worker".to_string(),
            ..ModelInfo::default()
        };
        if let Some(v) = parameters.find("device").and_then(|x| x.as_string().ok()) {
            info.device = v.to_string();
        }
        if let Some(v) = parameters.find("dtype").and_then(|x| x.as_string().ok()) {
            info.dtype = v.to_string();
        }

        let interpreter = Self::find_interpreter(parameters)?;
        let script = Self::find_script(parameters)?;

        let mut args = vec![
            "-u".to_string(),
            script,
            "--family".to_string(),
            family.to_string(),
            "--model".to_string(),
            model.to_string(),
            "--device".to_string(),
            info.device.clone(),
            "--dtype".to_string(),
            info.dtype.clone(),
        ];
        if let Some(val) = parameters.find("model_options") {
            if let Ok(s) = val.as_string() {
                args.push("--options".to_string());
                args.push(s.to_string());
            } else if val.is_map() {
                args.push("--options".to_string());
                args.push(value_to_json(val));
            }
        }

        let mut options = ProcessOptions::default();
        options
            .environment
            .push(("PYTHONUNBUFFERED".to_string(), "1".to_string()));
        options
            .environment
            .push(("MPLBACKEND".to_string(), "Agg".to_string()));
        if let Some(threads) = parameters.find("threads").and_then(|x| x.as_int().ok()) {
            options
                .environment
                .push(("OMP_NUM_THREADS".to_string(), threads.to_string()));
        }

        let process = Subprocess::new(interpreter.clone(), &args, &options).map_err(|e| {
            FastAtomsError::mlip(format!(
                "mlip: could not start the worker interpreter '{}': {}",
                interpreter, e
            ))
        })?;

        let mut worker = Self {
            process: Some(process),
            info,
        };
        worker.handshake(&interpreter)?;
        Ok(worker)
    }

    fn diagnostics(&self) -> String {
        match &self.process {
            Some(p) => {
                let tail = p.error_tail(8192);
                if tail.is_empty() {
                    String::new()
                } else {
                    format!("\nThe worker said:\n{}", tail)
                }
            }
            None => String::new(),
        }
    }

    fn find_interpreter(parameters: &Value) -> Result<String> {
        if let Some(given) = parameters.find("python").and_then(|x| x.as_string().ok()) {
            let resolved = conda_python(given);
            if !resolved.as_os_str().is_empty() {
                return Ok(resolved.to_string_lossy().into_owned());
            }
            return Ok(given.to_string());
        }
        if let Some(env_name) = parameters.find("conda_env").and_then(|x| x.as_string().ok()) {
            let resolved = conda_python(env_name);
            if resolved.as_os_str().is_empty() {
                return Err(FastAtomsError::mlip(format!(
                    "mlip: could not find the conda environment '{}'. Create it, or point the calculator at an interpreter directly with python='/path/to/bin/python'.",
                    env_name
                )));
            }
            return Ok(resolved.to_string_lossy().into_owned());
        }
        Ok("python3".to_string())
    }

    fn find_script(parameters: &Value) -> Result<String> {
        if let Some(w) = parameters.find("worker").and_then(|x| x.as_string().ok()) {
            return Ok(w.to_string());
        }
        let found = worker_script_path();
        if found.as_os_str().is_empty() {
            return Err(FastAtomsError::mlip(
                "mlip: could not find the worker script. Set $FASTATOMS_MLIP_WORKER or pass worker='/path/to/fastatoms/mlip/worker.py'.",
            ));
        }
        Ok(found.to_string_lossy().into_owned())
    }

    fn handshake(&mut self, interpreter: &str) -> Result<()> {
        let mut magic = [0u8; 4];
        let mut ver_buf = [0u8; 4];
        let mut len_buf = [0u8; 4];
        let read_res = {
            let proc_ref = self.process.as_mut().unwrap();
            proc_ref
                .read_exact(&mut magic)
                .and_then(|_| proc_ref.read_exact(&mut ver_buf))
                .and_then(|_| proc_ref.read_exact(&mut len_buf))
        };
        if let Err(e) = read_res {
            return Err(FastAtomsError::mlip(format!(
                "mlip: the worker ({}) did not start correctly: {}{}",
                interpreter,
                e,
                self.diagnostics()
            )));
        }
        if &magic != HELLO_MAGIC {
            return Err(FastAtomsError::mlip(format!(
                "mlip: the worker sent an unexpected greeting{}",
                self.diagnostics()
            )));
        }
        let version = i32::from_le_bytes(ver_buf);
        if version != PROTOCOL_VERSION {
            return Err(FastAtomsError::mlip(format!(
                "mlip: the worker speaks protocol version {}, this build speaks {}",
                version, PROTOCOL_VERSION
            )));
        }
        let length = i32::from_le_bytes(len_buf).max(0) as usize;
        let mut payload = vec![0u8; length];
        if length > 0 {
            self.process
                .as_mut()
                .unwrap()
                .read_exact(&mut payload)
                .map_err(|e| FastAtomsError::mlip(e.to_string()))?;
        }
        let text = String::from_utf8_lossy(&payload);
        let description = parse_yaml_string(&text).map_err(|e| {
            FastAtomsError::mlip(format!(
                "mlip: the worker's description could not be read: {}",
                e
            ))
        })?;
        if let Some(err) = description.find("error").and_then(|x| x.as_string().ok()) {
            return Err(FastAtomsError::mlip(format!(
                "mlip: the worker could not load the model: {}{}",
                err,
                self.diagnostics()
            )));
        }
        if let Some(cutoff) = description.find("cutoff").and_then(|x| x.as_double().ok()) {
            self.info.cutoff = cutoff;
        }
        if let Some(ver) = description.find("version").and_then(|x| x.as_string().ok()) {
            self.info.version = ver.to_string();
        }
        if let Some(p) = description.find("path").and_then(|x| x.as_string().ok()) {
            self.info.path = p.to_string();
        }
        if let Some(pf) = description
            .find("provides_forces")
            .and_then(|x| x.as_bool().ok())
        {
            self.info.provides_forces = pf;
        }
        if let Some(ps) = description
            .find("provides_stress")
            .and_then(|x| x.as_bool().ok())
        {
            self.info.provides_stress = ps;
        }
        if let Some(list) = description.find("species").and_then(|x| x.as_list().ok()) {
            for entry in list {
                if let Ok(z) = entry.as_int() {
                    self.info.species.push(z as i32);
                }
            }
        }
        Ok(())
    }
}

impl Backend for WorkerBackend {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn needs_edges(&self) -> bool {
        false
    }

    fn unload(&mut self) {
        if let Some(mut p) = self.process.take() {
            p.close_input();
            p.terminate();
        }
    }

    fn evaluate(
        &mut self,
        graph: &Graph,
        need_forces: bool,
        need_stress: bool,
    ) -> Result<Prediction> {
        if !self.process.as_ref().is_some_and(|p| p.running()) {
            return Err(FastAtomsError::mlip(format!(
                "mlip: the worker process is no longer running{}",
                self.diagnostics()
            )));
        }

        let natoms = graph.natoms as i32;
        let mut request =
            Vec::with_capacity(17 + graph.positions.len() * 8 + graph.numbers.len() * 8 + 72);
        request.extend_from_slice(REQUEST_MAGIC);
        request.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
        request.extend_from_slice(&natoms.to_le_bytes());
        request.push(u8::from(need_forces));
        request.push(u8::from(need_stress));
        for axis in 0..3 {
            request.push(u8::from(graph.pbc[axis]));
        }
        for &v in &graph.positions {
            request.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &graph.numbers {
            request.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &graph.cell.m {
            request.extend_from_slice(&v.to_le_bytes());
        }
        // Protocol v2: append initial magnetic moments mode + payload
        match &graph.magmoms {
            crate::core::atoms::MagneticMoments::None => request.push(0u8),
            crate::core::atoms::MagneticMoments::Collinear(m) => {
                request.push(1u8);
                for &v in m {
                    request.extend_from_slice(&v.to_le_bytes());
                }
            }
            crate::core::atoms::MagneticMoments::NonCollinear(vecs) => {
                request.push(3u8);
                for v in vecs {
                    request.extend_from_slice(&v.x.to_le_bytes());
                    request.extend_from_slice(&v.y.to_le_bytes());
                    request.extend_from_slice(&v.z.to_le_bytes());
                }
            }
        }

        if let Err(e) = self.process.as_mut().unwrap().write_exact(&request) {
            return Err(FastAtomsError::mlip(format!(
                "mlip: sending the structure to the worker failed: {}{}",
                e,
                self.diagnostics()
            )));
        }

        let mut magic = [0u8; 4];
        let mut status_buf = [0u8; 4];
        {
            let proc_ref = self.process.as_mut().unwrap();
            if let Err(e) = proc_ref.read_exact(&mut magic) {
                return Err(FastAtomsError::mlip(format!(
                    "mlip: the worker did not answer: {}{}",
                    e,
                    self.diagnostics()
                )));
            }
            if let Err(e) = proc_ref.read_exact(&mut status_buf) {
                return Err(FastAtomsError::mlip(format!(
                    "mlip: the worker did not answer: {}{}",
                    e,
                    self.diagnostics()
                )));
            }
        }
        if &magic != REPLY_MAGIC {
            return Err(FastAtomsError::mlip(format!(
                "mlip: the worker sent a malformed reply{}",
                self.diagnostics()
            )));
        }
        let status = i32::from_le_bytes(status_buf);
        if status != 0 {
            let mut len_buf = [0u8; 4];
            let proc_ref = self.process.as_mut().unwrap();
            proc_ref
                .read_exact(&mut len_buf)
                .map_err(|e| FastAtomsError::mlip(e.to_string()))?;
            let length = i32::from_le_bytes(len_buf).max(0) as usize;
            let mut msg_bytes = vec![0u8; length];
            if length > 0 {
                proc_ref
                    .read_exact(&mut msg_bytes)
                    .map_err(|e| FastAtomsError::mlip(e.to_string()))?;
            }
            return Err(FastAtomsError::mlip(format!(
                "mlip: the model failed: {}",
                String::from_utf8_lossy(&msg_bytes)
            )));
        }

        let mut flags = [0u8; 3];
        let mut energy_buf = [0u8; 8];
        let proc_ref = self.process.as_mut().unwrap();
        proc_ref
            .read_exact(&mut flags)
            .map_err(|e| FastAtomsError::mlip(e.to_string()))?;
        proc_ref
            .read_exact(&mut energy_buf)
            .map_err(|e| FastAtomsError::mlip(e.to_string()))?;

        let mut prediction = Prediction {
            energy: f64::from_le_bytes(energy_buf),
            ..Prediction::default()
        };

        if flags[0] != 0 {
            let mut bytes = vec![0u8; 3 * graph.natoms * 8];
            proc_ref
                .read_exact(&mut bytes)
                .map_err(|e| FastAtomsError::mlip(e.to_string()))?;
            prediction.forces = bytes
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            prediction.has_forces = true;
        }
        if flags[1] != 0 {
            let mut bytes = [0u8; 48];
            proc_ref
                .read_exact(&mut bytes)
                .map_err(|e| FastAtomsError::mlip(e.to_string()))?;
            for (k, chunk) in bytes.chunks_exact(8).enumerate() {
                prediction.stress[k] = f64::from_le_bytes(chunk.try_into().unwrap());
            }
            prediction.has_stress = true;
        }
        if flags[2] == 1 {
            let mut bytes = vec![0u8; graph.natoms * 8];
            proc_ref
                .read_exact(&mut bytes)
                .map_err(|e| FastAtomsError::mlip(e.to_string()))?;
            let vals: Vec<f64> = bytes
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            prediction.magmoms = crate::core::atoms::MagneticMoments::Collinear(vals);
        } else if flags[2] == 3 {
            let mut bytes = vec![0u8; 3 * graph.natoms * 8];
            proc_ref
                .read_exact(&mut bytes)
                .map_err(|e| FastAtomsError::mlip(e.to_string()))?;
            let vals: Vec<crate::core::vec3::Vec3> = bytes
                .chunks_exact(24)
                .map(|c| {
                    crate::core::vec3::Vec3::new(
                        f64::from_le_bytes(c[0..8].try_into().unwrap()),
                        f64::from_le_bytes(c[8..16].try_into().unwrap()),
                        f64::from_le_bytes(c[16..24].try_into().unwrap()),
                    )
                })
                .collect();
            prediction.magmoms = crate::core::atoms::MagneticMoments::NonCollinear(vals);
        }

        Ok(prediction)
    }
}

pub fn make_worker_backend(
    family: &str,
    model: &str,
    parameters: &Value,
) -> Result<Arc<Mutex<dyn Backend>>> {
    Ok(Arc::new(Mutex::new(WorkerBackend::new(
        family, model, parameters,
    )?)))
}

pub fn make_backend(
    family: &str,
    model: &str,
    parameters: &Value,
) -> Result<Arc<Mutex<dyn Backend>>> {
    let mut choice = "auto".to_string();
    if let Some(req) = parameters.find("backend").and_then(|x| x.as_string().ok()) {
        choice = canonical_key(req);
    }

    let looks_compiled = model.ends_with(".pt")
        || model.ends_with(".pt2")
        || model.ends_with(".ts")
        || model.ends_with(".torchscript");

    match choice.as_str() {
        "torchscript" | "torch" | "libtorch" => {
            if !torch_available() {
                return Err(FastAtomsError::mlip(
                    "mlip: backend 'torchscript' was requested but FastAtoms was built without LibTorch. Use backend='worker'.",
                ));
            }
            make_torch_backend(family, model, parameters)
        }
        "worker" | "python" | "subprocess" => make_worker_backend(family, model, parameters),
        "auto" => {
            if looks_compiled && torch_available() {
                make_torch_backend(family, model, parameters)
            } else {
                make_worker_backend(family, model, parameters)
            }
        }
        _ => Err(FastAtomsError::mlip(format!(
            "mlip: unknown backend '{}'; expected 'auto', 'torchscript' or 'worker'",
            choice
        ))),
    }
}

pub fn default_environment_for(family: &str) -> String {
    if family == "mace" {
        environment_value("FASTATOMS_MACE_ENV", "mace_env")
    } else {
        environment_value("FASTATOMS_MLIP_ENV", "mlip_env")
    }
}

fn resolve_mace_model(requested: &str) -> String {
    if Path::new(requested).exists() {
        return requested.to_string();
    }
    let home = environment_value("HOME", "");
    if home.is_empty() {
        return requested.to_string();
    }
    let cache = Path::new(&home).join(".cache").join("mace");
    if !cache.is_dir() {
        return requested.to_string();
    }
    let wanted: String = requested
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if wanted.is_empty() {
        return requested.to_string();
    }
    if let Ok(entries) = fs::read_dir(&cache) {
        for entry in entries.flatten() {
            if !entry.path().is_file() {
                continue;
            }
            if let Some(fname) = entry.file_name().to_str() {
                let candidate: String = fname
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric())
                    .map(|c| c.to_ascii_lowercase())
                    .collect();
                if candidate.contains(&wanted) {
                    return entry.path().to_string_lossy().into_owned();
                }
            }
        }
    }
    requested.to_string()
}

pub struct MLIPCalculator {
    state: CalculatorState,
    family: String,
    backend: Option<Arc<Mutex<dyn Backend>>>,
}

impl Default for MLIPCalculator {
    fn default() -> Self {
        Self::new(Value::empty_map()).expect("empty map is valid")
    }
}

impl MLIPCalculator {
    pub fn new(parameters: Value) -> Result<Self> {
        Self::with_family("mlip", parameters)
    }

    pub fn with_family(family: &str, parameters: Value) -> Result<Self> {
        Ok(Self {
            state: CalculatorState::new(parameters)?,
            family: family.to_string(),
            backend: None,
        })
    }

    pub fn family(&self) -> &str {
        &self.family
    }

    pub fn loaded(&self) -> bool {
        self.backend.is_some()
    }

    pub fn unload(&mut self) {
        self.backend = None;
        self.state.reset();
    }

    pub fn set_backend(&mut self, backend: Option<Arc<Mutex<dyn Backend>>>) {
        self.backend = backend;
        self.state.reset();
    }

    fn default_conda_env(&self) -> String {
        match self.family.as_str() {
            "mace" | "mattersim" | "chgnet" | "nequip" | "allegro" => {
                default_environment_for(&self.family)
            }
            _ => String::new(),
        }
    }

    fn default_model(&self) -> &'static str {
        match self.family.as_str() {
            "mace" => "small",
            "mattersim" => "MatterSim-v1.0.0-1M.pth",
            "chgnet" => "chgnet",
            _ => "",
        }
    }

    fn resolve_model(&self, requested: &str) -> String {
        if self.family == "mace" {
            resolve_mace_model(requested)
        } else {
            requested.to_string()
        }
    }

    pub fn load(&mut self) -> Result<()> {
        if self.backend.is_some() {
            return Ok(());
        }
        let requested = if let Some(s) = self.parameter("model").as_string().ok() {
            s.to_string()
        } else if let Some(s) = self.parameter("path").as_string().ok() {
            s.to_string()
        } else {
            self.default_model().to_string()
        };
        if requested.is_empty() {
            return Err(self.fail(
                "no model was given; set the 'model' parameter to a TorchScript archive, a checkpoint, or a name this family recognises",
            ));
        }

        let mut settings = if self.parameters().is_map() {
            self.parameters().clone()
        } else {
            Value::empty_map()
        };
        if !settings.contains("conda_env") && !settings.contains("python") {
            let env = self.default_conda_env();
            if !env.is_empty() {
                settings.insert("conda_env".to_string(), Value::String(env))?;
            }
        }
        let resolved = self.resolve_model(&requested);
        self.backend = Some(make_backend(&self.family, &resolved, &settings)?);
        Ok(())
    }

    pub fn model(&mut self) -> Result<ModelInfo> {
        self.load()?;
        let guard = self
            .backend
            .as_ref()
            .unwrap()
            .lock()
            .map_err(|_| FastAtomsError::runtime("mlip backend mutex poisoned"))?;
        Ok(guard.info().clone())
    }

    pub fn cutoff(&mut self) -> Result<f64> {
        if let Ok(explicit) = self.parameter("cutoff").as_double() {
            if !(explicit > 0.0) {
                return Err(self.fail("cutoff must be positive"));
            }
            return Ok(explicit);
        }
        let info = self.model()?;
        let skin = self
            .parameter("skin")
            .value_or_f64(0.0)
            .unwrap_or(0.0)
            .max(0.0);
        if !(info.cutoff > 0.0) {
            return Err(self.fail(
                "the model did not report a cutoff; set the 'cutoff' parameter explicitly",
            ));
        }
        Ok(info.cutoff + skin)
    }

    pub fn graph(&mut self, atoms: &Atoms) -> Result<Graph> {
        self.load()?;
        let with_edges = {
            let guard = self
                .backend
                .as_ref()
                .unwrap()
                .lock()
                .map_err(|_| FastAtomsError::runtime("mlip backend mutex poisoned"))?;
            guard.needs_edges()
        };
        let rc = if with_edges { self.cutoff()? } else { 0.0 };
        build_graph(atoms, rc, with_edges)
    }
}

impl Calculator for MLIPCalculator {
    fn name(&self) -> &str {
        &self.family
    }

    fn implemented_properties(&self) -> Vec<Property> {
        vec![
            Property::Energy,
            Property::FreeEnergy,
            Property::Forces,
            Property::Stress,
        ]
    }

    fn state(&self) -> &CalculatorState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut CalculatorState {
        &mut self.state
    }

    fn to_string(&self) -> String {
        if let Some(backend) = &self.backend {
            if let Ok(guard) = backend.lock() {
                let info = guard.info();
                let mut out = format!(
                    "{}('{}', backend={}, device={}",
                    self.family, info.path, info.backend, info.device
                );
                if info.cutoff > 0.0 {
                    out.push_str(&format!(", cutoff={}", info.cutoff));
                }
                out.push(')');
                return out;
            }
        }
        if let Ok(m) = self.parameter("model").as_string() {
            format!("{}('{}')", self.family, m)
        } else {
            format!("{}(not loaded)", self.family)
        }
    }

    fn compute(&mut self, atoms: &Atoms, _properties: &[Property]) -> Result<()> {
        self.load()?;
        let info = self.model()?;

        if !info.species.is_empty() {
            let mut unknown = Vec::new();
            for &z in atoms.numbers() {
                if !info.supports(z) && !unknown.contains(&z) {
                    unknown.push(z);
                }
            }
            if !unknown.is_empty() {
                let syms: Vec<String> = unknown
                    .iter()
                    .map(|&z| symbol_from_number(z).unwrap_or("X").to_string())
                    .collect();
                return Err(self.fail(&format!(
                    "the model does not cover {}; it was trained on {} elements",
                    syms.join(", "),
                    info.species.len()
                )));
            }
        }

        let want_forces = true;
        let periodic = atoms.cell().any_pbc() && atoms.cell().is_invertible();
        let want_stress = periodic;
        let g = self.graph(atoms)?;

        let prediction = {
            let backend_arc = self.backend.as_ref().unwrap().clone();
            let mut guard = backend_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("mlip backend mutex poisoned"))?;
            guard.evaluate(&g, want_forces, want_stress)?
        };

        self.state.results.clear();
        self.state.results.energy = Some(prediction.energy);
        self.state.results.free_energy = Some(prediction.energy);
        if prediction.has_forces {
            if prediction.forces.len() != 3 * atoms.size() {
                return Err(self.fail(&format!(
                    "the model returned {} force vectors for {} atoms",
                    prediction.forces.len() / 3,
                    atoms.size()
                )));
            }
            self.state.results.forces = prediction.forces;
        }
        if prediction.has_stress && periodic {
            self.state.results.stress = Some(prediction.stress);
        }
        if !prediction.magmoms.is_none() {
            self.state.results.magmoms = prediction.magmoms;
        }

        let mut extra = Value::empty_map();
        extra.insert("model".to_string(), Value::String(info.path))?;
        extra.insert("backend".to_string(), Value::String(info.backend))?;
        extra.insert("family".to_string(), Value::String(info.family))?;
        extra.insert("cutoff".to_string(), Value::Float(g.cutoff))?;
        extra.insert("edges".to_string(), Value::Int(g.nedges() as i64))?;
        if !info.version.is_empty() {
            extra.insert("version".to_string(), Value::String(info.version))?;
        }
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

macro_rules! mlip_family_wrapper {
    ($struct_name:ident, $family:expr) => {
        pub struct $struct_name(MLIPCalculator);

        impl Default for $struct_name {
            fn default() -> Self {
                Self::new(Value::empty_map()).expect("empty map is valid")
            }
        }

        impl $struct_name {
            pub fn new(parameters: Value) -> Result<Self> {
                Ok(Self(MLIPCalculator::with_family($family, parameters)?))
            }
        }

        impl Deref for $struct_name {
            type Target = MLIPCalculator;
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }

        impl DerefMut for $struct_name {
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.0
            }
        }

        impl Calculator for $struct_name {
            fn name(&self) -> &str {
                self.0.name()
            }
            fn implemented_properties(&self) -> Vec<Property> {
                self.0.implemented_properties()
            }
            fn state(&self) -> &CalculatorState {
                self.0.state()
            }
            fn state_mut(&mut self) -> &mut CalculatorState {
                self.0.state_mut()
            }
            fn to_string(&self) -> String {
                self.0.to_string()
            }
            fn compute(&mut self, atoms: &Atoms, properties: &[Property]) -> Result<()> {
                self.0.compute(atoms, properties)
            }
            fn as_any(&self) -> Option<&dyn std::any::Any> {
                Some(self)
            }
            fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
                Some(self)
            }
        }
    };
}

mlip_family_wrapper!(MACECalculator, "mace");
mlip_family_wrapper!(MatterSimCalculator, "mattersim");
mlip_family_wrapper!(CHGNetCalculator, "chgnet");

pub struct NequIPCalculator(MLIPCalculator);

impl Default for NequIPCalculator {
    fn default() -> Self {
        Self::new(Value::empty_map(), false).expect("empty map is valid")
    }
}

impl NequIPCalculator {
    pub fn new(parameters: Value, allegro: bool) -> Result<Self> {
        let family = if allegro { "allegro" } else { "nequip" };
        Ok(Self(MLIPCalculator::with_family(family, parameters)?))
    }
}

impl Deref for NequIPCalculator {
    type Target = MLIPCalculator;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for NequIPCalculator {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Calculator for NequIPCalculator {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn implemented_properties(&self) -> Vec<Property> {
        self.0.implemented_properties()
    }
    fn state(&self) -> &CalculatorState {
        self.0.state()
    }
    fn state_mut(&mut self) -> &mut CalculatorState {
        self.0.state_mut()
    }
    fn to_string(&self) -> String {
        self.0.to_string()
    }
    fn compute(&mut self, atoms: &Atoms, properties: &[Property]) -> Result<()> {
        self.0.compute(atoms, properties)
    }
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

pub fn register_mlip_calculators() -> Result<()> {
    register_calculator(
        "mace",
        Arc::new(|p| Ok(Arc::new(Mutex::new(MACECalculator::new(p.clone())?)))),
    )?;
    register_calculator(
        "mattersim",
        Arc::new(|p| Ok(Arc::new(Mutex::new(MatterSimCalculator::new(p.clone())?)))),
    )?;
    register_calculator(
        "chgnet",
        Arc::new(|p| Ok(Arc::new(Mutex::new(CHGNetCalculator::new(p.clone())?)))),
    )?;
    register_calculator(
        "nequip",
        Arc::new(|p| Ok(Arc::new(Mutex::new(NequIPCalculator::new(p.clone(), false)?)))),
    )?;
    register_calculator(
        "allegro",
        Arc::new(|p| Ok(Arc::new(Mutex::new(NequIPCalculator::new(p.clone(), true)?)))),
    )?;
    register_calculator(
        "mlip",
        Arc::new(|p| Ok(Arc::new(Mutex::new(MLIPCalculator::new(p.clone())?)))),
    )?;
    Ok(())
}
