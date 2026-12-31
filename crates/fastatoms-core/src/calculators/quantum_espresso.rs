use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use once_cell::sync::Lazy;

use crate::calculators::calculator::{Calculator, CalculatorState};
use crate::calculators::file_io_calculator::{abs_path_string, FileIOBackend};
use crate::calculators::results::{matrix_to_voigt, Property, Results};
use crate::core::atoms::Atoms;
use crate::core::elements::{atomic_mass, number_from_symbol};
use crate::core::units;
use crate::core::vec3::Mat3;
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;
use crate::util::process::{environment_value, ProcessResult};
use crate::util::text::{
    find_last_line, format_real, lowercase, read_text_file, scan_numbers, split_lines, tail, trim,
    uppercase, write_text_file,
};

static RESERVED_KEYS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    [
        "directory",
        "command",
        "log_file",
        "timeout",
        "environment",
        "pseudopotentials",
        "pseudo_dir",
        "kpts",
        "kpts_shift",
        "input_file",
        "output_file",
        "crystal_coordinates",
        "control",
        "system",
        "electrons",
        "ions",
        "cell",
        "execution",
        "use_cache",
        "job_name",
    ]
    .into_iter()
    .collect()
});

static KEYWORD_NAMELISTS: Lazy<HashMap<&'static str, &'static str>> = Lazy::new(|| {
    let mut map = HashMap::new();
    let groups: &[(&str, &[&str])] = &[
        (
            "control",
            &[
                "calculation",
                "title",
                "verbosity",
                "restart_mode",
                "wf_collect",
                "nstep",
                "iprint",
                "tstress",
                "tprnfor",
                "dt",
                "outdir",
                "wfcdir",
                "prefix",
                "lkpoint_dir",
                "max_seconds",
                "etot_conv_thr",
                "forc_conv_thr",
                "disk_io",
                "pseudo_dir",
                "tefield",
                "dipfield",
                "lelfield",
                "nberrycyc",
                "lorbm",
                "lberry",
                "gdir",
                "nppstr",
            ],
        ),
        (
            "system",
            &[
                "ibrav",
                "nat",
                "ntyp",
                "nbnd",
                "tot_charge",
                "tot_magnetization",
                "starting_magnetization",
                "ecutwfc",
                "ecutrho",
                "ecutfock",
                "nosym",
                "noinv",
                "no_t_rev",
                "force_symmorphic",
                "occupations",
                "degauss",
                "smearing",
                "nspin",
                "noncolin",
                "input_dft",
                "exx_fraction",
                "screening_parameter",
                "exxdiv_treatment",
                "nqx1",
                "nqx2",
                "nqx3",
                "lda_plus_u",
                "lda_plus_u_kind",
                "u_projection_type",
                "edir",
                "emaxpos",
                "eopreg",
                "eamp",
                "lspinorb",
                "assume_isolated",
                "esm_bc",
                "vdw_corr",
                "london",
                "london_s6",
                "london_rcut",
                "xdm",
                "space_group",
            ],
        ),
        (
            "electrons",
            &[
                "electron_maxstep",
                "scf_must_converge",
                "conv_thr",
                "adaptive_thr",
                "conv_thr_init",
                "conv_thr_multi",
                "mixing_mode",
                "mixing_beta",
                "mixing_ndim",
                "mixing_fixed_ns",
                "diagonalization",
                "diago_thr_init",
                "diago_cg_maxiter",
                "diago_david_ndim",
                "diago_full_acc",
                "startingpot",
                "startingwfc",
                "tqr",
            ],
        ),
        (
            "ions",
            &[
                "ion_dynamics",
                "ion_positions",
                "pot_extrapolation",
                "wfc_extrapolation",
                "remove_rigid_rot",
                "ion_temperature",
                "tempw",
                "tolp",
                "delta_t",
                "nraise",
                "refold_pos",
                "upscale",
                "bfgs_ndim",
                "trust_radius_max",
                "trust_radius_min",
                "trust_radius_ini",
                "w_1",
                "w_2",
            ],
        ),
        (
            "cell",
            &[
                "cell_dynamics",
                "press",
                "wmass",
                "cell_factor",
                "press_conv_thr",
                "cell_dofree",
            ],
        ),
    ];
    for &(namelist, keys) in groups {
        for &key in keys {
            map.insert(key, namelist);
        }
    }
    map
});

fn namelist_value(value: &Value) -> String {
    match value {
        Value::Bool(b) => if *b { ".true." } else { ".false." }.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) => format_real(*f, 12),
        Value::String(s) => format!("'{}'", s),
        _ => value.to_string(),
    }
}

fn format_coordinate(v: f64) -> String {
    format!("{:18.10}", v)
}

type Namelists = BTreeMap<&'static str, Vec<(String, Value)>>;

fn set_key(namelists: &mut Namelists, group: &'static str, key: String, value: Value) {
    let entries = namelists.entry(group).or_default();
    if let Some(pair) = entries.iter_mut().find(|(k, _)| k == &key) {
        pair.1 = value;
    } else {
        entries.push((key, value));
    }
}

#[derive(Clone, Debug)]
pub struct QuantumEspressoCalculator {
    state: CalculatorState,
    last_process: ProcessResult,
}

impl Default for QuantumEspressoCalculator {
    fn default() -> Self {
        Self::new(Value::empty_map()).expect("empty map is valid")
    }
}

impl QuantumEspressoCalculator {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            state: CalculatorState::new(parameters)?,
            last_process: ProcessResult::default(),
        })
    }

    pub fn namelist_for(keyword: &str) -> &'static str {
        KEYWORD_NAMELISTS
            .get(lowercase(keyword).as_str())
            .copied()
            .unwrap_or("system")
    }

    fn input_file_name(&self) -> String {
        self.parameter("input_file")
            .value_or_str("pw.in")
            .unwrap_or_else(|_| "pw.in".to_string())
    }

    fn output_file_name(&self) -> String {
        self.parameter("output_file")
            .value_or_str("pw.out")
            .unwrap_or_else(|_| "pw.out".to_string())
    }

    pub fn input_string(&self, atoms: &Atoms, properties: &[Property]) -> Result<String> {
        if !atoms.cell().is_invertible() {
            return Err(self.fail(
                "pw.x needs a full 3x3 cell; give the structure a cell before running",
            ));
        }

        let mut species: Vec<String> = Vec::new();
        for i in 0..atoms.size() {
            let symbol = atoms.symbol(i)?;
            if !species.contains(&symbol) {
                species.push(symbol);
            }
        }

        let pseudos = self.parameter("pseudopotentials");
        if pseudos.is_null() {
            return Err(self.fail(
                "no pseudopotentials given; set the 'pseudopotentials' parameter, e.g. {Si: Si.pbe-n-kjpaw_psl.1.0.0.UPF}",
            ));
        }
        if !pseudos.is_map() {
            return Err(self.fail(
                "the 'pseudopotentials' parameter must be a mapping of element to UPF file name",
            ));
        }
        for symbol in &species {
            if pseudos.find(symbol).is_none() {
                return Err(self.fail(&format!(
                    "no pseudopotential given for {}; add it to the 'pseudopotentials' mapping",
                    symbol
                )));
            }
        }

        let mut namelists = Namelists::new();
        set_key(
            &mut namelists,
            "control",
            "calculation".to_string(),
            Value::String("scf".to_string()),
        );
        set_key(
            &mut namelists,
            "control",
            "outdir".to_string(),
            Value::String("./out".to_string()),
        );
        set_key(
            &mut namelists,
            "control",
            "prefix".to_string(),
            Value::String("pwscf".to_string()),
        );

        let pseudo_dir = {
            let p = self.parameter("pseudo_dir");
            if p.is_null() {
                environment_value("ESPRESSO_PSEUDO", "")
            } else {
                p.as_string()?.to_string()
            }
        };
        if !pseudo_dir.is_empty() {
            set_key(
                &mut namelists,
                "control",
                "pseudo_dir".to_string(),
                Value::String(pseudo_dir),
            );
        }

        let wants = |prop: Property| properties.contains(&prop);
        set_key(
            &mut namelists,
            "control",
            "tprnfor".to_string(),
            Value::Bool(wants(Property::Forces)),
        );
        set_key(
            &mut namelists,
            "control",
            "tstress".to_string(),
            Value::Bool(wants(Property::Stress)),
        );

        set_key(&mut namelists, "system", "ibrav".to_string(), Value::Int(0));
        set_key(
            &mut namelists,
            "system",
            "nat".to_string(),
            Value::Int(atoms.size() as i64),
        );
        set_key(
            &mut namelists,
            "system",
            "ntyp".to_string(),
            Value::Int(species.len() as i64),
        );

        // Automatically emit spin/magnetic settings from atoms.magmoms() when present.
        if atoms.has_magmoms() {
            match atoms.magmoms() {
                crate::core::atoms::MagneticMoments::Collinear(m) => {
                    set_key(&mut namelists, "system", "nspin".to_string(), Value::Int(2));
                    for (si, sym) in species.iter().enumerate() {
                        let mut sum = 0.0;
                        let mut cnt = 0usize;
                        for (i, &val) in m.iter().enumerate() {
                            if atoms.symbol(i).ok().as_deref() == Some(sym.as_str()) {
                                sum += val;
                                cnt += 1;
                            }
                        }
                        if cnt > 0 && sum.abs() > 1e-8 {
                            let avg = (sum / (cnt as f64)).clamp(-1.0, 1.0);
                            set_key(
                                &mut namelists,
                                "system",
                                format!("starting_magnetization({})", si + 1),
                                Value::Float(avg),
                            );
                        }
                    }
                }
                crate::core::atoms::MagneticMoments::NonCollinear(vecs) => {
                    set_key(
                        &mut namelists,
                        "system",
                        "noncolin".to_string(),
                        Value::Bool(true),
                    );
                    for (si, sym) in species.iter().enumerate() {
                        let mut sum = crate::core::vec3::Vec3::default();
                        let mut cnt = 0usize;
                        for (i, &v) in vecs.iter().enumerate() {
                            if atoms.symbol(i).ok().as_deref() == Some(sym.as_str()) {
                                sum += v;
                                cnt += 1;
                            }
                        }
                        if cnt > 0 && sum.norm() > 1e-8 {
                            let avg = sum / (cnt as f64);
                            let mag = avg.norm();
                            let angle1 = (avg.z / mag).clamp(-1.0, 1.0).acos().to_degrees();
                            let angle2 = avg.y.atan2(avg.x).to_degrees();
                            set_key(
                                &mut namelists,
                                "system",
                                format!("starting_magnetization({})", si + 1),
                                Value::Float(mag.clamp(0.0, 1.0)),
                            );
                            set_key(
                                &mut namelists,
                                "system",
                                format!("angle1({})", si + 1),
                                Value::Float(angle1),
                            );
                            set_key(
                                &mut namelists,
                                "system",
                                format!("angle2({})", si + 1),
                                Value::Float(angle2),
                            );
                        }
                    }
                }
                crate::core::atoms::MagneticMoments::None => {}
            }
        }

        for (key, value) in self.parameters().as_map()? {
            if RESERVED_KEYS.contains(key.as_str()) {
                continue;
            }
            set_key(
                &mut namelists,
                Self::namelist_for(key),
                lowercase(key),
                value.clone(),
            );
        }

        for group in ["control", "system", "electrons", "ions", "cell"] {
            let block = self.parameter(group);
            if block.is_null() {
                continue;
            }
            let map = block
                .as_map()
                .map_err(|_| self.fail(&format!("the '{}' parameter must be a mapping", group)))?;
            for (key, value) in map {
                set_key(&mut namelists, group, lowercase(key), value.clone());
            }
        }

        let mut out = String::new();
        for group in ["control", "system", "electrons", "ions", "cell"] {
            let entries = namelists.get(group);
            if entries.is_none_or(|e| e.is_empty()) {
                if group == "electrons" {
                    out.push_str("&ELECTRONS\n/\n");
                }
                continue;
            }
            out.push_str(&format!("&{}\n", uppercase(group)));
            for (key, value) in entries.unwrap() {
                out.push_str(&format!("   {:<20} = {}\n", key, namelist_value(value)));
            }
            out.push_str("/\n");
        }

        out.push_str("\nATOMIC_SPECIES\n");
        for symbol in &species {
            let mass = atomic_mass(number_from_symbol(symbol)?)?;
            let upf = pseudos.at_key(symbol)?.as_string()?;
            out.push_str(&format!(
                " {:<4} {} {}\n",
                symbol,
                format_real(mass, 8),
                upf
            ));
        }

        out.push_str("\nCELL_PARAMETERS angstrom\n");
        for row in 0..3 {
            let v = atoms.cell().matrix().row(row);
            out.push_str(&format!(
                " {}{}{}\n",
                format_coordinate(v.x),
                format_coordinate(v.y),
                format_coordinate(v.z)
            ));
        }

        let crystal = self.parameter("crystal_coordinates").value_or_bool(true)?;
        out.push_str(&format!(
            "\nATOMIC_POSITIONS {}\n",
            if crystal { "crystal" } else { "angstrom" }
        ));
        let coords = if crystal {
            atoms.scaled_positions(false)?
        } else {
            atoms.positions().to_vec()
        };
        let has_constraints = atoms.has_constraints();
        let free_flags = if has_constraints {
            crate::calculators::vasp::free_axis_flags(atoms)
        } else {
            Vec::new()
        };
        for i in 0..atoms.size() {
            out.push_str(&format!(
                " {:<4} {}{}{}",
                atoms.symbol(i)?,
                format_coordinate(coords[3 * i]),
                format_coordinate(coords[3 * i + 1]),
                format_coordinate(coords[3 * i + 2])
            ));
            if has_constraints {
                let f = free_flags[i];
                if !f[0] || !f[1] || !f[2] {
                    out.push_str(&format!(
                        "  {} {} {}",
                        if f[0] { 1 } else { 0 },
                        if f[1] { 1 } else { 0 },
                        if f[2] { 1 } else { 0 }
                    ));
                }
            }
            out.push('\n');
        }

        let kpts = self.parameter("kpts");
        if kpts.is_null()
            || kpts
                .as_string()
                .map(|s| lowercase(s) == "gamma")
                .unwrap_or(false)
        {
            out.push_str("\nK_POINTS gamma\n");
        } else {
            let mut grid = [1i64, 1, 1];
            if kpts.is_number() {
                let n = kpts.as_int()?;
                grid = [n, n, n];
            } else if kpts.is_list() && kpts.size() == 3 {
                for k in 0..3 {
                    grid[k] = kpts.at(k)?.as_int()?;
                }
            } else {
                return Err(self.fail(
                    "'kpts' must be 'gamma', a single integer, or a list of three integers",
                ));
            }
            let mut shift = [0i64, 0, 0];
            let shift_val = self.parameter("kpts_shift");
            if !shift_val.is_null() {
                if !shift_val.is_list() || shift_val.size() != 3 {
                    return Err(self.fail("'kpts_shift' must be a list of three values"));
                }
                for k in 0..3 {
                    shift[k] = if shift_val.at(k)?.as_int()? != 0 {
                        1
                    } else {
                        0
                    };
                }
            }
            out.push_str(&format!(
                "\nK_POINTS automatic\n {} {} {} {} {} {}\n",
                grid[0], grid[1], grid[2], shift[0], shift[1], shift[2]
            ));
        }

        Ok(out)
    }

    pub fn parse_output_text(text: &str) -> Result<Results> {
        let lines = split_lines(text);
        let mut results = Results::default();
        let mut extra = Value::empty_map();

        for raw in lines.iter().rev() {
            let line = trim(raw);
            if line.starts_with('!') && line.contains("total energy") {
                let values = scan_numbers(line);
                if let Some(&v) = values.last() {
                    let e = v * units::Rydberg;
                    results.free_energy = Some(e);
                    results.energy = Some(e);
                }
                break;
            }
        }

        if let Some(smearing) = find_last_line(&lines, "smearing contrib. (-TS)") {
            let values = scan_numbers(&lines[smearing]);
            if let Some(&v) = values.last() {
                extra.insert(
                    "smearing_contribution".to_string(),
                    Value::Float(v * units::Rydberg),
                )?;
            }
        }
        if let Some(internal) = find_last_line(&lines, "internal energy E=F+TS") {
            let values = scan_numbers(&lines[internal]);
            if let Some(&v) = values.last() {
                extra.insert(
                    "internal_energy".to_string(),
                    Value::Float(v * units::Rydberg),
                )?;
            }
        }

        if let Some(force_header) = find_last_line(&lines, "Forces acting on atoms") {
            let scale = units::Rydberg / units::Bohr;
            for line in &lines[force_header + 1..] {
                if !line.contains("force =") {
                    if !results.forces.is_empty() {
                        break;
                    }
                    continue;
                }
                if !line.contains("atom") {
                    continue;
                }
                let values = scan_numbers(line);
                if values.len() < 5 {
                    continue;
                }
                let n = values.len();
                results.forces.push(values[n - 3] * scale);
                results.forces.push(values[n - 2] * scale);
                results.forces.push(values[n - 1] * scale);
            }
        }

        if let Some(stress_header) = find_last_line(&lines, "total   stress") {
            if stress_header + 3 < lines.len() {
                let mut tensor = Mat3::default();
                let mut complete = true;
                for row in 0..3 {
                    let values = scan_numbers(&lines[stress_header + 1 + row]);
                    if values.len() < 3 {
                        complete = false;
                        break;
                    }
                    for col in 0..3 {
                        tensor[(row, col)] = values[col];
                    }
                }
                if complete {
                    let scale = -units::Rydberg / (units::Bohr * units::Bohr * units::Bohr);
                    for v in &mut tensor.m {
                        *v *= scale;
                    }
                    results.stress = Some(matrix_to_voigt(&tensor));
                }
            }
        }

        if let Some(fermi) = find_last_line(&lines, "the Fermi energy is") {
            let values = scan_numbers(&lines[fermi]);
            if let Some(&v) = values.last() {
                extra.insert("fermi_energy".to_string(), Value::Float(v))?;
            }
        }
        if let Some(magnetization) = find_last_line(&lines, "total magnetization") {
            let values = scan_numbers(&lines[magnetization]);
            if let Some(&v) = values.last() {
                results.magmom = Some(v);
            }
        }
        // Parse final per-atom magnetic moments (`atom:  1  charge: ... magn: ...`)
        if let Some(last_block) = find_last_line(&lines, "Magnetic moment per site") {
            let mut col_m = Vec::new();
            let mut nc_m = Vec::new();
            for line in lines.iter().skip(last_block + 1) {
                let t = line.trim();
                if t.is_empty() {
                    if !col_m.is_empty() || !nc_m.is_empty() {
                        break;
                    }
                    continue;
                }
                if !t.starts_with("atom:") {
                    if !col_m.is_empty() || !nc_m.is_empty() {
                        break;
                    }
                    continue;
                }
                if let Some(pos) = t.find("magn:") {
                    let tail = &t[pos + 5..];
                    let nums = scan_numbers(tail);
                    if nums.len() >= 3 && tail.contains('(') {
                        nc_m.push(crate::core::vec3::Vec3::new(nums[0], nums[1], nums[2]));
                    } else if let Some(&m) = nums.first() {
                        col_m.push(m);
                    }
                }
            }
            if !nc_m.is_empty() {
                results.magmoms = crate::core::atoms::MagneticMoments::NonCollinear(nc_m);
            } else if !col_m.is_empty() {
                results.magmoms = crate::core::atoms::MagneticMoments::Collinear(col_m);
            }
        }
        let converged = find_last_line(&lines, "convergence has been achieved");
        extra.insert("converged".to_string(), Value::Bool(converged.is_some()))?;
        if let Some(idx) = converged {
            let values = scan_numbers(&lines[idx]);
            if let Some(&v) = values.first() {
                extra.insert("scf_iterations".to_string(), Value::Int(v as i64))?;
            }
        }
        extra.insert(
            "job_done".to_string(),
            Value::Bool(find_last_line(&lines, "JOB DONE").is_some()),
        )?;
        results.extra = extra;
        Ok(results)
    }

    /// Streaming `quick-xml` parser for Quantum ESPRESSO `data-file-schema.xml` (Hartree/Bohr -> eV/Å).
    pub fn parse_xml_schema(xml: &str) -> Result<Results> {
        use quick_xml::events::Event;
        use quick_xml::{Reader, XmlVersion};

        let mut reader = Reader::from_str(xml);
        reader.config_mut().trim_text(true);

        let mut results = Results::default();
        let mut extra = Value::empty_map();
        let mut in_output = false;
        let mut current_tag = String::new();
        let mut buf = Vec::new();

        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(e)) => {
                    let name = e.name().as_ref().to_string();
                    if name == "output" {
                        in_output = true;
                    } else if in_output {
                        current_tag = name;
                    }
                }
                Ok(Event::Text(t)) if in_output && !current_tag.is_empty() => {
                    let txt = t.xml_content(XmlVersion::Implicit1_0);
                    {
                        match current_tag.as_str() {
                            "etot" => {
                                if let Ok(v) = txt.trim().parse::<f64>() {
                                    let e = v * units::Hartree;
                                    results.energy = Some(e);
                                    results.free_energy = Some(e);
                                }
                            }
                            "fermi_energy" => {
                                if let Ok(v) = txt.trim().parse::<f64>() {
                                    extra.insert(
                                        "fermi_energy".to_string(),
                                        Value::Float(v * units::Hartree),
                                    )?;
                                }
                            }
                            "total_magnetization" => {
                                if let Ok(v) = txt.trim().parse::<f64>() {
                                    results.magmom = Some(v);
                                }
                            }
                            "forces" => {
                                let vals = scan_numbers(&txt);
                                if vals.len() >= 3 && vals.len() % 3 == 0 {
                                    let scale = units::Hartree / units::Bohr;
                                    results.forces = vals.into_iter().map(|v| v * scale).collect();
                                }
                            }
                            "stress" => {
                                let vals = scan_numbers(&txt);
                                if vals.len() == 9 {
                                    let scale =
                                        -units::Hartree / (units::Bohr * units::Bohr * units::Bohr);
                                    let mut tensor = Mat3::default();
                                    for r in 0..3 {
                                        for c in 0..3 {
                                            tensor[(r, c)] = vals[3 * r + c] * scale;
                                        }
                                    }
                                    results.stress = Some(matrix_to_voigt(&tensor));
                                }
                            }
                            "convergence_achieved" => {
                                extra.insert(
                                    "converged".to_string(),
                                    Value::Bool(lowercase(txt.trim()) == "true"),
                                )?;
                            }
                            _ => {}
                        }
                    }
                }
                Ok(Event::End(e)) => {
                    if e.name().as_ref() == "output" {
                        in_output = false;
                    }
                    current_tag.clear();
                }
                Ok(Event::Eof) => break,
                Err(e) => {
                    return Err(FastAtomsError::calculator(format!(
                        "QE data-file-schema.xml parse error: {}",
                        e
                    )));
                }
                _ => {}
            }
            buf.clear();
        }
        results.extra = extra;
        Ok(results)
    }

    /// Parse a crystal structure (`CELL_PARAMETERS` + `ATOMIC_POSITIONS`) from
    /// a Quantum ESPRESSO `pw.in` / `.pwi` input file.
    pub fn parse_structure_input(text: &str) -> Result<Atoms> {
        let lines = split_lines(text);
        let mut cell = crate::core::cell::Cell::default();
        let mut numbers = Vec::new();
        let mut coords = Vec::new();
        let mut pos_units = "angstrom".to_string();

        let mut i = 0;
        while i < lines.len() {
            let trimmed = trim(&lines[i]);
            let lower = lowercase(trimmed);
            if lower.starts_with("cell_parameters") {
                let unit = if lower.contains("bohr") {
                    units::Bohr
                } else {
                    1.0
                };
                if i + 3 >= lines.len() {
                    return Err(FastAtomsError::input("qe: truncated CELL_PARAMETERS block"));
                }
                let mut m = Mat3::default();
                for row in 0..3 {
                    let vals = scan_numbers(&lines[i + 1 + row]);
                    if vals.len() < 3 {
                        return Err(FastAtomsError::input("qe: invalid CELL_PARAMETERS row"));
                    }
                    m[(row, 0)] = vals[0] * unit;
                    m[(row, 1)] = vals[1] * unit;
                    m[(row, 2)] = vals[2] * unit;
                }
                cell.set_matrix(m);
                cell.set_pbc([true, true, true]);
                i += 4;
                continue;
            } else if lower.starts_with("atomic_positions") {
                pos_units = if lower.contains("crystal") {
                    "crystal".to_string()
                } else if lower.contains("bohr") {
                    "bohr".to_string()
                } else {
                    "angstrom".to_string()
                };
                i += 1;
                while i < lines.len() {
                    let row = trim(&lines[i]);
                    if row.is_empty()
                        || row.starts_with('&')
                        || row.starts_with('!')
                        || row.starts_with('#')
                        || lowercase(row).starts_with("k_points")
                        || lowercase(row).starts_with("cell_parameters")
                        || lowercase(row).starts_with("atomic_species")
                    {
                        break;
                    }
                    let toks: Vec<&str> = row.split_whitespace().collect();
                    if toks.len() < 4 {
                        break;
                    }
                    let z = number_from_symbol(toks[0])?;
                    let x: f64 = toks[1].parse().map_err(|_| {
                        FastAtomsError::input(format!("qe: invalid x coordinate '{}'", toks[1]))
                    })?;
                    let y: f64 = toks[2].parse().map_err(|_| {
                        FastAtomsError::input(format!("qe: invalid y coordinate '{}'", toks[2]))
                    })?;
                    let zc: f64 = toks[3].parse().map_err(|_| {
                        FastAtomsError::input(format!("qe: invalid z coordinate '{}'", toks[3]))
                    })?;
                    numbers.push(z);
                    coords.extend_from_slice(&[x, y, zc]);
                    i += 1;
                }
                continue;
            }
            i += 1;
        }

        if numbers.is_empty() {
            return Err(FastAtomsError::input("qe: no ATOMIC_POSITIONS found"));
        }
        if pos_units == "bohr" {
            for v in &mut coords {
                *v *= units::Bohr;
            }
        }
        let mut atoms = Atoms::new(numbers, coords.clone(), cell)?;
        if pos_units == "crystal" {
            atoms.set_scaled_positions(&coords)?;
        }
        Ok(atoms)
    }
}

impl Calculator for QuantumEspressoCalculator {
    fn name(&self) -> &str {
        "espresso"
    }

    fn implemented_properties(&self) -> Vec<Property> {
        vec![
            Property::Energy,
            Property::FreeEnergy,
            Property::Forces,
            Property::Stress,
            Property::Magmom,
        ]
    }

    fn state(&self) -> &CalculatorState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut CalculatorState {
        &mut self.state
    }

    fn to_string(&self) -> String {
        self.file_io_to_string()
    }

    fn compute(&mut self, atoms: &Atoms, properties: &[Property]) -> Result<()> {
        self.compute_file_io(atoms, properties)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn clone_for_directory(
        &self,
        subdir: Option<&Path>,
    ) -> Result<Option<Box<dyn Calculator>>> {
        let mut params = self.parameters().clone();
        if let Some(dir) = subdir {
            params.insert("directory".to_string(), Value::String(dir.display().to_string()))?;
        }
        Ok(Some(Box::new(QuantumEspressoCalculator::new(params)?)))
    }
}

impl FileIOBackend for QuantumEspressoCalculator {
    fn default_command(&self) -> &str {
        "pw.x -in pw.in > pw.out"
    }

    fn command(&self) -> String {
        let configured = self
            .parameter("command")
            .value_or_str("")
            .unwrap_or_default();
        if !configured.is_empty() {
            return configured;
        }
        let default = format!("pw.x -in {} > {}", self.input_file_name(), self.output_file_name());
        crate::util::process::first_environment_value(&self.command_environment_names(), &default)
    }

    fn command_environment_names(&self) -> Vec<String> {
        vec![
            "FASTATOMS_ESPRESSO_COMMAND".to_string(),
            "ASE_ESPRESSO_COMMAND".to_string(),
            "ESPRESSO_COMMAND".to_string(),
        ]
    }

    fn last_process(&self) -> &ProcessResult {
        &self.last_process
    }

    fn set_last_process(&mut self, result: ProcessResult) {
        self.last_process = result;
    }

    fn write_input(
        &mut self,
        directory: &Path,
        atoms: &Atoms,
        properties: &[Property],
    ) -> Result<()> {
        write_text_file(
            &directory.join(self.input_file_name()),
            &self.input_string(atoms, properties)?,
        )
    }

    fn parse_output(&mut self, directory: &Path) -> Result<()> {
        let out_name = self.output_file_name();
        let output = directory.join(&out_name);
        let prefix = self
            .parameter("prefix")
            .value_or_str("pwscf")
            .unwrap_or_else(|_| "pwscf".to_string());
        let xml_path = directory
            .join(format!("{}.save", prefix))
            .join("data-file-schema.xml");

        let parsed = if xml_path.is_file() {
            let xml_text = read_text_file(&xml_path)?;
            let xml_res = Self::parse_xml_schema(&xml_text)?;
            if xml_res.energy.is_some() {
                xml_res
            } else if output.is_file() {
                Self::parse_output_text(&read_text_file(&output)?)?
            } else {
                xml_res
            }
        } else if output.is_file() {
            let text = read_text_file(&output)?;
            let res = Self::parse_output_text(&text)?;
            if res.energy.is_none() {
                let mut msg = format!("no total energy in '{}'", abs_path_string(&output));
                let lines = split_lines(&text);
                if find_last_line(&lines, "%%%%%%%%%%%%").is_some() {
                    msg.push_str("\n--- pw.x reported ---\n");
                    msg.push_str(&tail(&text, 15));
                }
                return Err(self.fail(&msg));
            }
            res
        } else {
            return Err(FastAtomsError::calculator(format!(
                "{}: neither '{}' nor '{}' found in '{}'",
                self.name(),
                out_name,
                xml_path.display(),
                abs_path_string(directory)
            )));
        };

        if parsed.energy.is_none() {
            return Err(self.fail(&format!(
                "no total energy in '{}' or '{}'",
                abs_path_string(&output),
                abs_path_string(&xml_path)
            )));
        }
        self.state.results = parsed;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cell::Cell;
    use crate::core::constraints::FixAtoms;
    use approx::assert_abs_diff_eq;
    use std::sync::Arc;

    #[test]
    fn qe_writes_if_pos_and_parses_xml_schema() {
        let mut atoms = Atoms::from_symbols(
            &["Si".into(), "Si".into()],
            vec![0.0, 0.0, 0.0, 1.3575, 1.3575, 1.3575],
            Cell::cubic(5.43),
        )
        .unwrap();
        atoms.set_constraints(vec![Arc::new(FixAtoms::new(vec![0]))]).unwrap();

        let mut params = Value::empty_map();
        let mut pseudos = Value::empty_map();
        pseudos
            .insert("Si".to_string(), Value::String("Si.UPF".to_string()))
            .unwrap();
        params.insert("pseudopotentials".to_string(), pseudos).unwrap();
        let calc = QuantumEspressoCalculator::new(params).unwrap();
        let input = calc.input_string(&atoms, &[Property::Energy, Property::Forces]).unwrap();
        assert!(input.contains("0 0 0"));

        let parsed_in = QuantumEspressoCalculator::parse_structure_input(&input).unwrap();
        assert_eq!(parsed_in.size(), 2);
        assert_eq!(parsed_in.formula(), "Si2");
        assert_abs_diff_eq!(parsed_in.position(1).x, 1.3575, epsilon = 1e-6);

        let xml = r#"
<espresso>
  <output>
    <convergence_info>
      <scf_conv><convergence_achieved>true</convergence_achieved></scf_conv>
    </convergence_info>
    <total_energy><etot>-10.0</etot></total_energy>
    <band_structure>
      <fermi_energy>0.25</fermi_energy>
    </band_structure>
    <magnetization><total_magnetization>1.5</total_magnetization></magnetization>
    <forces>0.1 0.2 0.3 -0.1 -0.2 -0.3</forces>
    <stress>0.01 0.0 0.0 0.0 0.02 0.0 0.0 0.0 0.03</stress>
  </output>
</espresso>
"#;
        let res = QuantumEspressoCalculator::parse_xml_schema(xml).unwrap();
        assert_abs_diff_eq!(res.energy.unwrap(), -10.0 * units::Hartree, epsilon = 1e-10);
        assert_abs_diff_eq!(
            res.extra.find("fermi_energy").unwrap().as_double().unwrap(),
            0.25 * units::Hartree,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(res.magmom.unwrap(), 1.5, epsilon = 1e-12);
        assert_eq!(res.forces.len(), 6);
        assert!(res.stress.is_some());
        assert!(res.extra.find("converged").unwrap().as_bool().unwrap());
    }
}
