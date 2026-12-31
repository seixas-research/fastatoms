//! Shared CLI execution engine for `fastatoms` (and legacy compatibility shims).

use std::collections::HashMap;
use std::path::Path;

use fastatoms_core::calculators::execution::SlurmConfig;
use fastatoms_core::calculators::registry::make_calculator_from_spec;
use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
use fastatoms_core::error::{FastAtomsError, Result};
use fastatoms_core::io::extxyz::ExtxyzOptions;
use fastatoms_core::io::formats::{read, read_frames, write, write_frames};
use fastatoms_core::io::viz_export::write_structure_vtu;
use fastatoms_core::io::parameters::{
    CalculatorParameters, SimulationParameters, Task, Value,
};
use fastatoms_core::io::schema::{StageSchema, WorkflowSchema};
use fastatoms_core::io::yaml_input::{read_yaml_file, simulation_from_value};
use fastatoms_core::md::make_dynamics_from_simulation;
use fastatoms_core::neb::{
    closest_approach, idpp_interpolate, make_autoneb, make_band, wants_autoneb, IDPPOptions, NEB,
};
use fastatoms_core::optimize::registry::make_optimizer_from_spec;
use fastatoms_core::phonon::{
    build_mode_animation, compute_mode_vectors, make_phonons_from_simulation,
    read_force_constants, read_force_constants_binary, to_phononwebsite_json, write_axsf,
    write_mode_extxyz, write_molden, write_vsim_ascii, Phonons,
};

pub fn cli_version() -> &'static str {
    fastatoms_core::version()
}

/// Format a floating-point number in C printf scientific notation (e.g. `0.000e+00`, `-7.506e-03`).
pub fn format_sci(value: f64, prec: usize) -> String {
    if !value.is_finite() {
        return format!("{}", value);
    }
    let sci = match prec {
        0 => format!("{:.0e}", value),
        1 => format!("{:.1e}", value),
        2 => format!("{:.2e}", value),
        3 => format!("{:.3e}", value),
        4 => format!("{:.4e}", value),
        6 => format!("{:.6e}", value),
        _ => format!("{:.*}e", prec, value),
    };
    if let Some((mantissa, exp)) = sci.split_once('e') {
        let exp_val: i32 = exp.parse().unwrap_or(0);
        if exp_val >= 0 {
            format!("{}e+{:02}", mantissa, exp_val)
        } else {
            format!("{}e-{:02}", mantissa, -exp_val)
        }
    } else {
        sci
    }
}

pub fn cmd_info(path: &str, frame: isize, cutoff: f64) -> Result<()> {
    let atoms = read(path, frame)?;
    println!("file        : {}", path);
    println!("formula     : {}", atoms.formula());
    println!("atoms       : {}", atoms.size());
    if atoms.cell().is_invertible() {
        let l = atoms.cell().lengths();
        let a = atoms.cell().angles();
        println!(
            "cell        : a={:.4} b={:.4} c={:.4}  alpha={:.2} beta={:.2} gamma={:.2}",
            l.x, l.y, l.z, a.x, a.y, a.z
        );
        let vol = atoms.volume();
        let per_atom = if atoms.size() > 0 {
            vol / atoms.size() as f64
        } else {
            0.0
        };
        println!("volume      : {:.4} A^3 ({:.4} A^3/atom)", vol, per_atom);
    }
    println!("pbc         : {:?}", atoms.pbc());
    if atoms.has_constraints() {
        println!("constraints : {}", atoms.constraints().len());
    }
    if cutoff > 0.0 {
        let nl = build_neighbor_list(
            &atoms,
            &NeighborListOptions {
                cutoff,
                ..Default::default()
            },
        )?;
        let cn = nl.coordination_numbers();
        let mean = if cn.is_empty() {
            0.0
        } else {
            cn.iter().map(|&x| x as f64).sum::<f64>() / cn.len() as f64
        };
        println!(
            "neighbors   : {} pairs at rc={:.2} A (mean coordination {:.2})",
            nl.size(),
            cutoff,
            mean
        );
    }
    Ok(())
}

pub fn cmd_convert(input: &str, output: &str, frame: Option<isize>, all_frames: bool) -> Result<()> {
    if all_frames {
        let frames = read_frames(input)?;
        write_frames(output, &frames, ExtxyzOptions::default())?;
        println!("converted {} frames: {} -> {}", frames.len(), input, output);
    } else {
        let atoms = read(input, frame.unwrap_or(-1))?;
        write(output, &atoms, ExtxyzOptions::default())?;
        println!("converted {} atoms: {} -> {}", atoms.size(), input, output);
    }
    Ok(())
}

/// Strictly validate a YAML workflow deck using [`WorkflowSchema`] and runtime
/// deck parsing.
pub fn cmd_validate(input: &str, strict: bool) -> Result<()> {
    if strict {
        let schema = WorkflowSchema::from_yaml_file(Path::new(input))?;
        let stage_count = schema.stages.len();
        if stage_count > 0 {
            println!("valid deck  : {} (strict schema, {} stages)", input, stage_count);
            return Ok(());
        }
    }
    let deck = read_yaml_file(input)?;
    println!("valid deck  : {}", input);
    println!(
        "structure   : {} ({} atoms)",
        deck.atoms.formula(),
        deck.atoms.size()
    );
    println!("task        : {}", deck.simulation.task_name);
    if !deck.simulation.calculator.name.is_empty() {
        println!("calculator  : {}", deck.simulation.calculator.name);
    }
    Ok(())
}

fn run_single_simulation(atoms: &mut Atoms, sim: &SimulationParameters) -> Result<()> {
    if sim.calculator.name.is_empty() && atoms.calculator().is_none() {
        return Err(FastAtomsError::input(
            "run: no calculator configured in input deck",
        ));
    }
    let calc = if !sim.calculator.name.is_empty() {
        let c = make_calculator_from_spec(&sim.calculator)?;
        atoms.set_calculator(Some(c.clone()));
        c
    } else {
        atoms.calculator().unwrap().clone()
    };

    match sim.task {
        Task::SinglePoint => {
            let energy = atoms.get_potential_energy(false)?;
            println!("energy      : {:.10} eV", energy);
            if let Ok(forces) = atoms.get_forces() {
                let fmax = forces
                    .chunks_exact(3)
                    .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
                    .fold(0.0f64, f64::max);
                println!("fmax        : {:.6} eV/A", fmax);
            }
            if !sim.output.trajectory.is_empty() {
                write(&sim.output.trajectory, atoms, ExtxyzOptions::default())?;
            }
        }
        Task::Optimization => {
            let opt_arc = make_optimizer_from_spec(&sim.optimizer)?;
            let mut opt = opt_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("optimizer mutex poisoned"))?;
            let res = opt.run(atoms)?;
            println!(
                "optimized   : {} steps, E={:.10} eV, fmax={:.6} eV/A ({})",
                res.steps, res.energy, res.fmax, res.message
            );
            if !sim.output.trajectory.is_empty() {
                write(&sim.output.trajectory, atoms, ExtxyzOptions::default())?;
            }
        }
        Task::MolecularDynamics => {
            let mut dyn_obj = make_dynamics_from_simulation(sim)?;
            let res = dyn_obj.run(atoms, -1)?;
            println!(
                "md finished : {} steps, drift={:.3e} eV/atom ({})",
                res.steps,
                res.energy_drift_per_atom(atoms.size()),
                res.message
            );
        }
        Task::Phonon => {
            let mut ph = make_phonons_from_simulation(atoms, sim)?;
            // Reuse the single instantiated calculator (no double instantiation).
            ph.run(Some(calc))?;
            println!("phonons     : {}", ph.to_string_repr());
            if let Ok(fc) = ph.force_constants() {
                println!("asr max     : {:.3e}", fc.acoustic_sum_violation());
            }
        }
        Task::NEB => {
            if wants_autoneb(sim) {
                let mut autoneb = make_autoneb(atoms, sim)?;
                let res = autoneb.run(&sim.optimizer.algorithm, sim.optimizer.parameters.clone())?;
                println!(
                    "autoneb     : {} stages, {} steps, barrier={:.6} eV (converged={})",
                    res.stages, res.steps, res.profile.forward_barrier, res.converged
                );
                if !sim.output.trajectory.is_empty() {
                    write_frames(
                        &sim.output.trajectory,
                        autoneb.band().images(),
                        ExtxyzOptions::default(),
                    )?;
                }
            } else {
                let mut band = make_band(atoms, sim)?;
                let opt_arc = make_optimizer_from_spec(&sim.optimizer)?;
                let mut opt = opt_arc
                    .lock()
                    .map_err(|_| FastAtomsError::runtime("optimizer mutex poisoned"))?;
                let res = band.run(&mut *opt)?;
                println!(
                    "neb finished: {} steps, fmax={:.6} eV/A ({})",
                    res.steps, res.fmax, res.message
                );
                if !sim.output.trajectory.is_empty() {
                    write_frames(
                        &sim.output.trajectory,
                        band.images(),
                        ExtxyzOptions::default(),
                    )?;
                }
            }
        }
        other => {
            return Err(FastAtomsError::input(format!(
                "run: unsupported task '{:?}'",
                other
            )));
        }
    }
    Ok(())
}

fn stage_to_simulation(stage: &StageSchema, default_calc: &CalculatorParameters) -> Result<SimulationParameters> {
    let stage_yaml = serde_yaml::to_string(stage)
        .map_err(|e| FastAtomsError::input(format!("stage '{}': {}", stage.id, e)))?;
    let val = fastatoms_core::io::yaml_input::parse_yaml_string(&stage_yaml)?;
    let mut sim = simulation_from_value(&val)?;
    if sim.calculator.name.is_empty() && !default_calc.name.is_empty() {
        sim.calculator = default_calc.clone();
    }
    Ok(sim)
}

/// Execute either a single-stage YAML deck or a multi-stage `stages:` pipeline.
pub fn cmd_run(input: &str) -> Result<()> {
    let text = std::fs::read_to_string(input).map_err(|e| {
        FastAtomsError::input(format!("cannot read YAML '{}': {}", input, e))
    })?;

    // Check for declarative multi-stage `stages:` pipeline first.
    if let Ok(schema) = WorkflowSchema::from_yaml_str(&text) {
        if !schema.stages.is_empty() {
            let deck = read_yaml_file(input)?;
            let mut stage_outputs: HashMap<String, Atoms> = HashMap::new();
            let mut current = deck.atoms.clone();
            let default_calc = deck.simulation.calculator.clone();

            for stage in &schema.stages {
                let mut stage_atoms = match &stage.input_from {
                    Some(src) => stage_outputs.get(src).cloned().ok_or_else(|| {
                        FastAtomsError::input(format!(
                            "stage '{}': missing output from '{}'",
                            stage.id, src
                        ))
                    })?,
                    None => current.clone(),
                };
                println!("=== stage: {} ({}) ===", stage.id, stage.task);
                let sim = stage_to_simulation(stage, &default_calc)?;
                run_single_simulation(&mut stage_atoms, &sim)?;
                current = stage_atoms.clone();
                stage_outputs.insert(stage.id.clone(), stage_atoms);
            }
            return Ok(());
        }
    }

    let mut deck = read_yaml_file(input)?;
    run_single_simulation(&mut deck.atoms, &deck.simulation)
}

pub fn cmd_slurm(
    command: &str,
    output: &str,
    job_name: &str,
    partition: Option<String>,
    nodes: usize,
    ntasks_per_node: usize,
    walltime: &str,
) -> Result<()> {
    let cfg = SlurmConfig {
        job_name: job_name.to_string(),
        partition,
        nodes,
        ntasks_per_node,
        walltime: walltime.to_string(),
        ..SlurmConfig::default()
    };
    let script = cfg.render_script(command, job_name);
    std::fs::write(output, script).map_err(|e| {
        FastAtomsError::runtime(format!("cannot write Slurm script '{}': {}", output, e))
    })?;
    println!("wrote Slurm script to {}", output);
    Ok(())
}

pub fn cmd_interpolate(
    initial_path: &str,
    final_path: &str,
    output: &str,
    images: usize,
    idpp: bool,
    no_mic: bool,
    idpp_fmax: f64,
    idpp_steps: i32,
) -> Result<()> {
    let initial = read(initial_path, -1)?;
    let final_atoms = read(final_path, -1)?;
    let mic = !no_mic;
    let band = if idpp {
        let opts = IDPPOptions {
            fmax: idpp_fmax,
            max_steps: idpp_steps,
            minimum_image: mic,
            ..Default::default()
        };
        idpp_interpolate(&initial, &final_atoms, images, &opts)?
    } else {
        NEB::interpolate(&initial, &final_atoms, images.saturating_sub(2), mic)?
    };
    write_frames(output, &band, ExtxyzOptions::default())?;
    let closest = band
        .iter()
        .map(|f| closest_approach(f, mic))
        .fold(f64::INFINITY, f64::min);
    println!(
        "wrote {} images to {} (closest pair: {:.4} A)",
        band.len(),
        output,
        closest
    );
    Ok(())
}

/// Export a structure (including atomic numbers, magnetic moments, and optional
/// per-atom vector arrays) to a visualization format (`.vtu` for ParaView).
pub fn cmd_viz_structure(input: &str, output: &str, frame: isize) -> Result<()> {
    let atoms = read(input, frame)?;
    let out_path = Path::new(output);
    let ext = out_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "vtu" => {
            write_structure_vtu(out_path, &atoms, &[])?;
            println!(
                "exported structure ({} atoms) to ParaView VTU: {}",
                atoms.size(),
                output
            );
            Ok(())
        }
        _ => {
            write(output, &atoms, ExtxyzOptions::default())?;
            println!("exported structure ({} atoms) to {}", atoms.size(), output);
            Ok(())
        }
    }
}

/// Export phonon vibrational modes from a unit cell + saved FC2 file to
/// `.axsf` (XCrySDen), `.extxyz` (OVITO), `.molden` (Molden/Jmol), `.ascii`
/// (V_SIM), `.vtu` (ParaView), or `.json` (Phonon Website).
#[allow(clippy::too_many_arguments)]
pub fn cmd_viz_modes(
    structure: &str,
    fc2_path: &str,
    fc_supercell: [usize; 3],
    qpoint: [f64; 3],
    band: usize,
    repeat: [usize; 3],
    amplitude: f64,
    frames: usize,
    output: &str,
) -> Result<()> {
    let unit_cell = read(structure, -1)?;
    let fc_path = Path::new(fc2_path);
    let fc = if fc_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("fa_fc2"))
        .unwrap_or(false)
    {
        read_force_constants_binary(fc_path)?
    } else {
        read_force_constants(fc_path)?
    };

    let params = Value::Map(vec![(
        "supercell".to_string(),
        Value::List(vec![
            Value::Int(fc_supercell[0] as i64),
            Value::Int(fc_supercell[1] as i64),
            Value::Int(fc_supercell[2] as i64),
        ]),
    )]);
    let mut ph = Phonons::new(unit_cell, params)?;
    ph.set_force_constants(fc)?;

    let q = fastatoms_core::core::vec3::Vec3::new(qpoint[0], qpoint[1], qpoint[2]);
    let out_path = Path::new(output);
    let ext = out_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "axsf" => {
            let anim = build_mode_animation(&ph, q, band, repeat, amplitude, frames)?;
            write_axsf(out_path, &anim)?;
            println!(
                "exported mode {} ({:.3} THz, {} frames) to XCrySDen AXSF: {}",
                band, anim.vectors.frequency_thz, frames, output
            );
        }
        "extxyz" | "xyz" => {
            let anim = build_mode_animation(&ph, q, band, repeat, amplitude, frames)?;
            write_mode_extxyz(out_path, &anim)?;
            println!(
                "exported mode {} ({:.3} THz, {} frames) to OVITO extxyz: {}",
                band, anim.vectors.frequency_thz, frames, output
            );
        }
        "molden" => {
            write_molden(out_path, &ph, q)?;
            println!("exported modes at q={:?} to Molden: {}", qpoint, output);
        }
        "ascii" => {
            write_vsim_ascii(out_path, &ph, q)?;
            println!("exported modes at q={:?} to V_SIM ASCII: {}", qpoint, output);
        }
        "vtu" => {
            let mv = compute_mode_vectors(&ph, q, band, repeat, amplitude)?;
            let frame = mv.frame_at_phase(0.0)?;
            write_structure_vtu(out_path, &frame, &[("mode_vec", &mv.re_vectors)])?;
            println!(
                "exported mode {} ({:.3} THz) to ParaView VTU: {}",
                band, mv.frequency_thz, output
            );
        }
        "json" => {
            let payload = to_phononwebsite_json(&ph, &[q], None, structure)?;
            std::fs::write(out_path, payload).map_err(|e| {
                FastAtomsError::runtime(format!("cannot write '{}': {}", output, e))
            })?;
            println!(
                "exported modes at q={:?} to Phonon-Website JSON: {}",
                qpoint, output
            );
        }
        other => {
            return Err(FastAtomsError::input(format!(
                "viz modes: unsupported output extension '.{}' (use .axsf, .extxyz, .molden, .ascii, .vtu, or .json)",
                other
            )));
        }
    }
    Ok(())
}

#[allow(dead_code)]
fn _keep_value_import(_: Value) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("fa_cli_{}_{}", tag, std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn cli_validate_info_convert_slurm_and_interpolate_work() {
        let dir = temp_dir("basic");
        let deck_path = dir.join("ar.yaml");
        let extxyz_path = dir.join("ar.extxyz");
        let init_path = dir.join("init.extxyz");
        let final_path = dir.join("final.extxyz");
        let band_path = dir.join("band.extxyz");
        let slurm_path = dir.join("submit.sh");

        let yaml = r#"
structure:
  symbols: [Ar, Ar]
  positions:
    - [0.0, 0.0, 0.0]
    - [3.8, 0.0, 0.0]
  cell: 12.0
  pbc: [true, true, true]
simulation:
  task: single_point
  calculator:
    name: lennard_jones
    parameters:
      epsilon: 0.0103
      sigma: 3.40
      cutoff: 6.0
"#;
        fs::write(&deck_path, yaml).unwrap();
        cmd_validate(deck_path.to_str().unwrap(), true).unwrap();
        cmd_info(deck_path.to_str().unwrap(), -1, 5.0).unwrap();
        cmd_convert(
            deck_path.to_str().unwrap(),
            extxyz_path.to_str().unwrap(),
            None,
            false,
        )
        .unwrap();
        assert!(extxyz_path.is_file());

        // Single-point execution succeeds.
        cmd_run(deck_path.to_str().unwrap()).unwrap();

        // Slurm generation works.
        cmd_slurm(
            "mpirun -np 4 vasp_std",
            slurm_path.to_str().unwrap(),
            "test-job",
            Some("compute".into()),
            1,
            4,
            "01:00:00",
        )
        .unwrap();
        let script = fs::read_to_string(&slurm_path).unwrap();
        assert!(script.contains("#SBATCH --job-name=test-job"));
        assert!(script.contains("mpirun -np 4 vasp_std"));

        // Interpolate with IDPP works.
        let a = read(extxyz_path.to_str().unwrap(), -1).unwrap();
        let mut b = a.clone();
        b.set_position(1, fastatoms_core::core::vec3::Vec3::new(4.2, 0.0, 0.0));
        write(init_path.to_str().unwrap(), &a, ExtxyzOptions::default()).unwrap();
        write(final_path.to_str().unwrap(), &b, ExtxyzOptions::default()).unwrap();
        cmd_interpolate(
            init_path.to_str().unwrap(),
            final_path.to_str().unwrap(),
            band_path.to_str().unwrap(),
            5,
            true,
            false,
            0.1,
            50,
        )
        .unwrap();
        let frames = read_frames(band_path.to_str().unwrap()).unwrap();
        assert_eq!(frames.len(), 5);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_runs_multistage_relax_to_md_pipeline() {
        let dir = temp_dir("pipeline");
        let deck_path = dir.join("pipeline.yaml");
        let relaxed_out = dir.join("relaxed.extxyz");

        let yaml = format!(
            r#"
structure:
  symbols: [Ar, Ar]
  positions:
    - [0.0, 0.0, 0.0]
    - [4.5, 0.0, 0.0]
  cell: 12.0
  pbc: [true, true, true]
simulation:
  task: single_point
  calculator:
    name: lennard_jones
    parameters:
      epsilon: 0.0103
      sigma: 3.40
      cutoff: 6.0
stages:
  - id: relax
    task: optimize
    optimizer:
      algorithm: lbfgs
      fmax: 1.0e-4
      max_steps: 50
    output:
      trajectory: "{}"
  - id: dynamics
    task: md
    input_from: relax
    md:
      ensemble: nve
      timestep_fs: 2.0
      steps: 10
      temperature_k: 40.0
      seed: 1
"#,
            relaxed_out.display()
        );
        fs::write(&deck_path, yaml).unwrap();
        cmd_validate(deck_path.to_str().unwrap(), true).unwrap();
        cmd_run(deck_path.to_str().unwrap()).unwrap();

        let relaxed = read(relaxed_out.to_str().unwrap(), -1).unwrap();
        // Ar dimer LJ equilibrium distance is 2^(1/6) * 3.40 ≈ 3.816 Å.
        let dist = relaxed.distance(0, 1, true).unwrap();
        assert!(
            (dist - 3.816).abs() < 0.05,
            "expected relaxed Ar2 bond ~3.82 Å, got {} Å",
            dist
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_viz_structure_and_modes_export_correctly() {
        use fastatoms_core::core::cell::Cell;
        use fastatoms_core::phonon::write_force_constants_binary;

        let dir = temp_dir("viz");
        let uc_path = dir.join("ar.extxyz");
        let vtu_path = dir.join("ar.vtu");
        let fc2_path = dir.join("ar.fa_fc2");
        let axsf_path = dir.join("mode.axsf");
        let molden_path = dir.join("modes.molden");
        let mode_vtu_path = dir.join("mode.vtu");
        let json_path = dir.join("modes.json");

        let mut ar = Atoms::from_symbols(
            &["Ar".to_string()],
            vec![0.0, 0.0, 0.0],
            Cell::cubic(5.26),
        )
        .unwrap();
        ar.set_pbc([true, true, true]);
        ar.set_magmoms(fastatoms_core::core::atoms::MagneticMoments::Collinear(vec![1.5])).unwrap();
        write(uc_path.to_str().unwrap(), &ar, ExtxyzOptions::default()).unwrap();

        // Structure VTU export preserves magmoms.
        cmd_viz_structure(uc_path.to_str().unwrap(), vtu_path.to_str().unwrap(), -1).unwrap();
        let vtu_text = fs::read_to_string(&vtu_path).unwrap();
        assert!(vtu_text.contains("<VTKFile type=\"UnstructuredGrid\""));
        assert!(vtu_text.contains("Name=\"magmoms\""));

        // Compute harmonic FC2 with LennardJones and save binary .fa_fc2.
        let params = Value::Map(vec![(
            "supercell".to_string(),
            Value::List(vec![Value::Int(2), Value::Int(2), Value::Int(2)]),
        )]);
        let mut ph = Phonons::new(ar, params).unwrap();
        let calc_spec = CalculatorParameters {
            name: "lennard_jones".to_string(),
            parameters: Value::Map(vec![
                ("epsilon".to_string(), Value::Float(0.0103)),
                ("sigma".to_string(), Value::Float(3.40)),
                ("cutoff".to_string(), Value::Float(6.0)),
            ]),
            ..Default::default()
        };
        let calc = make_calculator_from_spec(&calc_spec).unwrap();
        ph.run(Some(calc)).unwrap();
        write_force_constants_binary(&fc2_path, ph.force_constants().unwrap()).unwrap();

        // Export modes via CLI to AXSF, Molden, VTU, and JSON.
        cmd_viz_modes(
            uc_path.to_str().unwrap(),
            fc2_path.to_str().unwrap(),
            [2, 2, 2],
            [0.5, 0.0, 0.0],
            0,
            [2, 1, 1],
            0.25,
            8,
            axsf_path.to_str().unwrap(),
        )
        .unwrap();
        assert!(fs::read_to_string(&axsf_path).unwrap().contains("ANIMSTEPS 8"));

        cmd_viz_modes(
            uc_path.to_str().unwrap(),
            fc2_path.to_str().unwrap(),
            [2, 2, 2],
            [0.0, 0.0, 0.0],
            0,
            [1, 1, 1],
            0.25,
            8,
            molden_path.to_str().unwrap(),
        )
        .unwrap();
        assert!(fs::read_to_string(&molden_path)
            .unwrap()
            .contains("[Molden Format]"));

        cmd_viz_modes(
            uc_path.to_str().unwrap(),
            fc2_path.to_str().unwrap(),
            [2, 2, 2],
            [0.5, 0.0, 0.0],
            0,
            [2, 1, 1],
            0.25,
            8,
            mode_vtu_path.to_str().unwrap(),
        )
        .unwrap();
        assert!(fs::read_to_string(&mode_vtu_path)
            .unwrap()
            .contains("Name=\"mode_vec\""));

        cmd_viz_modes(
            uc_path.to_str().unwrap(),
            fc2_path.to_str().unwrap(),
            [2, 2, 2],
            [0.5, 0.0, 0.0],
            0,
            [1, 1, 1],
            0.25,
            8,
            json_path.to_str().unwrap(),
        )
        .unwrap();
        assert!(fs::read_to_string(&json_path)
            .unwrap()
            .contains("\"eigenvalues\""));

        let _ = fs::remove_dir_all(&dir);
    }
}
