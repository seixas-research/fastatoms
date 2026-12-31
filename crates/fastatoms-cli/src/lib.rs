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
use fastatoms_core::phonon::make_phonons_from_simulation;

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
}
