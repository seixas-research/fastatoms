use std::process;

use fastatoms_cli::format_sci;
use fastatoms_core::calculators::registry::make_calculator_from_spec;
use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
use fastatoms_core::core::vec3::Vec3;
use fastatoms_core::error::{FastAtomsError, Result};
use fastatoms_core::io::extxyz::ExtxyzOptions;
use fastatoms_core::io::formats::write_frames;
use fastatoms_core::io::parameters::{SimulationParameters, Task};
use fastatoms_core::io::yaml_input::read_yaml_file;
use fastatoms_core::md::make_dynamics_from_simulation;
use fastatoms_core::neb::{make_autoneb, make_band, wants_autoneb, BandProfile};
use fastatoms_core::optimize::registry::make_optimizer_from_spec;
use fastatoms_core::phonon::make_phonons_from_simulation;
use fastatoms_core::util::text::format_general;

fn is_calculator_error(err: &FastAtomsError) -> bool {
    matches!(
        err,
        FastAtomsError::CalculatorError(_)
            | FastAtomsError::PropertyNotImplementedError(_)
            | FastAtomsError::MLIPError(_)
    )
}

fn print_structure(atoms: &Atoms) {
    println!("structure   : {}", atoms.to_string());
    println!("formula     : {}", atoms.formula());
    println!("atoms       : {}", atoms.size());
    if atoms.cell().is_invertible() {
        let lengths = atoms.cell().lengths();
        let angles = atoms.cell().angles();
        println!(
            "cell        : a={:.4} b={:.4} c={:.4}  alpha={:.2} beta={:.2} gamma={:.2}",
            lengths.x, lengths.y, lengths.z, angles.x, angles.y, angles.z
        );
        let per_atom = if atoms.size() > 0 {
            atoms.volume() / (atoms.size() as f64)
        } else {
            0.0
        };
        println!(
            "volume      : {:.4} A^3  ({:.4} A^3 / atom)",
            atoms.volume(),
            per_atom
        );
    }
    if atoms.has_constraints() {
        let dof = atoms.constrained_degrees_of_freedom().unwrap_or(0);
        println!(
            "constraints : {}, removing {} degrees of freedom",
            atoms.constraints().len(),
            dof
        );
        for constraint in atoms.constraints() {
            println!("              {}", constraint.to_string());
        }
    }
    let com = atoms.center_of_mass();
    println!(
        "centre of mass: [{:.4}, {:.4}, {:.4}]",
        com.x, com.y, com.z
    );
    if atoms.has_momenta() {
        println!("temperature : {:.2} K", atoms.temperature(None));
    }
}

fn print_simulation(simulation: &SimulationParameters) {
    println!("\ntask        : {}", simulation.task_name);
    if !simulation.calculator.name.is_empty() {
        println!(
            "calculator  : {} {}",
            simulation.calculator.name,
            simulation.calculator.parameters.to_string()
        );
    }
    if simulation.task == Task::MolecularDynamics {
        println!(
            "md          : {}, {} steps of {:.3} fs at {:.1} K",
            simulation.md.ensemble,
            simulation.md.steps,
            simulation.md.timestep_fs,
            simulation.md.temperature_k
        );
    }
    if simulation.task == Task::Optimization {
        println!(
            "optimizer   : {}, fmax={:.4} eV/A, max {} steps",
            simulation.optimizer.algorithm,
            simulation.optimizer.fmax,
            simulation.optimizer.max_steps
        );
    }
    if simulation.task == Task::Phonon {
        let n = &simulation.phonon.supercell;
        let (n0, n1, n2) = if n.len() > 2 {
            (n[0], n[1], n[2])
        } else {
            (1.0, 1.0, 1.0)
        };
        println!(
            "phonons     : supercell {}x{}x{}, displacement {:.4} A, symmetry {}",
            format_general(n0, 6),
            format_general(n1, 6),
            format_general(n2, 6),
            simulation.phonon.displacement,
            if simulation.phonon.symmetry { "on" } else { "off" }
        );
    }
    if simulation.task == Task::NEB {
        let band = &simulation.neb;
        if band.band.is_empty() {
            let from = if !band.initial_structure.is_null() {
                "an inline structure"
            } else if band.initial.is_empty() {
                "structure:"
            } else {
                &band.initial
            };
            let to = if !band.final_structure.is_null() {
                "an inline structure"
            } else {
                &band.final_path
            };
            println!("neb         : {} images, {} to {}", band.images, from, to);
        } else {
            println!("neb         : the band in '{}'", band.band);
        }
        println!(
            "              k={} eV/A^2, tangent {}, climbing {}",
            format_general(band.spring_constant, 6),
            band.tangent,
            if band.climbing { "on" } else { "off" }
        );
        if band.automatic {
            println!(
                "              autoneb, growing to {} images (coarse fmax {})",
                band.max_images,
                format_general(band.coarse_fmax, 6)
            );
        }
        if !band.fixed_atoms.is_empty() {
            println!("              {} atoms held", band.fixed_atoms.len());
        }
    }
    if !simulation.output.trajectory.is_empty() {
        println!(
            "trajectory  : {} every {} steps",
            simulation.output.trajectory, simulation.output.interval
        );
    }
}

fn print_neighbors(atoms: &Atoms, cutoff: f64) -> Result<()> {
    let opts = NeighborListOptions {
        cutoff,
        ..NeighborListOptions::default()
    };
    let list = build_neighbor_list(atoms, &opts)?;
    let coordination = list.coordination_numbers();

    let mut mean = 0.0;
    let mut lowest = coordination.first().copied().unwrap_or(0);
    let mut highest = lowest;
    for &n in &coordination {
        mean += n as f64;
        lowest = lowest.min(n);
        highest = highest.max(n);
    }
    if !coordination.is_empty() {
        mean /= coordination.len() as f64;
    }

    let mut shortest = cutoff;
    for &d in &list.distances {
        shortest = shortest.min(d);
    }

    println!("\nneighbour list (cutoff {:.2} A)", cutoff);
    println!("pairs       : {}", list.size());
    println!(
        "coordination: mean {:.2}, range {}..{}",
        mean, lowest, highest
    );
    if !list.distances.is_empty() {
        println!("shortest    : {:.4} A", shortest);
    }
    Ok(())
}

fn run_optimization(atoms: &mut Atoms, simulation: &SimulationParameters) -> Result<()> {
    if simulation.task != Task::Optimization {
        return Ok(());
    }
    if simulation.calculator.name.is_empty() {
        println!("\nthe task is 'optimize' but no calculator is configured");
        return Ok(());
    }

    let calc = match make_calculator_from_spec(&simulation.calculator) {
        Ok(c) => c,
        Err(err) if is_calculator_error(&err) => {
            println!("\nskipping the relaxation: {}", err.message());
            return Ok(());
        }
        Err(err) => return Err(err),
    };
    atoms.set_calculator(Some(calc));

    let opt_arc = make_optimizer_from_spec(&simulation.optimizer)?;
    let mut optimizer = opt_arc
        .lock()
        .map_err(|_| FastAtomsError::runtime("optimizer mutex poisoned"))?;

    println!("\nrelaxation with {}", optimizer.to_string());
    println!(
        "{:>6} {:>16} {:>14} {:>14}",
        "step", "energy [eV]", "fmax [eV/A]", "dE [eV]"
    );
    optimizer.attach(Box::new(|step| {
        println!(
            "{:6} {:16.6} {:14.6} {:>14}",
            step.step,
            step.energy,
            step.fmax,
            format_sci(step.energy_change, 3)
        );
        true
    }));

    let result = optimizer.run(atoms)?;
    println!("\n{}", result.message);
    println!("force calls : {}", result.evaluations);
    if simulation.optimizer.relax_cell {
        let lengths = atoms.cell().lengths();
        println!(
            "final cell  : a={:.4} b={:.4} c={:.4}  ({:.3} A^3)",
            lengths.x,
            lengths.y,
            lengths.z,
            atoms.volume()
        );
    }
    Ok(())
}

fn run_dynamics(atoms: &mut Atoms, simulation: &SimulationParameters) -> Result<()> {
    if simulation.task != Task::MolecularDynamics {
        return Ok(());
    }
    if simulation.calculator.name.is_empty() {
        println!("\nthe task is 'md' but no calculator is configured");
        return Ok(());
    }

    let calc = match make_calculator_from_spec(&simulation.calculator) {
        Ok(c) => c,
        Err(err) if is_calculator_error(&err) => {
            println!("\nskipping the dynamics: {}", err.message());
            return Ok(());
        }
        Err(err) => return Err(err),
    };
    atoms.set_calculator(Some(calc));

    let mut dynamics = make_dynamics_from_simulation(simulation)?;
    println!("\n{}", dynamics.to_string_repr());
    println!(
        "{:>8} {:>12} {:>10} {:>16} {:>16}",
        "step", "time [fs]", "T [K]", "E_tot [eV]", "E_cons [eV]"
    );
    let report = ((simulation.md.steps as i32) / 10).max(1);
    dynamics.attach(
        Box::new(|_, step| {
            println!(
                "{:8} {:12.1} {:10.2} {:16.6} {:16.6}",
                step.step, step.time, step.temperature, step.total_energy, step.conserved_energy
            );
            true
        }),
        report,
    )?;

    let result = dynamics.run(atoms, -1)?;
    println!("\n{}", result.message);
    println!("force calls : {}", result.evaluations);
    println!(
        "drift       : {} eV/atom",
        format_sci(result.energy_drift_per_atom(atoms.size()), 3)
    );
    Ok(())
}

fn run_phonons(atoms: &mut Atoms, simulation: &SimulationParameters) -> Result<()> {
    if simulation.task != Task::Phonon {
        return Ok(());
    }
    if simulation.calculator.name.is_empty() {
        println!("\nthe task is 'phonon' but no calculator is configured");
        return Ok(());
    }

    let calc = match make_calculator_from_spec(&simulation.calculator) {
        Ok(c) => c,
        Err(err) if is_calculator_error(&err) => {
            println!("\nskipping the phonons: {}", err.message());
            return Ok(());
        }
        Err(err) => return Err(err),
    };
    atoms.set_calculator(Some(calc));

    let mut phonons = make_phonons_from_simulation(atoms, simulation)?;
    println!("\n{}", phonons.to_string_repr());
    println!(
        "displacements: {}, against {} without symmetry",
        phonons.calculation_count(),
        phonons.calculation_count_without_symmetry()
    );

    phonons.run(None)?;
    println!(
        "residual force: {} eV/A",
        format_sci(phonons.residual_force(), 3)
    );

    let path = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(0.5, 0.5, 0.0),
        Vec3::new(0.5, 0.5, 0.5),
    ];
    println!("\n{:<20} {}", "q", "frequencies [THz]");
    for q in &path {
        print!("[{:.2}, {:.2}, {:.2}]  ", q.x, q.y, q.z);
        for f in phonons.frequencies(q)? {
            print!(" {:9.4}", f);
        }
        println!();
    }
    Ok(())
}

fn print_profile(profile: &BandProfile) {
    println!(
        "\n{:>4} {:>12} {:>14} {:>12}",
        "image", "s [A]", "E-E0 [eV]", "fmax [eV/A]"
    );
    let e0 = profile.energies[0];
    let n = profile.energies.len();
    for k in 0..n {
        let interior = k > 0 && k + 1 < n;
        print!(
            "{:4} {:12.4} {:14.6}",
            k,
            profile.distances[k],
            profile.energies[k] - e0
        );
        if interior {
            print!(" {:>12}", format_sci(profile.image_fmax[k - 1], 3));
        } else {
            print!(" {:>12}", "fixed");
        }
        if k == profile.highest {
            println!("   <- highest");
        } else {
            println!();
        }
    }
    println!("\nforward barrier : {:.6} eV", profile.forward_barrier);
    println!("reverse barrier : {:.6} eV", profile.reverse_barrier);
    println!("reaction energy : {:.6} eV", profile.reaction_energy);
}

fn run_neb(atoms: &mut Atoms, simulation: &SimulationParameters) -> Result<()> {
    if simulation.task != Task::NEB {
        return Ok(());
    }
    if simulation.calculator.name.is_empty() {
        println!("\nthe task is 'neb' but no calculator is configured");
        return Ok(());
    }

    let calc = match make_calculator_from_spec(&simulation.calculator) {
        Ok(c) => c,
        Err(err) if is_calculator_error(&err) => {
            println!("\nskipping the band: {}", err.message());
            return Ok(());
        }
        Err(err) => return Err(err),
    };
    atoms.set_calculator(Some(calc));

    let mut spec = simulation.optimizer.clone();
    if simulation.optimizer.parameters.is_null() {
        spec.algorithm = "fire".to_string();
    }

    if wants_autoneb(simulation) {
        let mut automatic = make_autoneb(atoms, simulation)?;
        println!("\n{}", automatic.band().to_string_repr());

        let result = automatic.run(&spec.algorithm, spec.parameters)?;
        println!("\n{}", result.to_string_repr());
        print_profile(&result.profile);
        if !simulation.output.trajectory.is_empty() {
            write_frames(
                &simulation.output.trajectory,
                automatic.band().images(),
                ExtxyzOptions::default(),
            )?;
            println!("\nband written to {}", simulation.output.trajectory);
        }
        return Ok(());
    }

    let mut band = make_band(atoms, simulation)?;
    println!("\n{}", band.to_string_repr());

    let opt_arc = make_optimizer_from_spec(&spec)?;
    let mut optimizer = opt_arc
        .lock()
        .map_err(|_| FastAtomsError::runtime("optimizer mutex poisoned"))?;
    println!("relaxing with {}", optimizer.to_string());
    println!("{:>6} {:>16} {:>14}", "step", "sum E [eV]", "fmax [eV/A]");
    optimizer.attach(Box::new(|step| {
        println!("{:6} {:16.6} {:14.6}", step.step, step.energy, step.fmax);
        true
    }));

    let result = band.run(&mut *optimizer)?;
    println!("\n{}", result.message);
    println!("force calls : {}", result.evaluations);
    let prof = band.profile()?;
    print_profile(&prof);

    if !simulation.output.trajectory.is_empty() {
        write_frames(
            &simulation.output.trajectory,
            band.images(),
            ExtxyzOptions::default(),
        )?;
        println!("\nband written to {}", simulation.output.trajectory);
    }
    Ok(())
}

fn run_main(args: &[String]) -> Result<()> {
    let mut deck = read_yaml_file(&args[1])?;
    println!("FastAtoms {}\n", fastatoms_core::version());
    print_structure(&deck.atoms);
    print_simulation(&deck.simulation);

    let cutoff = args
        .get(2)
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    if cutoff > 0.0 {
        print_neighbors(&deck.atoms, cutoff)?;
    }

    run_optimization(&mut deck.atoms, &deck.simulation)?;
    run_dynamics(&mut deck.atoms, &deck.simulation)?;
    run_phonons(&mut deck.atoms, &deck.simulation)?;
    run_neb(&mut deck.atoms, &deck.simulation)?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: {} <input.yaml> [neighbour cutoff in A]", args[0]);
        process::exit(2);
    }

    if let Err(err) = run_main(&args) {
        match &err {
            FastAtomsError::InputError(msg) => eprintln!("input error: {}", msg),
            FastAtomsError::NEBError(msg) => eprintln!("neb error: {}", msg),
            FastAtomsError::PhononError(msg) => eprintln!("phonon error: {}", msg),
            FastAtomsError::DynamicsError(msg) => eprintln!("dynamics error: {}", msg),
            FastAtomsError::OptimizerError(msg) => eprintln!("optimizer error: {}", msg),
            e if is_calculator_error(e) => eprintln!("calculator error: {}", e.message()),
            e => eprintln!("error: {}", e.message()),
        }
        process::exit(1);
    }
}
