use std::process;

use clap::{Parser, Subcommand};
use fastatoms_cli::{
    cmd_convert, cmd_info, cmd_interpolate, cmd_run, cmd_slurm, cmd_validate, cmd_viz_modes,
    cmd_viz_structure,
};

#[derive(Parser)]
#[command(
    name = "fastatoms",
    version = fastatoms_core::VERSION,
    about = "FastAtoms command-line interface for atomistic simulations"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Print structural summary information for a file.
    Info {
        /// Path to structure or trajectory file.
        path: String,
        /// Frame index (negative counts from the end).
        #[arg(long, default_value_t = -1)]
        frame: isize,
        /// Optional neighbor-list cutoff in Å to report coordination stats.
        #[arg(long, default_value_t = 0.0)]
        cutoff: f64,
    },
    /// Convert a structure or trajectory between supported formats.
    Convert {
        /// Input file path.
        input: String,
        /// Output file path.
        output: String,
        /// Frame index when converting a single frame (negative counts from end).
        #[arg(long)]
        frame: Option<isize>,
        /// Convert all frames in a trajectory.
        #[arg(long, default_value_t = false)]
        all_frames: bool,
    },
    /// Validate a YAML simulation input deck without running calculations.
    Validate {
        /// Path to YAML input deck.
        input: String,
        /// Enforce strict serde WorkflowSchema validation (reject unknown fields).
        #[arg(long, default_value_t = true)]
        strict: bool,
    },
    /// Execute a YAML simulation input deck (single-point, optimize, md, phonon, neb, or stages).
    Run {
        /// Path to YAML input deck.
        input: String,
    },
    /// Generate a Slurm batch script for a YAML input deck or command.
    Slurm {
        /// Command to run inside the Slurm job.
        command: String,
        /// Output batch script path.
        #[arg(short, long, default_value = "submit.sh")]
        output: String,
        /// Slurm job name.
        #[arg(long, default_value = "fastatoms-job")]
        job_name: String,
        /// Slurm partition name.
        #[arg(long)]
        partition: Option<String>,
        /// Number of nodes.
        #[arg(long, default_value_t = 1)]
        nodes: usize,
        /// MPI tasks per node.
        #[arg(long, default_value_t = 16)]
        ntasks_per_node: usize,
        /// Walltime limit (HH:MM:SS).
        #[arg(long, default_value = "04:00:00")]
        walltime: String,
    },
    /// Interpolate a NEB reaction path between two endpoint structures.
    Interpolate {
        /// Initial structure path.
        initial: String,
        /// Final structure path.
        final_path: String,
        /// Output multi-frame extended XYZ path.
        #[arg(short, long, default_value = "band.extxyz")]
        output: String,
        /// Total number of images including endpoints.
        #[arg(short = 'n', long, default_value_t = 7)]
        images: usize,
        /// Use IDPP interpolation instead of linear interpolation.
        #[arg(long, default_value_t = false)]
        idpp: bool,
        /// Disable minimum-image convention.
        #[arg(long, default_value_t = false)]
        no_mic: bool,
        /// IDPP force convergence tolerance in eV/Å.
        #[arg(long, default_value_t = 0.1)]
        idpp_fmax: f64,
        /// Maximum IDPP optimization steps.
        #[arg(long, default_value_t = 200)]
        idpp_steps: i32,
    },
    /// Export structures and vibrational modes for visualization (ParaView, XCrySDen, OVITO, Molden, V_SIM, Phonon Website).
    Viz {
        #[command(subcommand)]
        action: VizCommands,
    },
}

#[derive(Subcommand)]
enum VizCommands {
    /// Export a structure (including magnetic moments) to ParaView .vtu or extxyz.
    Structure {
        /// Input structure or trajectory file.
        input: String,
        /// Output visualization file (.vtu or .extxyz).
        #[arg(short, long)]
        output: String,
        /// Frame index (negative counts from the end).
        #[arg(long, default_value_t = -1)]
        frame: isize,
    },
    /// Export phonon vibrational modes from a unit cell + FC2 file (.axsf, .extxyz, .molden, .ascii, .vtu, .json).
    Modes {
        /// Primitive / unit-cell structure file.
        structure: String,
        /// Saved force-constants file (.fa_fc2 binary or Phonopy FORCE_CONSTANTS text).
        fc2: String,
        /// Output file path (format inferred from extension).
        #[arg(short, long)]
        output: String,
        /// Supercell dimensions used when computing the FC2 file (3 integers).
        #[arg(long, num_args = 3, default_values_t = [2usize, 2, 2])]
        fc_supercell: Vec<usize>,
        /// Fractional q-point coordinates (3 floats).
        #[arg(long, num_args = 3, allow_hyphen_values = true, default_values_t = [0.0f64, 0.0, 0.0])]
        qpoint: Vec<f64>,
        /// Mode / band index (0-based).
        #[arg(long, default_value_t = 0)]
        band: usize,
        /// Supercell repetition for animation export (3 integers).
        #[arg(long, num_args = 3, default_values_t = [2usize, 2, 2])]
        repeat: Vec<usize>,
        /// Maximum atomic displacement amplitude in Å.
        #[arg(long, default_value_t = 0.25)]
        amplitude: f64,
        /// Number of phase frames for animated exports (.axsf, .extxyz).
        #[arg(long, default_value_t = 20)]
        frames: usize,
    },
}

fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Commands::Info {
            path,
            frame,
            cutoff,
        } => cmd_info(&path, frame, cutoff),
        Commands::Convert {
            input,
            output,
            frame,
            all_frames,
        } => cmd_convert(&input, &output, frame, all_frames),
        Commands::Validate { input, strict } => cmd_validate(&input, strict),
        Commands::Run { input } => cmd_run(&input),
        Commands::Slurm {
            command,
            output,
            job_name,
            partition,
            nodes,
            ntasks_per_node,
            walltime,
        } => cmd_slurm(
            &command,
            &output,
            &job_name,
            partition,
            nodes,
            ntasks_per_node,
            &walltime,
        ),
        Commands::Interpolate {
            initial,
            final_path,
            output,
            images,
            idpp,
            no_mic,
            idpp_fmax,
            idpp_steps,
        } => cmd_interpolate(
            &initial,
            &final_path,
            &output,
            images,
            idpp,
            no_mic,
            idpp_fmax,
            idpp_steps,
        ),
        Commands::Viz { action } => match action {
            VizCommands::Structure {
                input,
                output,
                frame,
            } => cmd_viz_structure(&input, &output, frame),
            VizCommands::Modes {
                structure,
                fc2,
                output,
                fc_supercell,
                qpoint,
                band,
                repeat,
                amplitude,
                frames,
            } => cmd_viz_modes(
                &structure,
                &fc2,
                [fc_supercell[0], fc_supercell[1], fc_supercell[2]],
                [qpoint[0], qpoint[1], qpoint[2]],
                band,
                [repeat[0], repeat[1], repeat[2]],
                amplitude,
                frames,
                &output,
            ),
        },
    };
    if let Err(err) = result {
        eprintln!("error: {}", err.message());
        process::exit(1);
    }
}
