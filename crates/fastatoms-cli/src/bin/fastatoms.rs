use std::process;

use clap::{Parser, Subcommand};
use fastatoms_cli::{
    cmd_convert, cmd_info, cmd_interpolate, cmd_run, cmd_slurm, cmd_validate,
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
    };
    if let Err(err) = result {
        eprintln!("error: {}", err.message());
        process::exit(1);
    }
}
