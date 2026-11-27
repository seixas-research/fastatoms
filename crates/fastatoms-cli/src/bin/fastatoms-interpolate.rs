use std::process;

use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::error::{FastAtomsError, Result};
use fastatoms_core::io::extxyz::ExtxyzOptions;
use fastatoms_core::io::formats::{read, write_frames};
use fastatoms_core::neb::{closest_approach, idpp_interpolate, IDPPOptions, NEB};

fn usage(program: &str) {
    eprint!(
        concat!(
            "usage: {} <initial> <final> [options]\n",
            "\n",
            "Write the starting band for a NEB run, as multi-frame extended XYZ.\n",
            "The endpoints should already be relaxed.\n",
            "\n",
            "  -o, --output PATH   where to write the band (default: band.extxyz)\n",
            "  -n, --images N      images including both endpoints (default: 7)\n",
            "      --idpp          place the images by image-dependent pair potential\n",
            "                      instead of in a straight line\n",
            "      --idpp-fmax F   IDPP force tolerance (default: 0.1)\n",
            "      --idpp-steps N  IDPP step ceiling (default: 200)\n",
            "      --no-mic        interpolate raw coordinate differences, without\n",
            "                      the minimum-image convention\n",
            "  -h, --help          this message\n",
            "\n",
            "A straight line is fine when little moves and the atoms stay out of\n",
            "each other's way. When they do not - an exchange, a diffusion hop, a\n",
            "molecule turning over - it puts atoms on top of one another, and the\n",
            "first force call on such a band is unrecoverable. The closest approach\n",
            "of each image is reported below so you can see which case you are in;\n",
            "if it drops far under the endpoints', use --idpp.\n"
        ),
        program
    );
}

fn parse_positive_int(text: &str, flag: &str) -> i64 {
    match text.parse::<i64>() {
        Ok(value) if value > 0 => value,
        _ => {
            eprintln!("{}: expected a positive integer, got '{}'", flag, text);
            process::exit(2);
        }
    }
}

fn parse_positive_real(text: &str, flag: &str) -> f64 {
    match text.parse::<f64>() {
        Ok(value) if value > 0.0 => value,
        _ => {
            eprintln!("{}: expected a positive number, got '{}'", flag, text);
            process::exit(2);
        }
    }
}

struct CliConfig {
    initial_path: String,
    final_path: String,
    output: String,
    images: usize,
    idpp: bool,
    mic: bool,
    idpp_options: IDPPOptions,
}

fn parse_args(args: &[String]) -> CliConfig {
    let program = &args[0];
    let mut cfg = CliConfig {
        initial_path: String::new(),
        final_path: String::new(),
        output: "band.extxyz".to_string(),
        images: 7,
        idpp: false,
        mic: true,
        idpp_options: IDPPOptions::default(),
    };

    let mut k = 1;
    while k < args.len() {
        let arg = &args[k];
        let mut next = |flag: &str| -> String {
            if k + 1 >= args.len() {
                eprintln!("{}: expected a value", flag);
                process::exit(2);
            }
            k += 1;
            args[k].clone()
        };

        match arg.as_str() {
            "-h" | "--help" => {
                usage(program);
                process::exit(0);
            }
            "-o" | "--output" => {
                cfg.output = next("--output");
            }
            "-n" | "--images" => {
                cfg.images = parse_positive_int(&next("--images"), "--images") as usize;
            }
            "--idpp" => {
                cfg.idpp = true;
            }
            "--idpp-fmax" => {
                cfg.idpp_options.fmax = parse_positive_real(&next("--idpp-fmax"), "--idpp-fmax");
            }
            "--idpp-steps" => {
                cfg.idpp_options.max_steps =
                    parse_positive_int(&next("--idpp-steps"), "--idpp-steps") as i32;
            }
            "--no-mic" => {
                cfg.mic = false;
            }
            s if s.starts_with('-') => {
                eprintln!("unknown option '{}'", arg);
                usage(program);
                process::exit(2);
            }
            _ => {
                if cfg.initial_path.is_empty() {
                    cfg.initial_path = arg.clone();
                } else if cfg.final_path.is_empty() {
                    cfg.final_path = arg.clone();
                } else {
                    eprintln!("unexpected argument '{}'", arg);
                    process::exit(2);
                }
            }
        }
        k += 1;
    }

    if cfg.initial_path.is_empty() || cfg.final_path.is_empty() {
        usage(program);
        process::exit(2);
    }
    if cfg.images < 3 {
        eprintln!("--images: a band needs at least 3, including both endpoints");
        process::exit(2);
    }
    cfg
}

fn run_interpolate(mut cfg: CliConfig) -> Result<bool> {
    let initial: Atoms = read(&cfg.initial_path, -1)?;
    let final_atoms: Atoms = read(&cfg.final_path, -1)?;
    cfg.idpp_options.minimum_image = cfg.mic;

    let band = if cfg.idpp {
        idpp_interpolate(&initial, &final_atoms, cfg.images, &cfg.idpp_options)?
    } else {
        NEB::interpolate(&initial, &final_atoms, cfg.images - 2, cfg.mic)?
    };

    write_frames(&cfg.output, &band, ExtxyzOptions::default())?;

    println!("FastAtoms {}\n", fastatoms_core::version());
    println!("initial     : {}", initial.to_string());
    println!("final       : {}", final_atoms.to_string());
    println!(
        "method      : {}",
        if cfg.idpp {
            "image-dependent pair potential"
        } else {
            "straight line"
        }
    );
    println!("images      : {}, endpoints included", band.len());

    let mut travelled = 0.0;
    for k in 0..(band.len() - 1) {
        let mut sum = 0.0;
        for a in 0..band[k].size() {
            let mut dr = band[k + 1].position(a) - band[k].position(a);
            if cfg.mic {
                dr = band[k].cell().minimum_image(dr);
            }
            sum += dr.norm() * dr.norm();
        }
        travelled += sum.sqrt();
    }
    println!("band length : {:.4} A", travelled);

    println!("\n{:>5} {:>18}", "image", "closest pair [A]");
    let ends = closest_approach(&initial, cfg.mic).min(closest_approach(&final_atoms, cfg.mic));
    let mut worst = ends;
    for (k, frame) in band.iter().enumerate() {
        let closest = closest_approach(frame, cfg.mic);
        worst = worst.min(closest);
        let endpoint = k == 0 || k + 1 == band.len();
        println!(
            "{:5} {:18.4}{}",
            k,
            closest,
            if endpoint { "   (endpoint)" } else { "" }
        );
    }

    println!("\nwritten to {}", cfg.output);
    if worst < 0.5 * ends {
        println!(
            "\nWARNING: the closest pair in the band is {:.3} A, against {:.3} A at the\n\
             endpoints. Atoms are being pushed through each other and no calculator\n\
             will give a sensible force on this band.{}",
            worst,
            ends,
            if cfg.idpp { "" } else { " Try --idpp." }
        );
        return Ok(false);
    }
    Ok(true)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cfg = parse_args(&args);

    match run_interpolate(cfg) {
        Ok(true) => {}
        Ok(false) => process::exit(1),
        Err(err) => {
            match &err {
                FastAtomsError::InputError(msg) => eprintln!("input error: {}", msg),
                FastAtomsError::NEBError(msg) => eprintln!("neb error: {}", msg),
                other => eprintln!("error: {}", other.message()),
            }
            process::exit(1);
        }
    }
}
