use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::core::atoms::Atoms;
use crate::error::{FastAtomsError, Result};
use crate::io::extxyz::{extxyz_string, ExtxyzOptions, ExtxyzWriter};
use crate::io::parameters::Value;
use crate::md::types_velocity::DynamicsStep;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrajectoryOptions {
    pub interval: i32,
    pub positions: bool,
    pub velocities: bool,
    pub forces: bool,
    pub append: bool,
}

impl Default for TrajectoryOptions {
    fn default() -> Self {
        Self {
            interval: 1,
            positions: true,
            velocities: true,
            forces: true,
            append: false,
        }
    }
}

fn map_extxyz_err(err: FastAtomsError) -> FastAtomsError {
    match err {
        FastAtomsError::ExtxyzError(msg) => FastAtomsError::dynamics(msg),
        other => other,
    }
}

pub struct TrajectoryWriter {
    path: PathBuf,
    options: TrajectoryOptions,
    writer: Option<ExtxyzWriter>,
    frames: i32,
}

impl TrajectoryWriter {
    pub fn new(path: impl Into<PathBuf>, options: TrajectoryOptions) -> Result<Self> {
        let path = path.into();
        if path.as_os_str().is_empty() {
            return Err(FastAtomsError::dynamics(
                "the trajectory needs a file name",
            ));
        }
        if options.interval < 1 {
            return Err(FastAtomsError::dynamics(
                "the trajectory interval must be at least 1",
            ));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        if !options.append {
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&path)
                .map_err(|_| {
                    FastAtomsError::dynamics(format!(
                        "cannot open '{}' for writing",
                        path.display()
                    ))
                })?;
        }
        Ok(Self {
            path,
            options,
            writer: None,
            frames: 0,
        })
    }

    pub fn wants(&self, step: i32) -> bool {
        step % self.options.interval == 0
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn frames_written(&self) -> i32 {
        self.frames
    }

    pub fn frame_info(step: &DynamicsStep) -> Value {
        Value::Map(vec![
            ("step".to_string(), Value::Int(step.step as i64)),
            ("time".to_string(), Value::Float(step.time)),
            ("energy".to_string(), Value::Float(step.potential_energy)),
            (
                "kinetic_energy".to_string(),
                Value::Float(step.kinetic_energy),
            ),
            ("total_energy".to_string(), Value::Float(step.total_energy)),
            (
                "conserved_energy".to_string(),
                Value::Float(step.conserved_energy),
            ),
            ("temperature".to_string(), Value::Float(step.temperature)),
            ("pressure".to_string(), Value::Float(step.pressure)),
            ("volume".to_string(), Value::Float(step.volume)),
        ])
    }

    pub fn frame(atoms: &Atoms, step: &DynamicsStep, options: &TrajectoryOptions) -> String {
        let extxyz = ExtxyzOptions {
            velocities: options.velocities,
            forces: options.forces,
            info: Self::frame_info(step),
            ..ExtxyzOptions::default()
        };
        extxyz_string(atoms, extxyz)
    }

    pub fn write(&mut self, atoms: &Atoms, step: &DynamicsStep) -> Result<()> {
        if self.writer.is_none() {
            let extxyz = ExtxyzOptions {
                velocities: self.options.velocities,
                forces: self.options.forces,
                append: true,
                ..ExtxyzOptions::default()
            };
            let path_str = self.path.to_string_lossy();
            self.writer = Some(ExtxyzWriter::open(&path_str, extxyz).map_err(map_extxyz_err)?);
        }
        let writer = self.writer.as_mut().unwrap();
        writer
            .write(atoms, &Self::frame_info(step))
            .map_err(map_extxyz_err)?;
        writer.flush().map_err(map_extxyz_err)?;
        self.frames += 1;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Log
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct LogWriter {
    path: PathBuf,
    interval: i32,
    started: bool,
}

fn format_sci_14_6(value: f64) -> String {
    if !value.is_finite() {
        return format!("{:>14}", value);
    }
    let raw = format!("{:.6e}", value);
    if let Some((mantissa, exp)) = raw.split_once('e') {
        let exp_val: i32 = exp.parse().unwrap_or(0);
        let formatted = if exp_val >= 0 {
            format!("{}e+{:02}", mantissa, exp_val)
        } else {
            format!("{}e-{:02}", mantissa, -exp_val)
        };
        format!("{:>14}", formatted)
    } else {
        format!("{:>14}", raw)
    }
}

impl LogWriter {
    pub fn new(path: impl Into<PathBuf>, interval: i32) -> Result<Self> {
        let path = path.into();
        if interval < 1 {
            return Err(FastAtomsError::dynamics(
                "the log interval must be at least 1",
            ));
        }
        if !path.as_os_str().is_empty() {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            File::create(&path).map_err(|_| {
                FastAtomsError::dynamics(format!("cannot open '{}' for writing", path.display()))
            })?;
        }
        Ok(Self {
            path,
            interval,
            started: false,
        })
    }

    pub fn wants(&self, step: i32) -> bool {
        step % self.interval == 0
    }

    pub fn header() -> String {
        format!(
            "{:>8} {:>14} {:>16} {:>16} {:>16} {:>16} {:>10} {:>14} {:>14}\n",
            "step",
            "time[fs]",
            "E_pot[eV]",
            "E_kin[eV]",
            "E_tot[eV]",
            "E_cons[eV]",
            "T[K]",
            "P[eV/A^3]",
            "V[A^3]"
        )
    }

    pub fn row(step: &DynamicsStep) -> String {
        format!(
            "{:8} {:14.4} {:16.8} {:16.8} {:16.8} {:16.8} {:10.3} {} {:14.4}\n",
            step.step,
            step.time,
            step.potential_energy,
            step.kinetic_energy,
            step.total_energy,
            step.conserved_energy,
            step.temperature,
            format_sci_14_6(step.pressure),
            step.volume
        )
    }

    pub fn write(&mut self, step: &DynamicsStep) -> Result<()> {
        if self.path.as_os_str().is_empty() {
            let mut stdout = io::stdout();
            if !self.started {
                let _ = stdout.write_all(Self::header().as_bytes());
                self.started = true;
            }
            let _ = stdout.write_all(Self::row(step).as_bytes());
            let _ = stdout.flush();
            return Ok(());
        }

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|_| {
                FastAtomsError::dynamics(format!("cannot append to '{}'", self.path.display()))
            })?;
        if !self.started {
            file.write_all(Self::header().as_bytes()).map_err(|_| {
                FastAtomsError::dynamics(format!("cannot append to '{}'", self.path.display()))
            })?;
            self.started = true;
        }
        file.write_all(Self::row(step).as_bytes()).map_err(|_| {
            FastAtomsError::dynamics(format!("cannot append to '{}'", self.path.display()))
        })?;
        Ok(())
    }
}
