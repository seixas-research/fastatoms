//! Lightweight versioned JSON checkpointing for long-running workflows
//! (MD, Optimization, NEB, Phonons).

use std::fs;
use std::path::Path;

use serde::{de::DeserializeOwned, Deserialize, Serialize};

use crate::error::{FastAtomsError, Result};

/// Versioned envelope wrapping any serializable workflow checkpoint payload.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CheckpointEnvelope<T> {
    pub version: String,
    pub kind: String,
    pub step: usize,
    pub payload: T,
}

impl<T> CheckpointEnvelope<T> {
    pub fn new(kind: impl Into<String>, step: usize, payload: T) -> Self {
        Self {
            version: crate::VERSION.to_string(),
            kind: kind.into(),
            step,
            payload,
        }
    }
}

/// Persist a checkpoint envelope atomically to JSON at `path`.
pub fn save_checkpoint<T: Serialize>(
    path: impl AsRef<Path>,
    envelope: &CheckpointEnvelope<T>,
) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                FastAtomsError::runtime(format!(
                    "checkpoint: cannot create parent directory '{}': {}",
                    parent.display(),
                    e
                ))
            })?;
        }
    }
    let json = serde_json::to_string_pretty(envelope).map_err(|e| {
        FastAtomsError::runtime(format!("checkpoint: serialization failed: {}", e))
    })?;
    let tmp = path.with_extension("ckpt.tmp");
    fs::write(&tmp, json).map_err(|e| {
        FastAtomsError::runtime(format!(
            "checkpoint: cannot write '{}': {}",
            tmp.display(),
            e
        ))
    })?;
    fs::rename(&tmp, path).map_err(|e| {
        FastAtomsError::runtime(format!(
            "checkpoint: cannot rename '{}' -> '{}': {}",
            tmp.display(),
            path.display(),
            e
        ))
    })?;
    Ok(())
}

/// Load a typed checkpoint envelope from JSON at `path`.
pub fn load_checkpoint<T: DeserializeOwned>(
    path: impl AsRef<Path>,
) -> Result<CheckpointEnvelope<T>> {
    let path = path.as_ref();
    let text = fs::read_to_string(path).map_err(|e| {
        FastAtomsError::input(format!(
            "checkpoint: cannot read '{}': {}",
            path.display(),
            e
        ))
    })?;
    serde_json::from_str(&text).map_err(|e| {
        FastAtomsError::input(format!(
            "checkpoint: invalid JSON in '{}': {}",
            path.display(),
            e
        ))
    })
}

/// Serializable partial displacement force-set checkpoint for resumable phonon runs.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PhononForceCheckpoint {
    pub supercell_size: usize,
    pub displacement_count: usize,
    pub equilibrium_forces: Option<Vec<f64>>,
    pub displacement_forces: Vec<Option<Vec<f64>>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_round_trip_persists_phonon_progress() {
        let dir = std::env::temp_dir().join(format!("fa_ckpt_test_{}", std::process::id()));
        let path = dir.join("phonons.ckpt.json");
        let payload = PhononForceCheckpoint {
            supercell_size: 8,
            displacement_count: 2,
            equilibrium_forces: Some(vec![0.0; 24]),
            displacement_forces: vec![Some(vec![0.1; 24]), None],
        };
        let env = CheckpointEnvelope::new("phonon_forces", 1, payload.clone());
        save_checkpoint(&path, &env).unwrap();
        let loaded: CheckpointEnvelope<PhononForceCheckpoint> = load_checkpoint(&path).unwrap();
        assert_eq!(loaded.kind, "phonon_forces");
        assert_eq!(loaded.step, 1);
        assert_eq!(loaded.payload, payload);
        let _ = fs::remove_dir_all(&dir);
    }
}
