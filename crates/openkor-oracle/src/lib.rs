#![forbid(unsafe_code)]
//! Deterministic pure-Rust oracle `.dump` / `.rec` codecs, dump comparator,
//! replay session state machine, and declarative `.scn` scenario parser for `OpenKOR`.

pub mod dump;
pub mod rec;
pub mod scenario;
pub mod scenario_snapshot;

use std::fmt;

use openkor_vfs::{Vfs, VfsError};

/// Typed errors returned by oracle `.dump`, `.rec`, tolerance, and `.scn` loaders.
#[derive(Debug)]
pub enum OracleError {
    TooLarge { actual: usize, limit: usize },
    Parse { line: u32, message: String },
    Vfs(VfsError),
}

impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { actual, limit } => {
                write!(f, "input size {actual} exceeds limit {limit}")
            }
            Self::Parse { line, message } => write!(f, "line {line}: {message}"),
            Self::Vfs(err) => write!(f, "oracle VFS error: {err}"),
        }
    }
}

impl std::error::Error for OracleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vfs(err) => Some(err),
            _ => None,
        }
    }
}

impl From<VfsError> for OracleError {
    fn from(err: VfsError) -> Self {
        Self::Vfs(err)
    }
}

/// Reads a file from [`Vfs`] enforcing `max_bytes` on both `stat()` pre-read
/// and the actual returned byte length (guards against TOCTOU size growth).
pub(crate) fn read_vfs_bounded(
    vfs: &dyn Vfs,
    path: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, OracleError> {
    let meta = vfs.stat(path)?;
    if meta.is_dir {
        return Err(OracleError::Vfs(VfsError::InvalidPath(format!(
            "'{path}' is a directory"
        ))));
    }
    if meta.size > max_bytes as u64 {
        return Err(OracleError::TooLarge {
            actual: usize::try_from(meta.size).unwrap_or(usize::MAX),
            limit: max_bytes,
        });
    }
    let bytes = vfs.read(path)?;
    if bytes.len() > max_bytes {
        return Err(OracleError::TooLarge {
            actual: bytes.len(),
            limit: max_bytes,
        });
    }
    Ok(bytes)
}

/// Formats an `f64` using compact `%.17g`-style shortest round-trip notation
/// (switching to scientific `{:e}` for extreme magnitudes so lines stay bounded).
#[must_use]
pub(crate) fn format_compact_f64(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let v = if v == 0.0 { 0.0 } else { v };
    let abs = v.abs();
    if abs != 0.0 && !(1e-4..1e15).contains(&abs) {
        format!("{v:e}")
    } else {
        format!("{v}")
    }
}

/// Formats an `f32` using compact `%.9g`-style shortest round-trip notation.
#[must_use]
pub(crate) fn format_compact_f32(v: f32) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let v = if v == 0.0 { 0.0 } else { v };
    let abs = v.abs();
    if abs != 0.0 && !(1e-4..1e7).contains(&abs) {
        format!("{v:e}")
    } else {
        format!("{v}")
    }
}
