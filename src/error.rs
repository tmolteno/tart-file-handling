// Copyright (c) 2026 Tim Molteno <tim@elec.ac.nz>
//
// Licensed under the MIT license.

use thiserror::Error;

/// Errors that can occur in the TART file handling library.
#[derive(Error, Debug)]
pub enum TartFileError {
    /// An I/O error (file not found, permission denied, etc.).
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialisation/deserialisation error (Zarr metadata).
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Protocol Buffer encode/decode error.
    #[error("Protobuf error: {0}")]
    Protobuf(#[from] prost::DecodeError),

    /// The Zarr store is malformed or missing required metadata.
    #[error("Zarr format error: {0}")]
    ZarrFormat(String),

    /// Requested block index is out of range.
    #[error("Block index {requested} out of range (max {max})")]
    BlockIndexOutOfRange { requested: usize, max: usize },

    /// Mismatched data dimensions.
    #[error("Dimension mismatch: {0}")]
    DimensionMismatch(String),

    /// The data format version is not recognised.
    #[error("Unsupported version: {0}")]
    UnsupportedVersion(String),

    /// Generic internal / other error.
    #[error("{0}")]
    Other(String),
}

impl From<String> for TartFileError {
    fn from(msg: String) -> Self {
        TartFileError::Other(msg)
    }
}

impl From<&str> for TartFileError {
    fn from(msg: &str) -> Self {
        TartFileError::Other(msg.to_string())
    }
}

/// Convenience alias for `Result<T, TartFileError>`.
pub type Result<T> = std::result::Result<T, TartFileError>;
