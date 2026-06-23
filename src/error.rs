// Copyright (C) 2026 Tim Molteno <tim@elec.ac.nz>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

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
