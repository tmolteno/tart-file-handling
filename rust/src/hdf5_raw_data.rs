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

//! Convert TART `.hdf5` raw data files to the `tart_raw_data` Zarr format.
//!
//! TART HDF5 files contain 1-bit unipolar (0/1) real IF samples stored
//! as bit-packed `uint8` arrays, one per antenna.  The file also holds
//! telescope metadata (JSON) and an ISO-8601 timestamp.
//!
//! This module provides two tiers:
//!
//! | Function | Purpose |
//! |----------|---------|
//! | [`read_tart_hdf5_raw`] | Parse the HDF5 file into in-memory structs |
//! | [`convert_hdf5_to_zarr`] | Read HDF5 + write directly to a `tart_raw_data` Zarr store |

use crate::error::Result;
use crate::types::{ComplexF32, DataType, TartMetadata};
use crate::raw_data::{TartRawDataBlock, TartRawDataWriter};
use chrono::{DateTime, Utc};
use rayon::prelude::*;
use std::path::Path;

// ──────────────────────────────────────────────
//  Settings — mirrors the JSON config stored
//  in the HDF5 `config` dataset.
// ──────────────────────────────────────────────

/// Telescope settings extracted from the HDF5 `config` dataset.
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct TartHdf5Settings {
    pub num_antenna: u32,
    pub sampling_frequency: f64,
    #[serde(default)]
    pub frequency: f64,
    #[serde(default)]
    pub bandwidth: f64,
    #[serde(default)]
    pub baseband_frequency: f64,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub lat: f64,
    #[serde(default)]
    pub lon: f64,
    #[serde(default)]
    pub alt: f64,
    #[serde(default)]
    #[allow(dead_code)]
    pub array_orientation: f64,
}

/// Complete contents of a TART HDF5 observation.
#[derive(Debug, Clone)]
pub struct TartHdf5Observation {
    /// Timestamp from the file.
    pub timestamp: DateTime<Utc>,
    /// Telescope settings.
    pub settings: TartHdf5Settings,
    /// Per-antenna unpacked sample data (0 or 1, one `u8` per sample).
    pub data: Vec<Vec<u8>>,
}

impl TartHdf5Observation {
    /// Number of antennas.
    pub fn num_antenna(&self) -> usize {
        self.data.len()
    }

    /// Number of samples per antenna.
    pub fn num_samples(&self) -> usize {
        self.data.first().map(|a| a.len()).unwrap_or(0)
    }
}

// ──────────────────────────────────────────────
//  Read HDF5
// ──────────────────────────────────────────────

/// Read a TART `.hdf5` raw data file and return the parsed observation.
///
/// The file must contain:
/// - `config`    — VLEN byte dataset (JSON string, Settings struct)
/// - `timestamp` — VLEN byte dataset (ISO-8601 timestamp)
/// - `data`      — packed `uint8` arrays, one per antenna.
///                  2D regular (all rows same length) or 1D VLEN.
pub fn read_tart_hdf5_raw<P: AsRef<Path>>(path: P) -> Result<TartHdf5Observation> {
    let path = path.as_ref();
    let h5 = hdf5_reader::Hdf5File::open(path)
        .map_err(|e| crate::error::TartFileError::Other(format!("failed to open HDF5: {e}")))?;

    // --- config ---
    let config_json = read_vlen_bytes_dataset(&h5, "config")?;
    let settings: TartHdf5Settings = serde_json::from_str(&config_json)
        .map_err(|e| crate::error::TartFileError::Other(format!("invalid config JSON: {e}")))?;

    // --- timestamp ---
    let ts_str = read_vlen_bytes_dataset(&h5, "timestamp")?;
    let timestamp = DateTime::parse_from_rfc3339(&ts_str)
        .or_else(|_| {
            DateTime::parse_from_str(
                &ts_str,
                "%Y-%m-%dT%H:%M:%S%.f%:z",
            )
        })
        .map_err(|e| {
            crate::error::TartFileError::Other(format!("invalid timestamp '{ts_str}': {e}"))
        })?;
    let timestamp = timestamp.with_timezone(&Utc);

    // --- data ---
    let data = read_antenna_data(&h5)
        .map_err(|e| crate::error::TartFileError::Other(format!("failed to read data: {e}")))?;

    Ok(TartHdf5Observation {
        timestamp,
        settings,
        data,
    })
}

// ──────────────────────────────────────────────
//  Convert & write to Zarr
// ──────────────────────────────────────────────

/// Options controlling how the HDF5 → Zarr conversion is performed.
pub struct Hdf5ConvertOptions {
    /// Number of time samples per `TartRawDataBlock`.
    ///
    /// Default: all samples go into a single block.
    pub samples_per_block: Option<usize>,

    /// Whether to convert unipolar (0/1) values to bipolar (-1/+1).
    ///
    /// Default: `true`.
    pub bipolar: bool,
}

impl Default for Hdf5ConvertOptions {
    fn default() -> Self {
        Self {
            samples_per_block: None,
            bipolar: true,
        }
    }
}

/// Read a TART `.hdf5` file and convert it to a `tart_raw_data` Zarr store.
///
/// This is the main conversion entry-point.  It:
///
/// 1. Reads the HDF5 file (config, timestamp, antenna data).
/// 2. Creates a `TartRawDataWriter` at `output_dir`.
/// 3. Splits samples into blocks and writes them.
/// 4. Returns the writer so the caller can inspect metadata or append more.
///
/// # Example
///
/// ```rust,no_run
/// use tart_file_handling::hdf5_raw_data::{convert_hdf5_to_zarr, Hdf5ConvertOptions};
///
/// let writer = convert_hdf5_to_zarr(
///     "observation.hdf5",
///     "/tmp/output",
///     Hdf5ConvertOptions::default(),
/// ).unwrap();
/// println!("{} blocks written", writer.num_blocks());
/// ```
pub fn convert_hdf5_to_zarr<O: AsRef<Path>>(
    hdf5_path: &str,
    output_dir: O,
    options: Hdf5ConvertOptions,
) -> Result<TartRawDataWriter> {
    let obs = read_tart_hdf5_raw(hdf5_path)?;

    // Build metadata
    let mut meta = TartMetadata::new(DataType::TartRawData, obs.settings.num_antenna);
    meta.telescope = if obs.settings.name.is_empty() {
        None
    } else {
        Some(obs.settings.name.clone())
    };
    meta.frequency_hz = if obs.settings.frequency > 0.0 {
        Some(obs.settings.frequency)
    } else {
        None
    };
    meta.bandwidth_hz = if obs.settings.bandwidth > 0.0 {
        Some(obs.settings.bandwidth)
    } else {
        None
    };
    meta.timestamp = Some(obs.timestamp.to_rfc3339());

    let mut writer = TartRawDataWriter::open(output_dir, meta)?;

    let samples_per_block = options.samples_per_block.unwrap_or(obs.num_samples());
    let num_blocks = obs.num_samples().div_ceil(samples_per_block);

    // ── Build block descriptors (parallelisable metadata) ──
    let block_descs: Vec<(usize, usize, f64)> = (0..num_blocks)
        .map(|block_idx| {
            let start = block_idx * samples_per_block;
            let end = (obs.num_samples()).min(start + samples_per_block);
            let t = obs.timestamp.timestamp() as f64
                + start as f64 / obs.settings.sampling_frequency;
            (start, end, t)
        })
        .collect();

    // ── Assemble blocks in parallel ──
    let blocks: Vec<TartRawDataBlock> = block_descs
        .par_iter()
        .map(|&(start, end, timestamp)| {
            let mut block_samples: Vec<Vec<ComplexF32>> =
                Vec::with_capacity(obs.num_antenna());

            for ant in 0..obs.num_antenna() {
                let ant_data = &obs.data[ant];
                let mut ant_samples = Vec::with_capacity(end - start);
                if options.bipolar {
                    for &val in &ant_data[start..end] {
                        ant_samples.push(ComplexF32::new((val as f32) * 2.0 - 1.0, 0.0));
                    }
                } else {
                    for &val in &ant_data[start..end] {
                        ant_samples.push(ComplexF32::new(val as f32, 0.0));
                    }
                }
                block_samples.push(ant_samples);
            }

            TartRawDataBlock::new(timestamp, block_samples)
        })
        .collect();

    // ── Append sequentially (ZarrStore is not Sync) ──
    for block in blocks {
        writer.append_block(&block)?;
    }

    Ok(writer)
}

// ──────────────────────────────────────────────
//  Internal helpers
// ──────────────────────────────────────────────

/// Read a scalar VLEN byte dataset and return its contents as a `String`.
fn read_vlen_bytes_dataset(
    h5: &hdf5_reader::Hdf5File,
    name: &str,
) -> Result<String> {
    let ds = h5
        .dataset(name)
        .map_err(|e| crate::error::TartFileError::Other(format!("no dataset '{name}': {e}")))?;
    let raw = ds.read_raw_bytes()
        .map_err(|e| crate::error::TartFileError::Other(format!("read bytes '{name}': {e}")))?;
    let ref_size = ds.vlen_reference_size();
    let num_elements = ds.num_elements()
        .map_err(|e| crate::error::TartFileError::Other(format!("num elements '{name}': {e}")))? as usize;

    if raw.len() < ref_size * num_elements {
        return Err(crate::error::TartFileError::Other(format!(
            "dataset '{name}' too short for VLEN: have {}, need {} ({} refs × {} bytes)",
            raw.len(),
            ref_size * num_elements,
            num_elements,
            ref_size,
        )));
    }

    let data = ds
        .resolve_vlen_reference_bytes(&raw[..ref_size], 1)
        .map_err(|e| {
            crate::error::TartFileError::Other(format!("resolve vlen '{name}': {e}"))
        })?;
    String::from_utf8(data)
        .map_err(|e| crate::error::TartFileError::Other(format!("utf8 '{name}': {e}")))
}

/// Read antenna data from the `data` dataset.
///
/// Supports both regular 2D and 1D VLEN layouts.  Returns unpacked 0/1
/// values (one `u8` per bit).
fn read_antenna_data(h5: &hdf5_reader::Hdf5File) -> std::result::Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    let data_ds = h5.dataset("data")?;
    let shape = data_ds.shape();
    let num_antennas: usize = shape[0].try_into()?;
    let mut data: Vec<Vec<u8>> = Vec::with_capacity(num_antennas);

    if shape.len() == 2 {
        // Regular 2D dataset — all rows have the same length
        let array = data_ds.read_array::<u8>()?;
        let row_len: usize = shape[1].try_into()?;
        let flat = array
            .as_slice_memory_order()
            .ok_or("data array not contiguous")?;
        for i in 0..num_antennas {
            let start = i * row_len;
            let end = start + row_len;
            data.push(unpack_bits(&flat[start..end]));
        }
    } else {
        // 1D VLEN dataset — each element is a variable-length u8 sequence
        let raw = data_ds.read_raw_bytes()?;
        let ref_size = data_ds.vlen_reference_size();
        for i in 0..num_antennas {
            let off = i * ref_size;
            if off + ref_size > raw.len() {
                return Err(format!(
                    "data VLEN reference at index {i} out of bounds: \
                     need {ref_size} bytes at offset {off}, have {}",
                    raw.len()
                ).into());
            }
            let ref_bytes = &raw[off..off + ref_size];
            let packed = data_ds.resolve_vlen_reference_bytes(ref_bytes, 1)?;
            data.push(unpack_bits(&packed));
        }
    }

    Ok(data)
}

/// Unpack MSB-first bit-packed bytes into a `Vec<u8>` of 0/1 values.
///
/// Uses a 256-entry lookup table so each input byte is expanded to
/// 8 output values in a single lookup + copy, avoiding the inner
/// bit-shift loop.
fn unpack_bits(packed: &[u8]) -> Vec<u8> {
    // ── 256-entry LUT ──
    // Generated once at first call via `OnceLock`.
    static LUT: std::sync::OnceLock<[[u8; 8]; 256]> = std::sync::OnceLock::new();
    let lut = LUT.get_or_init(|| {
        let mut table = [[0u8; 8]; 256];
        for (byte_val, entry) in table.iter_mut().enumerate() {
            let b = byte_val as u8;
            for bit in 0..8 {
                entry[bit] = (b >> (7 - bit)) & 1;
            }
        }
        table
    });

    let mut out = Vec::with_capacity(packed.len() * 8);
    for &byte in packed {
        out.extend_from_slice(&lut[byte as usize]);
    }
    out
}

// ──────────────────────────────────────────────
//  Tests
// ──────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unpack_bits() {
        let packed = vec![0b1100_1010, 0b0000_0011];
        let unpacked = unpack_bits(&packed);
        assert_eq!(unpacked.len(), 16);
        // First byte: 1 1 0 0 1 0 1 0
        assert_eq!(unpacked[0..8], [1, 1, 0, 0, 1, 0, 1, 0]);
        // Second byte: 0 0 0 0 0 0 1 1
        assert_eq!(unpacked[8..16], [0, 0, 0, 0, 0, 0, 1, 1]);
    }

    #[test]
    fn test_hdf5_convert_options_default() {
        let opts = Hdf5ConvertOptions::default();
        assert!(opts.bipolar);
        assert!(opts.samples_per_block.is_none());
    }
}
