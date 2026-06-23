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

//! # TART File Handling
//!
//! A Rust library for reading and writing TART radio telescope data files.
//! Data is stored on disk in **Zarr v2** format, with each integration
//! (time step) encoded as a **Protocol Buffer** message.
//!
//! ## Data formats
//!
//! Three data formats are supported, each with its own module:
//!
//! | Module | Format | Description |
//! |--------|--------|-------------|
//! | [`raw_data`] | `tart-raw-data` | Raw ADC voltage samples (I/Q pairs) |
//! | [`dsp_data`] | `tart-dsp-data` | Channelised (post-FFT) DSP data |
//! | [`visibility`] | — | Correlated visibility data |
//!
//! ## Quick start – writing raw data
//!
//! ```rust,no_run
//! use tart_file_handling::raw_data::{TartRawDataWriter, TartRawDataBlock};
//! use tart_file_handling::types::{DataType, TartMetadata, ComplexF32};
//!
//! let mut meta = TartMetadata::new(DataType::TartRawData, 24);
//! meta.telescope = Some("TART-3".to_string());
//! meta.frequency_hz = Some(1.420405751e9);
//!
//! let mut writer = TartRawDataWriter::open("/tmp/my_observation", meta).unwrap();
//!
//! let block = TartRawDataBlock::new(
//!     1234567890.0,
//!     vec![
//!         // antenna 0: two I/Q samples
//!         vec![ComplexF32::new(100.0, -50.0), ComplexF32::new(120.0, -45.0)],
//!         // antenna 1
//!         vec![ComplexF32::new(-30.0, 80.0), ComplexF32::new(-25.0, 90.0)],
//!     ],
//! );
//! writer.append_block(&block).unwrap();
//! ```
//!
//! ## Quick start – reading visibility data
//!
//! ```rust,no_run
//! use tart_file_handling::visibility::VisibilityReader;
//!
//! let reader = VisibilityReader::open("/tmp/my_observation").unwrap();
//! println!("Number of integrations: {}", reader.num_blocks());
//!
//! for block in reader.iter_blocks() {
//!     let block = block.unwrap();
//!     for vis in &block.visibilities {
//!         println!(
//!             "ant{} × ant{} ch{}: {} + {}i",
//!             vis.antenna1, vis.antenna2, vis.channel,
//!             vis.visibility.re, vis.visibility.im,
//!         );
//!     }
//! }
//! ```
//!
//! ## On-disk layout
//!
//! All three data types share the same Zarr v2 directory structure:
//!
//! ```text
//! <observation>/
//! ├── .zgroup          # Zarr root group marker
//! ├── .zattrs          # Group attributes (telescope, frequency, etc.)
//! └── <array_name>/    # e.g. "raw_data", "dsp_data", or "visibility"
//!     ├── .zarray      # Array metadata (shape, dtype, compressor)
//!     ├── 0.0          # Chunk 0 – compressed protobuf block
//!     ├── 1.0          # Chunk 1
//!     └── …
//! ```

pub mod dsp_data;
pub mod error;
pub mod hdf5_raw_data;
pub mod raw_data;
pub mod types;
pub mod visibility;
pub mod zarr_store;
