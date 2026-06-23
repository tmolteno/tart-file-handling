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

//! TART Visibility Data – correlated visibility measurements.
//!
//! Each integration block contains cross-correlation products
//! (visibilities) for every baseline (antenna pair), frequency
//! channel, and optionally polarisation product.

use crate::error::{Result, TartFileError};
use crate::types::{ComplexF64, TartMetadata};
use crate::zarr_store::ZarrStore;
use prost::Message;
use std::collections::HashMap;
use std::path::Path;

// Include the generated protobuf module in a sub-module to avoid
// name conflicts with the hand-written wrapper types.
mod vis_proto {
    include!(concat!(env!("OUT_DIR"), "/visibility.rs"));
}
use vis_proto::VisibilityBlock as VisibilityBlockProto;
use vis_proto::VisibilityElement as VisibilityElementProto;

/// A single visibility measurement on one baseline, channel, and
/// optionally one polarisation product.
#[derive(Debug, Clone, PartialEq)]
pub struct VisibilityElement {
    /// Index of the first antenna (0-based).
    pub antenna1: u32,
    /// Index of the second antenna (0-based).
    pub antenna2: u32,
    /// Frequency channel index (0-based).
    pub channel: u32,
    /// Complex visibility value.
    pub visibility: ComplexF64,
    /// Polarisation product (0=XX, 1=XY, 2=YX, 3=YY).
    pub polarisation: u32,
    /// Weight of this measurement (inverse variance).
    pub weight: f64,
}

impl VisibilityElement {
    /// Create a new visibility element.
    pub fn new(
        antenna1: u32,
        antenna2: u32,
        channel: u32,
        re: f64,
        im: f64,
    ) -> Self {
        Self {
            antenna1,
            antenna2,
            channel,
            visibility: ComplexF64::new(re, im),
            polarisation: 0,
            weight: 1.0,
        }
    }

    /// Set the polarisation product.
    pub fn with_polarisation(mut self, pol: u32) -> Self {
        self.polarisation = pol;
        self
    }

    /// Set the weight.
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }
}

/// A single integration of correlated visibility data.
#[derive(Debug, Clone)]
pub struct VisibilityBlock {
    /// Unix timestamp (seconds since epoch).
    pub timestamp: f64,
    /// Number of antennas in the array.
    pub num_antennas: u32,
    /// Number of frequency channels.
    pub num_channels: u32,
    /// The visibility elements.
    pub visibilities: Vec<VisibilityElement>,
}

impl VisibilityBlock {
    /// Create a new visibility block.
    pub fn new(
        timestamp: f64,
        num_antennas: u32,
        num_channels: u32,
        visibilities: Vec<VisibilityElement>,
    ) -> Self {
        Self {
            timestamp,
            num_antennas,
            num_channels,
            visibilities,
        }
    }

    /// Encode this block to protobuf bytes.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let elements: Vec<VisibilityElementProto> = self
            .visibilities
            .iter()
            .map(|v| VisibilityElementProto {
                antenna1: v.antenna1,
                antenna2: v.antenna2,
                channel: v.channel,
                real: v.visibility.re,
                imag: v.visibility.im,
                polarisation: v.polarisation,
                weight: v.weight,
            })
            .collect();

        let block = VisibilityBlockProto {
            timestamp: self.timestamp,
            num_antennas: self.num_antennas,
            num_channels: self.num_channels,
            visibilities: elements,
        };
        Ok(block.encode_to_vec())
    }

    /// Decode a block from protobuf bytes.
    pub fn decode(data: &[u8]) -> Result<Self> {
        let block = VisibilityBlockProto::decode(data)?;

        let visibilities = block
            .visibilities
            .into_iter()
            .map(|v| VisibilityElement {
                antenna1: v.antenna1,
                antenna2: v.antenna2,
                channel: v.channel,
                visibility: ComplexF64::new(v.real, v.imag),
                polarisation: v.polarisation,
                weight: v.weight,
            })
            .collect();

        Ok(Self {
            timestamp: block.timestamp,
            num_antennas: block.num_antennas,
            num_channels: block.num_channels,
            visibilities,
        })
    }

    /// Return the number of baselines expected given `num_antennas`.
    pub fn num_baselines(num_antennas: u32) -> u32 {
        num_antennas * (num_antennas + 1) / 2
    }
}

// ──────────────────────────────────────────────
//  High-level reader / writer
// ──────────────────────────────────────────────

/// Writer for appending visibility data blocks to a Zarr store.
pub struct VisibilityWriter {
    store: ZarrStore,
    metadata: TartMetadata,
}

impl VisibilityWriter {
    /// Create a new visibility data writer at the given path.
    pub fn open<P: AsRef<Path>>(path: P, metadata: TartMetadata) -> Result<Self> {
        let attrs = metadata.to_attributes();
        let store = ZarrStore::open(path, "visibility", attrs)?;
        Ok(Self { store, metadata })
    }

    /// Append a single visibility block.
    pub fn append_block(&mut self, block: &VisibilityBlock) -> Result<()> {
        let encoded = block.encode()?;
        self.store.append_block(&encoded)
    }

    /// Returns the number of blocks written so far.
    pub fn num_blocks(&self) -> usize {
        self.store.num_blocks()
    }

    /// Returns a reference to the underlying Zarr store.
    pub fn store(&self) -> &ZarrStore {
        &self.store
    }

    /// Returns a reference to the metadata.
    pub fn metadata(&self) -> &TartMetadata {
        &self.metadata
    }

    /// Persist current attributes to disk.
    pub fn save_attributes(&self) -> Result<()> {
        self.store.save_attributes()
    }
}

/// Reader for visibility data blocks from a Zarr store.
pub struct VisibilityReader {
    store: ZarrStore,
    metadata: TartMetadata,
}

impl VisibilityReader {
    /// Open an existing visibility data store for reading.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let attrs = HashMap::new();
        let store = ZarrStore::open(path, "visibility", attrs)?;
        let metadata = TartMetadata::from_attributes(store.attributes())
            .map_err(|e| TartFileError::ZarrFormat(e))?;
        Ok(Self { store, metadata })
    }

    /// Returns the number of blocks in the store.
    pub fn num_blocks(&self) -> usize {
        self.store.num_blocks()
    }

    /// Read a single block by index.
    pub fn read_block(&self, index: usize) -> Result<VisibilityBlock> {
        let data = self.store.read_block(index)?;
        VisibilityBlock::decode(&data)
    }

    /// Read all blocks into memory.
    pub fn read_all_blocks(&self) -> Result<Vec<VisibilityBlock>> {
        self.store
            .iter_blocks()
            .map(|encoded| encoded.and_then(|d| VisibilityBlock::decode(&d)))
            .collect()
    }

    /// Iterate over blocks without loading all into memory.
    pub fn iter_blocks(&self) -> VisibilityBlockIter<'_> {
        VisibilityBlockIter {
            inner: self.store.iter_blocks(),
        }
    }

    /// Returns a reference to the parsed metadata.
    pub fn metadata(&self) -> &TartMetadata {
        &self.metadata
    }
}

/// Iterator over decoded visibility blocks.
pub struct VisibilityBlockIter<'a> {
    inner: crate::zarr_store::BlockIter<'a>,
}

impl<'a> Iterator for VisibilityBlockIter<'a> {
    type Item = Result<VisibilityBlock>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner
            .next()
            .map(|encoded| encoded.and_then(|d| VisibilityBlock::decode(&d)))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl ExactSizeIterator for VisibilityBlockIter<'_> {}

// ──────────────────────────────────────────────
//  Tests
// ──────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DataType;

    fn make_test_block() -> VisibilityBlock {
        // 3 antennas → 6 baselines, 2 channels → 12 elements
        let mut vis = Vec::new();
        for a1 in 0..3 {
            for a2 in a1..3 {
                for ch in 0..2 {
                    vis.push(VisibilityElement::new(
                        a1,
                        a2,
                        ch,
                        (a1 + a2) as f64 * 1.5,
                        (a1 + a2) as f64 * -0.5,
                    ));
                }
            }
        }
        VisibilityBlock::new(3000.0, 3, 2, vis)
    }

    #[test]
    fn test_encode_decode_roundtrip() {
        let block = make_test_block();
        let encoded = block.encode().unwrap();
        let decoded = VisibilityBlock::decode(&encoded).unwrap();

        assert!((decoded.timestamp - block.timestamp).abs() < 1e-9);
        assert_eq!(decoded.num_antennas, block.num_antennas);
        assert_eq!(decoded.num_channels, block.num_channels);
        assert_eq!(decoded.visibilities.len(), block.visibilities.len());

        for (v1, v2) in decoded.visibilities.iter().zip(block.visibilities.iter()) {
            assert_eq!(v1.antenna1, v2.antenna1);
            assert_eq!(v1.antenna2, v2.antenna2);
            assert_eq!(v1.channel, v2.channel);
            assert!((v1.visibility.re - v2.visibility.re).abs() < 1e-9);
            assert!((v1.visibility.im - v2.visibility.im).abs() < 1e-9);
        }
    }

    #[test]
    fn test_num_baselines() {
        assert_eq!(VisibilityBlock::num_baselines(3), 6);
        assert_eq!(VisibilityBlock::num_baselines(24), 300);
        assert_eq!(VisibilityBlock::num_baselines(1), 1);
    }

    #[test]
    fn test_write_then_read() {
        let dir = tempfile::tempdir().unwrap();
        let mut meta = TartMetadata::new(DataType::Visibility, 3);
        meta.num_channels = Some(2);

        let block = make_test_block();

        {
            let mut writer = VisibilityWriter::open(dir.path(), meta).unwrap();
            writer.append_block(&block).unwrap();
            assert_eq!(writer.num_blocks(), 1);
        }

        let reader = VisibilityReader::open(dir.path()).unwrap();
        assert_eq!(reader.num_blocks(), 1);

        let read_back = reader.read_block(0).unwrap();
        assert!((read_back.timestamp - 3000.0).abs() < 1e-9);
        assert_eq!(read_back.visibilities.len(), 12);

        // Verify first visibility
        let v = &read_back.visibilities[0];
        assert_eq!(v.antenna1, 0);
        assert_eq!(v.antenna2, 0);
        assert_eq!(v.channel, 0);
        assert!((v.visibility.re - 0.0).abs() < 1e-9);
    }
}
