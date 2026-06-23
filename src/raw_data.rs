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

//! TART Raw Data – voltage samples from the telescope ADC.
//!
//! Each integration block contains raw I/Q samples for every antenna,
//! stored as interleaved int32 real/imaginary pairs packed into a
//! protobuf `bytes` field.

use crate::error::Result;
use crate::types::{ComplexF32, TartMetadata};
use crate::zarr_store::ZarrStore;
use prost::Message;
use std::collections::HashMap;
use std::path::Path;

// Include the generated protobuf module in a sub-module to avoid
// name conflicts with the hand-written wrapper types.
mod raw_proto {
    include!(concat!(env!("OUT_DIR"), "/tart_raw_data.rs"));
}
use raw_proto::TartRawDataBlock as TartRawDataBlockProto;

/// A single integration of TART raw voltage data.
#[derive(Debug, Clone)]
pub struct TartRawDataBlock {
    /// Unix timestamp (seconds since epoch).
    pub timestamp: f64,
    /// Number of antennas.
    pub num_antennas: u32,
    /// Number of time samples per antenna.
    pub num_samples: u32,
    /// Raw samples indexed as `[antenna][sample]`.
    ///
    /// Each element is a complex value with `re` and `im` fields.
    pub samples: Vec<Vec<ComplexF32>>,
}

impl TartRawDataBlock {
    /// Create a new raw data block from antenna samples.
    pub fn new(timestamp: f64, samples: Vec<Vec<ComplexF32>>) -> Self {
        let num_antennas = samples.len() as u32;
        let num_samples = samples.first().map(|s| s.len() as u32).unwrap_or(0);
        Self {
            timestamp,
            num_antennas,
            num_samples,
            samples,
        }
    }

    /// Encode this block to protobuf bytes.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let sample_count = (self.num_antennas * self.num_samples * 2) as usize;
        let mut buf = Vec::with_capacity(sample_count * 4);

        for antenna_samples in &self.samples {
            for c in antenna_samples {
                buf.extend_from_slice(&(c.re as i32).to_le_bytes());
                buf.extend_from_slice(&(c.im as i32).to_le_bytes());
            }
        }

        let block = TartRawDataBlockProto {
            timestamp: self.timestamp,
            num_antennas: self.num_antennas,
            num_samples: self.num_samples,
            samples: buf,
        };
        Ok(block.encode_to_vec())
    }

    /// Decode a block from protobuf bytes.
    pub fn decode(data: &[u8]) -> Result<Self> {
        let block = TartRawDataBlockProto::decode(data)?;

        let total_values = (block.num_antennas * block.num_samples * 2) as usize;
        if block.samples.len() < total_values * 4 {
            return Err(crate::error::TartFileError::DimensionMismatch(format!(
                "Expected {} bytes for {} antennas × {} samples × 2 (i32), got {}",
                total_values * 4,
                block.num_antennas,
                block.num_samples,
                block.samples.len()
            )));
        }

        let mut samples: Vec<Vec<ComplexF32>> = Vec::with_capacity(block.num_antennas as usize);
        let mut offset = 0usize;
        let samples_per_antenna = block.num_samples as usize;

        for _ in 0..block.num_antennas {
            let mut antenna_samples = Vec::with_capacity(samples_per_antenna);
            for _ in 0..samples_per_antenna {
                let re = i32::from_le_bytes(
                    block.samples[offset..offset + 4].try_into().unwrap(),
                );
                let im = i32::from_le_bytes(
                    block.samples[offset + 4..offset + 8].try_into().unwrap(),
                );
                antenna_samples.push(ComplexF32::new(re as f32, im as f32));
                offset += 8;
            }
            samples.push(antenna_samples);
        }

        Ok(Self {
            timestamp: block.timestamp,
            num_antennas: block.num_antennas,
            num_samples: block.num_samples,
            samples,
        })
    }
}

// ──────────────────────────────────────────────
//  High-level reader / writer
// ──────────────────────────────────────────────

/// Writer for appending raw data blocks to a Zarr store.
pub struct TartRawDataWriter {
    store: ZarrStore,
    metadata: TartMetadata,
}

impl TartRawDataWriter {
    /// Create a new raw data writer at the given path.
    ///
    /// If the store already exists, it is opened and new blocks are appended.
    pub fn open<P: AsRef<Path>>(path: P, metadata: TartMetadata) -> Result<Self> {
        let attrs = metadata.to_attributes();
        let store = ZarrStore::open(path, "raw_data", attrs)?;
        Ok(Self { store, metadata })
    }

    /// Append a single raw data block.
    pub fn append_block(&mut self, block: &TartRawDataBlock) -> Result<()> {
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

    /// Consume the writer and return the underlying store path.
    pub fn close(self) -> std::path::PathBuf {
        self.store.path().to_path_buf()
    }
}

/// Reader for raw data blocks from a Zarr store.
pub struct TartRawDataReader {
    store: ZarrStore,
    metadata: TartMetadata,
}

impl TartRawDataReader {
    /// Open an existing raw data store for reading.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let attrs = HashMap::new(); // loaded from disk by ZarrStore
        let store = ZarrStore::open(path, "raw_data", attrs)?;
        let metadata = TartMetadata::from_attributes(store.attributes())
            .map_err(|e| crate::error::TartFileError::ZarrFormat(e))?;
        Ok(Self { store, metadata })
    }

    /// Returns the number of blocks in the store.
    pub fn num_blocks(&self) -> usize {
        self.store.num_blocks()
    }

    /// Read a single block by index.
    pub fn read_block(&self, index: usize) -> Result<TartRawDataBlock> {
        let data = self.store.read_block(index)?;
        TartRawDataBlock::decode(&data)
    }

    /// Read all blocks into memory.
    pub fn read_all_blocks(&self) -> Result<Vec<TartRawDataBlock>> {
        self.store
            .iter_blocks()
            .map(|encoded| encoded.and_then(|d| TartRawDataBlock::decode(&d)))
            .collect()
    }

    /// Iterate over blocks without loading all into memory.
    pub fn iter_blocks(&self) -> RawDataBlockIter<'_> {
        RawDataBlockIter {
            inner: self.store.iter_blocks(),
        }
    }

    /// Returns a reference to the parsed metadata.
    pub fn metadata(&self) -> &TartMetadata {
        &self.metadata
    }
}

/// Iterator over decoded raw data blocks.
pub struct RawDataBlockIter<'a> {
    inner: crate::zarr_store::BlockIter<'a>,
}

impl<'a> Iterator for RawDataBlockIter<'a> {
    type Item = Result<TartRawDataBlock>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner
            .next()
            .map(|encoded| encoded.and_then(|d| TartRawDataBlock::decode(&d)))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl ExactSizeIterator for RawDataBlockIter<'_> {}

// ──────────────────────────────────────────────
//  Tests
// ──────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DataType;

    fn make_test_blocks() -> Vec<TartRawDataBlock> {
        vec![
            TartRawDataBlock::new(
                1000.0,
                vec![
                    vec![ComplexF32::new(1.0, 2.0), ComplexF32::new(3.0, 4.0)],
                    vec![ComplexF32::new(5.0, 6.0), ComplexF32::new(7.0, 8.0)],
                ],
            ),
            TartRawDataBlock::new(
                1001.0,
                vec![
                    vec![ComplexF32::new(9.0, 10.0), ComplexF32::new(11.0, 12.0)],
                    vec![ComplexF32::new(13.0, 14.0), ComplexF32::new(15.0, 16.0)],
                ],
            ),
        ]
    }

    #[test]
    fn test_encode_decode_roundtrip() {
        let blocks = make_test_blocks();
        for b in &blocks {
            let encoded = b.encode().unwrap();
            let decoded = TartRawDataBlock::decode(&encoded).unwrap();
            assert!((decoded.timestamp - b.timestamp).abs() < 1e-9);
            assert_eq!(decoded.num_antennas, b.num_antennas);
            assert_eq!(decoded.num_samples, b.num_samples);
            assert_eq!(decoded.samples.len(), b.samples.len());
            for (a, b_s) in decoded.samples.iter().zip(b.samples.iter()) {
                for (c1, c2) in a.iter().zip(b_s.iter()) {
                    assert!((c1.re - c2.re).abs() < 1e-6);
                    assert!((c1.im - c2.im).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn test_write_then_read() {
        let dir = tempfile::tempdir().unwrap();
        let meta = TartMetadata::new(DataType::TartRawData, 2);

        let blocks = make_test_blocks();

        // Write
        {
            let mut writer = TartRawDataWriter::open(dir.path(), meta).unwrap();
            for b in &blocks {
                writer.append_block(b).unwrap();
            }
            assert_eq!(writer.num_blocks(), 2);
        }

        // Read
        let reader = TartRawDataReader::open(dir.path()).unwrap();
        assert_eq!(reader.num_blocks(), 2);
        assert_eq!(reader.metadata().num_antennas, 2);

        let read_back = reader.read_all_blocks().unwrap();
        assert_eq!(read_back.len(), 2);
        for (original, decoded) in blocks.iter().zip(read_back.iter()) {
            assert!((decoded.timestamp - original.timestamp).abs() < 1e-9);
            assert_eq!(decoded.samples[0][0], original.samples[0][0]);
        }
    }

    #[test]
    fn test_iter_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let meta = TartMetadata::new(DataType::TartRawData, 2);
        let blocks = make_test_blocks();

        {
            let mut writer = TartRawDataWriter::open(dir.path(), meta).unwrap();
            for b in &blocks {
                writer.append_block(b).unwrap();
            }
        }

        let reader = TartRawDataReader::open(dir.path()).unwrap();
        let collected: Vec<_> = reader.iter_blocks().collect::<Result<Vec<_>>>().unwrap();
        assert_eq!(collected.len(), 2);
        assert!((collected[1].timestamp - 1001.0).abs() < 1e-9);
    }
}
