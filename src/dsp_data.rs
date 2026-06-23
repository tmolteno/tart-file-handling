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

//! TART DSP Data – channelised (post-FFT) data.
//!
//! Each integration block contains the frequency-channelised complex
//! data for every antenna, stored as interleaved float32 real/imaginary
//! pairs packed into a protobuf `bytes` field.

use crate::error::Result;
use crate::types::{ComplexF32, TartMetadata};
use crate::zarr_store::ZarrStore;
use prost::Message;
use std::collections::HashMap;
use std::path::Path;

// Include the generated protobuf module in a sub-module to avoid
// name conflicts with the hand-written wrapper types.
mod dsp_proto {
    include!(concat!(env!("OUT_DIR"), "/tart_dsp_data.rs"));
}
use dsp_proto::TartDspDataBlock as TartDspDataBlockProto;

/// A single integration of TART DSP (channelised) data.
#[derive(Debug, Clone)]
pub struct TartDspDataBlock {
    /// Unix timestamp (seconds since epoch).
    pub timestamp: f64,
    /// Number of antennas.
    pub num_antennas: u32,
    /// Number of frequency channels per antenna.
    pub num_channels: u32,
    /// Number of time accumulations integrated.
    pub num_accumulations: u32,
    /// Channelised data indexed as `[antenna][channel]`.
    pub data: Vec<Vec<ComplexF32>>,
}

impl TartDspDataBlock {
    /// Create a new DSP data block.
    ///
    /// # Panics
    ///
    /// Panics if any antenna's channel vector has a different length.
    pub fn new(
        timestamp: f64,
        data: Vec<Vec<ComplexF32>>,
        num_accumulations: u32,
    ) -> Self {
        let num_antennas = data.len() as u32;
        let num_channels = data.first().map(|c| c.len() as u32).unwrap_or(0);
        Self {
            timestamp,
            num_antennas,
            num_channels,
            num_accumulations,
            data,
        }
    }

    /// Encode this block to protobuf bytes.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let value_count = (self.num_antennas * self.num_channels * 2) as usize;
        let mut buf = Vec::with_capacity(value_count * 4);

        for antenna_data in &self.data {
            for c in antenna_data {
                buf.extend_from_slice(&c.re.to_le_bytes());
                buf.extend_from_slice(&c.im.to_le_bytes());
            }
        }

        let block = TartDspDataBlockProto {
            timestamp: self.timestamp,
            num_antennas: self.num_antennas,
            num_channels: self.num_channels,
            num_accumulations: self.num_accumulations,
            data: buf,
        };
        Ok(block.encode_to_vec())
    }

    /// Decode a block from protobuf bytes.
    pub fn decode(data: &[u8]) -> Result<Self> {
        let block = TartDspDataBlockProto::decode(data)?;

        let expected_values = (block.num_antennas * block.num_channels * 2) as usize;
        let expected_bytes = expected_values * 4;
        if block.data.len() < expected_bytes {
            return Err(crate::error::TartFileError::DimensionMismatch(format!(
                "Expected {} bytes for {} antennas × {} channels × 2 (f32), got {}",
                expected_bytes, block.num_antennas, block.num_channels, block.data.len()
            )));
        }

        let mut data: Vec<Vec<ComplexF32>> = Vec::with_capacity(block.num_antennas as usize);
        let mut offset = 0usize;
        let channels_per_antenna = block.num_channels as usize;

        for _ in 0..block.num_antennas {
            let mut ant_data = Vec::with_capacity(channels_per_antenna);
            for _ in 0..channels_per_antenna {
                let re = f32::from_le_bytes(
                    block.data[offset..offset + 4].try_into().unwrap(),
                );
                let im = f32::from_le_bytes(
                    block.data[offset + 4..offset + 8].try_into().unwrap(),
                );
                ant_data.push(ComplexF32::new(re, im));
                offset += 8;
            }
            data.push(ant_data);
        }

        Ok(Self {
            timestamp: block.timestamp,
            num_antennas: block.num_antennas,
            num_channels: block.num_channels,
            num_accumulations: block.num_accumulations,
            data,
        })
    }
}

// ──────────────────────────────────────────────
//  High-level reader / writer
// ──────────────────────────────────────────────

/// Writer for appending DSP data blocks to a Zarr store.
pub struct TartDspDataWriter {
    store: ZarrStore,
    metadata: TartMetadata,
}

impl TartDspDataWriter {
    /// Create a new DSP data writer at the given path.
    pub fn open<P: AsRef<Path>>(path: P, metadata: TartMetadata) -> Result<Self> {
        let attrs = metadata.to_attributes();
        let store = ZarrStore::open(path, "dsp_data", attrs)?;
        Ok(Self { store, metadata })
    }

    /// Append a single DSP data block.
    pub fn append_block(&mut self, block: &TartDspDataBlock) -> Result<()> {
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

/// Reader for DSP data blocks from a Zarr store.
pub struct TartDspDataReader {
    store: ZarrStore,
    metadata: TartMetadata,
}

impl TartDspDataReader {
    /// Open an existing DSP data store for reading.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let attrs = HashMap::new();
        let store = ZarrStore::open(path, "dsp_data", attrs)?;
        let metadata = TartMetadata::from_attributes(store.attributes())
            .map_err(|e| crate::error::TartFileError::ZarrFormat(e))?;
        Ok(Self { store, metadata })
    }

    /// Returns the number of blocks in the store.
    pub fn num_blocks(&self) -> usize {
        self.store.num_blocks()
    }

    /// Read a single block by index.
    pub fn read_block(&self, index: usize) -> Result<TartDspDataBlock> {
        let data = self.store.read_block(index)?;
        TartDspDataBlock::decode(&data)
    }

    /// Read all blocks into memory.
    pub fn read_all_blocks(&self) -> Result<Vec<TartDspDataBlock>> {
        self.store
            .iter_blocks()
            .map(|encoded| encoded.and_then(|d| TartDspDataBlock::decode(&d)))
            .collect()
    }

    /// Iterate over blocks without loading all into memory.
    pub fn iter_blocks(&self) -> DspDataBlockIter<'_> {
        DspDataBlockIter {
            inner: self.store.iter_blocks(),
        }
    }

    /// Returns a reference to the parsed metadata.
    pub fn metadata(&self) -> &TartMetadata {
        &self.metadata
    }
}

/// Iterator over decoded DSP data blocks.
pub struct DspDataBlockIter<'a> {
    inner: crate::zarr_store::BlockIter<'a>,
}

impl<'a> Iterator for DspDataBlockIter<'a> {
    type Item = Result<TartDspDataBlock>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner
            .next()
            .map(|encoded| encoded.and_then(|d| TartDspDataBlock::decode(&d)))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl ExactSizeIterator for DspDataBlockIter<'_> {}

// ──────────────────────────────────────────────
//  Tests
// ──────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DataType;

    fn make_test_blocks() -> Vec<TartDspDataBlock> {
        vec![
            TartDspDataBlock::new(
                2000.0,
                vec![
                    vec![ComplexF32::new(0.5, -0.5), ComplexF32::new(1.0, 1.5)],
                    vec![ComplexF32::new(-0.5, 0.5), ComplexF32::new(-1.0, -1.5)],
                ],
                10,
            ),
            TartDspDataBlock::new(
                2001.0,
                vec![
                    vec![ComplexF32::new(2.0, 2.5), ComplexF32::new(3.0, 3.5)],
                    vec![ComplexF32::new(-2.0, -2.5), ComplexF32::new(-3.0, -3.5)],
                ],
                10,
            ),
        ]
    }

    #[test]
    fn test_encode_decode_roundtrip() {
        let blocks = make_test_blocks();
        for b in &blocks {
            let encoded = b.encode().unwrap();
            let decoded = TartDspDataBlock::decode(&encoded).unwrap();
            assert!((decoded.timestamp - b.timestamp).abs() < 1e-9);
            assert_eq!(decoded.num_antennas, b.num_antennas);
            assert_eq!(decoded.num_channels, b.num_channels);
            assert_eq!(decoded.num_accumulations, b.num_accumulations);
            for (a, b_s) in decoded.data.iter().zip(b.data.iter()) {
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
        let mut meta = TartMetadata::new(DataType::TartDspData, 2);
        meta.num_channels = Some(2);

        let blocks = make_test_blocks();

        {
            let mut writer = TartDspDataWriter::open(dir.path(), meta).unwrap();
            for b in &blocks {
                writer.append_block(b).unwrap();
            }
            assert_eq!(writer.num_blocks(), 2);
        }

        let reader = TartDspDataReader::open(dir.path()).unwrap();
        assert_eq!(reader.num_blocks(), 2);
        assert_eq!(reader.metadata().num_antennas, 2);
        assert_eq!(reader.metadata().num_channels, Some(2));

        let read_back = reader.read_all_blocks().unwrap();
        assert_eq!(read_back.len(), 2);
        assert!((read_back[1].timestamp - 2001.0).abs() < 1e-9);
    }
}
