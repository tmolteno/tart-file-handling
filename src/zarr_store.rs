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

//! A minimal Zarr v2 store implementation for TART data files.
//!
//! Zarr v2 organises data in a directory tree:
//!
//! ```text
//!  <root>/
//!    .zgroup          – JSON metadata for the root group
//!    <array_name>/
//!      .zarray        – JSON array metadata (shape, dtype, chunks, compressor, …)
//!      0.0            – chunk data (binary, possibly compressed)
//!      1.0
//!      …
//! ```
//!
//! This module implements just enough of the spec to read/write
//! sequences of protobuf-encoded blocks stored as a 1-D Zarr array
//! with one block per chunk.

use crate::error::{Result, TartFileError};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

// ──────────────────────────────────────────────
//  Zarr v2 metadata structures
// ──────────────────────────────────────────────

/// Zarr v2 `.zarray` metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ZarrayMetadata {
    /// Array shape (we use a 1-D array: `[num_blocks]`).
    shape: Vec<u64>,
    /// Chunk shape (we use `[1]` – one block per chunk).
    chunks: Vec<u64>,
    /// Data type – we use `|b1` (raw bytes) with variable-length chunks.
    dtype: String,
    /// Compression codec identifier (e.g. `"gzip"` or `null`).
    compressor: Option<CompressorConfig>,
    /// Fill value (we don't use this – all chunks are written explicitly).
    fill_value: Option<serde_json::Value>,
    /// Endianness of binary data.
    order: String,
    /// Dimension separators – we use `"."`.
    dimension_separator: Option<String>,
    /// Filters applied before compression (none for our use case).
    filters: Option<Vec<serde_json::Value>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CompressorConfig {
    id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    level: Option<u32>,
}

impl Default for ZarrayMetadata {
    fn default() -> Self {
        Self {
            shape: vec![0],
            chunks: vec![1],
            dtype: "|b1".to_string(),
            compressor: Some(CompressorConfig {
                id: "gzip".to_string(),
                level: Some(6),
            }),
            fill_value: None,
            order: "C".to_string(),
            dimension_separator: Some(".".to_string()),
            filters: None,
        }
    }
}

/// Zarr v2 `.zgroup` metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ZgroupMetadata {
    zarr_format: u32,
}

impl Default for ZgroupMetadata {
    fn default() -> Self {
        Self { zarr_format: 2 }
    }
}

/// Zarr v2 attributes (`.zattrs` at group or array level).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct Zattrs {
    #[serde(flatten)]
    attributes: HashMap<String, serde_json::Value>,
}

// ──────────────────────────────────────────────
//  ZarrStore – a filesystem-backed Zarr v2 store
// ──────────────────────────────────────────────

/// A Zarr v2 store backed by the local filesystem.
///
/// Manages a group directory with a single 1-D array of
/// protobuf-encoded blocks.  Each block is stored as one
/// independently compressed chunk.
pub struct ZarrStore {
    /// Root path of the Zarr store.
    root: PathBuf,
    /// Zarr group attributes (telescope metadata, etc.).
    attributes: HashMap<String, serde_json::Value>,
    /// Number of blocks (integrations) currently in the store.
    num_blocks: usize,
    /// Array name within the group.
    array_name: String,
    /// Whether compression is enabled.
    compression_enabled: bool,
    /// Whether the .zarray shape is dirty and needs a flush.
    shape_dirty: bool,
}

impl ZarrStore {
    /// Create or open a Zarr store at the given path.
    ///
    /// * `path`       – directory path for the store
    /// * `array_name` – name of the 1-D array within the group (e.g. `"blocks"`)
    /// * `attrs`      – group-level attributes to write when initialising
    ///
    /// If the store already exists, existing attributes are loaded
    /// and `attrs` is ignored.
    pub fn open<P: AsRef<Path>>(
        path: P,
        array_name: &str,
        attrs: HashMap<String, serde_json::Value>,
    ) -> Result<Self> {
        let root = path.as_ref().to_path_buf();
        let array_name = array_name.to_string();

        if root.join(".zgroup").exists() {
            // ── Open existing store ──────────────────────────
            let loaded_attrs = Self::load_attrs(&root)?;
            let num_blocks = Self::count_chunks(&root, &array_name);
            Ok(Self {
                root,
                attributes: loaded_attrs,
                num_blocks,
                array_name,
                compression_enabled: true,
                shape_dirty: false,
            })
        } else {
            // ── Initialise new store ─────────────────────────
            std::fs::create_dir_all(&root)?;
            std::fs::create_dir_all(root.join(&array_name))?;

            // Write .zgroup
            let group_meta = ZgroupMetadata::default();
            let group_json = serde_json::to_string(&group_meta)?;
            std::fs::write(root.join(".zgroup"), &group_json)?;

            // Write group .zattrs
            let zattrs = Zattrs {
                attributes: attrs.clone(),
            };
            let attrs_json = serde_json::to_string_pretty(&zattrs)?;
            std::fs::write(root.join(".zattrs"), &attrs_json)?;

            // Write array .zarray with zero-length shape
            let mut array_meta = ZarrayMetadata::default();
            array_meta.shape = vec![0];
            let array_json = serde_json::to_string_pretty(&array_meta)?;
            std::fs::write(root.join(&array_name).join(".zarray"), &array_json)?;

            Ok(Self {
                root,
                attributes: attrs,
                num_blocks: 0,
                array_name,
                compression_enabled: true,
                shape_dirty: false,
            })
        }
    }

    /// Flush pending metadata writes to disk.
    ///
    /// Writes the `.zarray` shape update if any blocks have been
    /// appended since the last flush.  Called automatically on
    /// [`Drop`].
    pub fn flush(&mut self) -> Result<()> {
        if self.shape_dirty {
            self.write_shape()?;
            self.shape_dirty = false;
        }
        Ok(())
    }

    /// Returns the Zarr store's root path.
    pub fn path(&self) -> &Path {
        &self.root
    }

    /// Returns the number of blocks currently stored.
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Returns a reference to the group attributes.
    pub fn attributes(&self) -> &HashMap<String, serde_json::Value> {
        &self.attributes
    }

    /// Returns a mutable reference to the group attributes.
    pub fn attributes_mut(&mut self) -> &mut HashMap<String, serde_json::Value> {
        &mut self.attributes
    }

    /// Persist any changes made to the attributes back to disk.
    pub fn save_attributes(&self) -> Result<()> {
        let zattrs = Zattrs {
            attributes: self.attributes.clone(),
        };
        let json = serde_json::to_string_pretty(&zattrs)?;
        std::fs::write(self.root.join(".zattrs"), &json)?;
        Ok(())
    }

    /// Append a single protobuf-encoded block.
    ///
    /// The block is serialised, optionally gzip-compressed, and written
    /// as chunk index `num_blocks` in the Zarr array.
    pub fn append_block(&mut self, encoded_block: &[u8]) -> Result<()> {
        let chunk_index = self.num_blocks;
        let chunk_data = if self.compression_enabled {
            Self::compress(encoded_block)?
        } else {
            encoded_block.to_vec()
        };

        // Chunk filename: e.g. "0.0", "1.0", ...
        let chunk_name = format!("{chunk_index}.0");
        let chunk_path = self.root.join(&self.array_name).join(&chunk_name);
        std::fs::write(&chunk_path, &chunk_data)?;

        self.num_blocks += 1;
        self.shape_dirty = true;

        Ok(())
    }

    /// Read a single protobuf-encoded block by index.
    pub fn read_block(&self, index: usize) -> Result<Vec<u8>> {
        if index >= self.num_blocks {
            return Err(TartFileError::BlockIndexOutOfRange {
                requested: index,
                max: self.num_blocks.saturating_sub(1),
            });
        }

        let chunk_name = format!("{index}.0");
        let chunk_path = self.root.join(&self.array_name).join(&chunk_name);
        let compressed = std::fs::read(&chunk_path)?;

        if self.compression_enabled {
            Self::decompress(&compressed)
        } else {
            Ok(compressed)
        }
    }

    /// Read all blocks, returning them in order.
    pub fn read_all_blocks(&self) -> Result<Vec<Vec<u8>>> {
        let mut blocks = Vec::with_capacity(self.num_blocks);
        for i in 0..self.num_blocks {
            blocks.push(self.read_block(i)?);
        }
        Ok(blocks)
    }

    /// Iterate over blocks without loading them all into memory.
    pub fn iter_blocks(&self) -> BlockIter<'_> {
        BlockIter {
            store: self,
            current: 0,
            end: self.num_blocks,
        }
    }

    // ── helpers ─────────────────────────────────

    fn load_attrs(root: &Path) -> Result<HashMap<String, serde_json::Value>> {
        let attrs_path = root.join(".zattrs");
        if attrs_path.exists() {
            let json = std::fs::read_to_string(attrs_path)?;
            let zattrs: Zattrs = serde_json::from_str(&json)?;
            Ok(zattrs.attributes)
        } else {
            Ok(HashMap::new())
        }
    }

    fn count_chunks(root: &Path, array_name: &str) -> usize {
        let array_dir = root.join(array_name);
        if !array_dir.is_dir() {
            return 0;
        }
        let mut count = 0usize;
        if let Ok(entries) = std::fs::read_dir(&array_dir) {
            for entry in entries.flatten() {
                let fname = entry.file_name();
                let name = fname.to_string_lossy();
                // Chunks are named "N.0" (no compression suffix when stored as raw gzip).
                if name.ends_with(".0") && name != ".zarray" {
                    if let Some(prefix) = name.strip_suffix(".0") {
                        if prefix.parse::<usize>().is_ok() {
                            count += 1;
                        }
                    }
                }
            }
        }
        count
    }

    /// Write shape metadata to `.zarray` (called by `flush`).
    fn write_shape(&self) -> Result<()> {
        let zarray_path = self.root.join(&self.array_name).join(".zarray");
        let json = std::fs::read_to_string(&zarray_path)?;
        let mut meta: ZarrayMetadata = serde_json::from_str(&json)?;
        meta.shape = vec![self.num_blocks as u64];
        let updated = serde_json::to_string_pretty(&meta)?;
        std::fs::write(&zarray_path, &updated)?;
        Ok(())
    }

    fn compress(data: &[u8]) -> Result<Vec<u8>> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data)?;
        Ok(encoder.finish()?)
    }

    fn decompress(data: &[u8]) -> Result<Vec<u8>> {
        let mut decoder = GzDecoder::new(data);
        // Estimate: gzip typically achieves 2-5× compression.
        // Allocating 4× the compressed size avoids reallocation.
        let estimate = data.len() * 4;
        let mut out = Vec::with_capacity(estimate.min(32 * 1024 * 1024)); // cap at 32 MiB to be safe
        decoder.read_to_end(&mut out)?;
        Ok(out)
    }
}

impl Drop for ZarrStore {
    fn drop(&mut self) {
        if self.shape_dirty {
            if let Err(e) = self.flush() {
                log::warn!("ZarrStore::drop failed to flush shape: {e}");
            }
        }
    }
}

// ──────────────────────────────────────────────
//  Block iterator
// ──────────────────────────────────────────────

/// An iterator over protobuf-encoded blocks in a Zarr store.
pub struct BlockIter<'a> {
    store: &'a ZarrStore,
    current: usize,
    end: usize,
}

impl<'a> Iterator for BlockIter<'a> {
    type Item = Result<Vec<u8>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current >= self.end {
            return None;
        }
        let result = self.store.read_block(self.current);
        self.current += 1;
        Some(result)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.end.saturating_sub(self.current);
        (remaining, Some(remaining))
    }
}

impl<'a> ExactSizeIterator for BlockIter<'a> {}

// ──────────────────────────────────────────────
//  Tests
// ──────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_create_and_append() {
        let dir = tempfile::tempdir().unwrap();
        let mut attrs = HashMap::new();
        attrs.insert(
            "telescope".to_string(),
            serde_json::Value::String("TART-3".to_string()),
        );

        let mut store = ZarrStore::open(dir.path(), "blocks", attrs).unwrap();
        assert_eq!(store.num_blocks(), 0);

        store.append_block(b"hello block 0").unwrap();
        store.append_block(b"hello block 1").unwrap();
        assert_eq!(store.num_blocks(), 2);

        let block0 = store.read_block(0).unwrap();
        assert_eq!(block0, b"hello block 0");

        let block1 = store.read_block(1).unwrap();
        assert_eq!(block1, b"hello block 1");
    }

    #[test]
    fn test_reopen_existing_store() {
        let dir = tempfile::tempdir().unwrap();
        let attrs = HashMap::new();

        {
            let mut store = ZarrStore::open(dir.path(), "blocks", attrs).unwrap();
            store.append_block(b"block a").unwrap();
            store.append_block(b"block b").unwrap();
        }
        // Re-open
        let store = ZarrStore::open(dir.path(), "blocks", HashMap::new()).unwrap();
        assert_eq!(store.num_blocks(), 2);
        assert_eq!(store.read_block(0).unwrap(), b"block a");
    }

    #[test]
    fn test_out_of_range() {
        let dir = tempfile::tempdir().unwrap();
        let store = ZarrStore::open(dir.path(), "blocks", HashMap::new()).unwrap();
        let err = store.read_block(0).unwrap_err();
        assert!(matches!(err, TartFileError::BlockIndexOutOfRange { .. }));
    }

    #[test]
    fn test_iter_all_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = ZarrStore::open(dir.path(), "blocks", HashMap::new()).unwrap();
        store.append_block(b"alpha").unwrap();
        store.append_block(b"beta").unwrap();
        store.append_block(b"gamma").unwrap();

        let blocks: Vec<_> = store.iter_blocks().collect::<Result<Vec<_>>>().unwrap();
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0], b"alpha");
        assert_eq!(blocks[1], b"beta");
        assert_eq!(blocks[2], b"gamma");
    }
}
