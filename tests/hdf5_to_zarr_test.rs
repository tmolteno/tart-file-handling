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

//! Integration test: read a real TART `.hdf5` raw data file,
//! convert it to `tart_raw_data` Zarr format, then read it back
//! and verify correctness.

use tart_file_handling::hdf5_raw_data::{convert_hdf5_to_zarr, Hdf5ConvertOptions};
use tart_file_handling::raw_data::TartRawDataReader;
use std::path::PathBuf;

/// Path to the test data file relative to the project root.
fn test_hdf5_path() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("test_data");
    p.push("mu-udm-raw.hdf");
    p
}

#[test]
fn test_convert_real_tart_hdf5_to_zarr() {
    let hdf5_path = test_hdf5_path();
    assert!(
        hdf5_path.exists(),
        "test data file not found: {}",
        hdf5_path.display()
    );

    let tmp_dir = tempfile::tempdir().expect("create temp dir");
    let output_dir = tmp_dir.path().join("observation");

    // ── Convert ──────────────────────────────────

    // Use small blocks (8192 samples each) so we get multiple blocks.
    let opts = Hdf5ConvertOptions {
        samples_per_block: Some(8192),
        bipolar: true,
    };

    let writer = convert_hdf5_to_zarr(
        hdf5_path.to_str().expect("path to str"),
        &output_dir,
        opts,
    )
    .expect("convert_hdf5_to_zarr");

    let num_blocks_written = writer.num_blocks();
    assert!(num_blocks_written > 0, "expected at least one block");

    // ── Read back and verify ─────────────────────

    let reader = TartRawDataReader::open(&output_dir)
        .expect("open zarr reader");

    assert_eq!(reader.num_blocks(), num_blocks_written);

    let meta = reader.metadata();
    println!(
        "Telescope:   {:?}",
        meta.telescope
    );
    println!(
        "Timestamp:   {:?}",
        meta.timestamp
    );
    println!(
        "Frequency:   {:?} Hz",
        meta.frequency_hz
    );
    println!(
        "Bandwidth:   {:?} Hz",
        meta.bandwidth_hz
    );
    println!(
        "Num antennas: {}",
        meta.num_antennas
    );

    // Verify metadata
    assert!(meta.telescope.is_some(), "telescope should be set");
    assert!(meta.timestamp.is_some(), "timestamp should be set");
    assert!(meta.frequency_hz.is_some(), "frequency should be set");
    assert!(meta.bandwidth_hz.is_some(), "bandwidth should be set");
    assert!(meta.num_antennas > 0, "num_antennas should be > 0");

    // Read the first block and verify structure
    let block = reader.read_block(0).expect("read block 0");
    assert_eq!(block.num_antennas, meta.num_antennas);
    assert_eq!(block.samples.len(), meta.num_antennas as usize);

    // Every antenna should have the configured number of samples
    for (i, ant_samples) in block.samples.iter().enumerate() {
        assert_eq!(
            ant_samples.len(),
            8192,
            "antenna {i}: expected 8192 samples (block size)"
        );
    }

    // Read all blocks via iterator and check totals
    let all_blocks: Vec<_> = reader
        .iter_blocks()
        .collect::<tart_file_handling::error::Result<Vec<_>>>()
        .expect("iterate all blocks");

    assert_eq!(all_blocks.len(), num_blocks_written);

    let total_samples: usize = all_blocks
        .iter()
        .map(|b| b.num_samples as usize)
        .sum();

    println!("Total samples across all blocks: {total_samples}");
    assert!(total_samples > 0, "should have total samples > 0");
}

#[test]
fn test_convert_too_small_block_size_creates_many_blocks() {
    let hdf5_path = test_hdf5_path();
    if !hdf5_path.exists() {
        eprintln!("Skipping: test data not found");
        return;
    }

    let tmp_dir = tempfile::tempdir().expect("create temp dir");
    let output_dir = tmp_dir.path().join("observation_many");

    let opts = Hdf5ConvertOptions {
        samples_per_block: Some(256),
        bipolar: true,
    };

    let _writer = convert_hdf5_to_zarr(
        hdf5_path.to_str().expect("path to str"),
        &output_dir,
        opts,
    )
    .expect("convert");

    let reader = TartRawDataReader::open(&output_dir).expect("open reader");

    // With 256 samples/block, we should get many blocks
    let n_blocks = reader.num_blocks();
    println!("Number of blocks with 256 samples/block: {n_blocks}");
    assert!(n_blocks > 1, "expected multiple blocks");

    // Verify all blocks have the same number of antennas
    for i in 0..n_blocks {
        let block = reader.read_block(i).expect("read block");
        assert_eq!(
            block.num_antennas, reader.metadata().num_antennas,
            "block {i}: antenna count mismatch"
        );
    }
}

#[test]
fn test_convert_all_samples_in_one_block() {
    let hdf5_path = test_hdf5_path();
    if !hdf5_path.exists() {
        eprintln!("Skipping: test data not found");
        return;
    }

    let tmp_dir = tempfile::tempdir().expect("create temp dir");
    let output_dir = tmp_dir.path().join("observation_single");

    // Default: all samples in one block
    let opts = Hdf5ConvertOptions::default();

    let _writer = convert_hdf5_to_zarr(
        hdf5_path.to_str().expect("path to str"),
        &output_dir,
        opts,
    )
    .expect("convert");

    let reader = TartRawDataReader::open(&output_dir).expect("open reader");

    // With default options, everything goes into a single block
    assert_eq!(reader.num_blocks(), 1);

    let block = reader.read_block(0).expect("read block");
    println!(
        "Single block: {} antennas, {} samples each",
        block.num_antennas,
        block.num_samples
    );
    assert!(block.num_samples > 0);
}

#[test]
fn test_sample_values_are_bipolar() {
    let hdf5_path = test_hdf5_path();
    if !hdf5_path.exists() {
        eprintln!("Skipping: test data not found");
        return;
    }

    let tmp_dir = tempfile::tempdir().expect("create temp dir");
    let output_dir = tmp_dir.path().join("observation_bipolar");

    let opts = Hdf5ConvertOptions {
        samples_per_block: Some(1024),
        bipolar: true,
    };

    convert_hdf5_to_zarr(
        hdf5_path.to_str().expect("path to str"),
        &output_dir,
        opts,
    )
    .expect("convert");

    let reader = TartRawDataReader::open(&output_dir).expect("open reader");
    let block = reader.read_block(0).expect("read block");

    // All real parts should be -1.0 or +1.0 (bipolar), imag parts should be 0.0
    for ant_samples in &block.samples {
        for sample in ant_samples {
            assert!(
                (sample.re - 1.0).abs() < 1e-6 || (sample.re + 1.0).abs() < 1e-6,
                "sample should be ±1.0, got {}",
                sample.re
            );
            assert!((sample.im - 0.0).abs() < 1e-6, "imaginary part should be 0.0");
        }
    }
}

#[test]
fn test_convert_with_unipolar_option() {
    let hdf5_path = test_hdf5_path();
    if !hdf5_path.exists() {
        eprintln!("Skipping: test data not found");
        return;
    }

    let tmp_dir = tempfile::tempdir().expect("create temp dir");
    let output_dir = tmp_dir.path().join("observation_unipolar");

    let opts = Hdf5ConvertOptions {
        samples_per_block: Some(1024),
        bipolar: false,
    };

    convert_hdf5_to_zarr(
        hdf5_path.to_str().expect("path to str"),
        &output_dir,
        opts,
    )
    .expect("convert");

    let reader = TartRawDataReader::open(&output_dir).expect("open reader");
    let block = reader.read_block(0).expect("read block");

    // All real parts should be 0.0 or 1.0 (unipolar), imag parts should be 0.0
    for ant_samples in &block.samples {
        for sample in ant_samples {
            assert!(
                (sample.re - 0.0).abs() < 1e-6 || (sample.re - 1.0).abs() < 1e-6,
                "sample should be 0.0 or 1.0, got {}",
                sample.re
            );
        }
    }
}
