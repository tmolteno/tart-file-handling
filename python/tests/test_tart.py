# Copyright (C) 2026 Tim Molteno <tim@elec.ac.nz>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Tests for the TART Python client."""

import os
import tempfile

import numpy as np
import pytest

from tart.dsp_data import (
    TartDspDataBlock,
    TartDspDataReader,
    TartDspDataWriter,
)
from tart.raw_data import (
    TartRawDataBlock,
    TartRawDataReader,
    TartRawDataWriter,
)
from tart.visibility import (
    VisibilityBlock,
    VisibilityElement,
    VisibilityReader,
    VisibilityWriter,
)

# ── Raw data tests ────────────────────────────────


class TestRawData:
    def test_encode_decode_roundtrip(self):
        data = np.zeros((2, 100), dtype=np.complex64)
        data[0, :] = np.arange(100, dtype=np.float32) + 1j * np.arange(100, 50, -0.5)
        data[1, :] = np.arange(100, dtype=np.float32) * 2 - 10j

        block = TartRawDataBlock(timestamp=1_234_567_890.0, data=data)
        assert block.num_antennas == 2
        assert block.num_samples == 100

        wire = block.encode()
        decoded = TartRawDataBlock.decode(wire)

        assert decoded.timestamp == pytest.approx(1_234_567_890.0)
        assert decoded.num_antennas == 2
        assert decoded.num_samples == 100
        np.testing.assert_array_almost_equal(decoded.data.real, data.real, decimal=0)
        np.testing.assert_array_almost_equal(decoded.data.imag, data.imag, decimal=0)

    def test_write_then_read(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "obs")

            data = np.zeros((3, 50), dtype=np.complex64)
            data[0, :] = 1.0 + 0j
            data[1, :] = -1.0 + 0j
            data[2, :] = 0.0 + 1j

            # Write
            writer = TartRawDataWriter(path)
            writer.telescope = "TART-3"
            writer.frequency_hz = 1.42e9
            writer.append_block(TartRawDataBlock(1000.0, data))
            writer.append_block(TartRawDataBlock(1001.0, data * 2))
            writer.close()

            # Read
            reader = TartRawDataReader(path)
            assert reader.num_blocks == 2
            assert reader.metadata.telescope == "TART-3"
            assert reader.metadata.frequency_hz == pytest.approx(1.42e9)

            block0 = reader.read_block(0)
            assert block0.timestamp == pytest.approx(1000.0)
            assert block0.num_antennas == 3
            assert block0.num_samples == 50

            block1 = reader.read_block(1)
            assert block1.timestamp == pytest.approx(1001.0)

            all_blocks = reader.read_all_blocks()
            assert len(all_blocks) == 2

            it_blocks = list(reader.iter_blocks())
            assert len(it_blocks) == 2

            reader.close()

    def test_reader_blocks_iteration(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "obs")

            data = np.zeros((2, 10), dtype=np.complex64)
            writer = TartRawDataWriter(path)
            for i in range(5):
                writer.append_block(TartRawDataBlock(float(i), data))
            writer.close()

            reader = TartRawDataReader(path)
            assert reader.num_blocks == 5
            blocks = list(reader.iter_blocks())
            assert len(blocks) == 5
            for i, b in enumerate(blocks):
                assert b.timestamp == pytest.approx(float(i))
            reader.close()


# ── DSP data tests ────────────────────────────────


class TestDspData:
    def test_encode_decode_roundtrip(self):
        data = np.zeros((2, 16), dtype=np.complex64)
        data[0, :] = np.cos(np.linspace(0, 2 * np.pi, 16)) + 1j * np.sin(
            np.linspace(0, 2 * np.pi, 16)
        )
        data[1, :] = data[0, :] * 2.0

        block = TartDspDataBlock(timestamp=2000.0, data=data, num_accumulations=10)
        assert block.num_antennas == 2
        assert block.num_channels == 16

        wire = block.encode()
        decoded = TartDspDataBlock.decode(wire)

        assert decoded.timestamp == pytest.approx(2000.0)
        assert decoded.num_accumulations == 10
        np.testing.assert_array_almost_equal(decoded.data.real, data.real, decimal=5)
        np.testing.assert_array_almost_equal(decoded.data.imag, data.imag, decimal=5)

    def test_write_then_read(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "dsp_obs")

            data = np.zeros((3, 8), dtype=np.complex64)
            for i in range(3):
                data[i, :] = (i + 1) * (1 + 1j)

            writer = TartDspDataWriter(path)
            writer.telescope = "TART-3"
            writer.channel_width_hz = 19531.25
            writer.append_block(TartDspDataBlock(3000.0, data))
            writer.close()

            reader = TartDspDataReader(path)
            assert reader.num_blocks == 1
            assert reader.metadata.num_channels == 8
            assert reader.metadata.channel_width_hz == pytest.approx(19531.25)

            block = reader.read_block(0)
            assert block.num_antennas == 3
            assert block.num_channels == 8

            reader.close()


# ── Visibility tests ──────────────────────────────


class TestVisibility:
    def test_encode_decode_roundtrip(self):
        vis = [
            VisibilityElement(0, 0, 0, 1.0, 0.0),
            VisibilityElement(0, 1, 0, 0.5, 0.1, weight=2.0),
            VisibilityElement(1, 1, 0, 0.2, 0.3),
        ]
        block = VisibilityBlock(4000.0, 2, 1, vis)

        wire = block.encode()
        decoded = VisibilityBlock.decode(wire)

        assert decoded.timestamp == pytest.approx(4000.0)
        assert decoded.num_antennas == 2
        assert decoded.num_channels == 1
        assert len(decoded.visibilities) == 3
        assert decoded.visibilities[1].weight == pytest.approx(2.0)
        assert decoded.visibilities[1].real == pytest.approx(0.5)

    def test_num_baselines(self):
        assert VisibilityBlock.num_baselines(3) == 6
        assert VisibilityBlock.num_baselines(24) == 300
        assert VisibilityBlock.num_baselines(1) == 1

    def test_write_then_read(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "vis_obs")

            vis = [
                VisibilityElement(a1, a2, ch, float(a1 + a2), float(a1 - a2))
                for a1 in range(3)
                for a2 in range(a1, 3)
                for ch in range(2)
            ]
            block = VisibilityBlock(5000.0, 3, 2, vis)

            writer = VisibilityWriter(path)
            writer.telescope = "TART-3"
            writer.append_block(block)
            writer.close()

            reader = VisibilityReader(path)
            assert reader.num_blocks == 1
            assert reader.metadata.num_channels == 2

            decoded = reader.read_block(0)
            assert len(decoded.visibilities) == len(vis)
            assert decoded.visibilities[0].antenna1 == 0
            assert decoded.visibilities[0].antenna2 == 0

            reader.close()


# ── Interop: Rust writes, Python reads ────────────


class TestRustPythonInterop:
    """Verify that Rust-produced zarr files are readable by Python."""

    def test_read_rust_zarr(self):
        """If a Rust-generated zarr exists, read it."""
        # This test exists for manual interop testing.
        # In CI, the Rust zarr output directory can be provided
        # via TART_RUST_ZARR_DIR env var.
        rust_dir = os.environ.get("TART_RUST_ZARR_DIR")
        if rust_dir is None:
            pytest.skip("TART_RUST_ZARR_DIR not set")

        reader = TartRawDataReader(rust_dir)
        assert reader.num_blocks > 0
        block = reader.read_block(0)
        assert block.num_antennas > 0
        reader.close()
