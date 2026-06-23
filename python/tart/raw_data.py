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

"""TART raw data — voltage samples from the telescope ADC."""

from __future__ import annotations

import struct
from typing import Iterator, List, Optional

import numpy as np

from tart.tart_raw_data_pb2 import TartRawDataBlock as _ProtoBlock
from tart.types import (
    TartMetadata,
    _append_chunk,
    _count_chunks,
    _open_or_create_store,
    _read_chunk,
)

ARRAY_NAME = "raw_data"
DATA_TYPE = "tart_raw_data"


class TartRawDataBlock:
    """A single integration of TART raw voltage data.

    Parameters
    ----------
    timestamp : float
        Unix timestamp with fractional precision.
    data : np.ndarray
        Complex I/Q samples, shape ``(num_antennas, num_samples)``,
        dtype ``np.complex64``.
    """

    __slots__ = ("timestamp", "num_antennas", "num_samples", "data")

    def __init__(
        self,
        timestamp: float,
        data: np.ndarray,
    ):
        if data.dtype != np.complex64:
            data = data.astype(np.complex64)
        if data.ndim != 2:
            raise ValueError("data must be 2-D (antennas × samples)")

        self.timestamp = float(timestamp)
        self.num_antennas = data.shape[0]
        self.num_samples = data.shape[1]
        self.data = data

    def encode(self) -> bytes:
        """Encode this block to protobuf bytes."""
        proto = _ProtoBlock()
        proto.timestamp = self.timestamp
        proto.num_antennas = self.num_antennas
        proto.num_samples = self.num_samples

        # Interleave real/imaginary as int32 little-endian
        n_vals = self.num_antennas * self.num_samples * 2
        buf = bytearray(n_vals * 4)
        offset = 0
        # Flatten numpy array row-major and pack
        flat = self.data.ravel()
        for c in flat:
            struct.pack_into("<i", buf, offset, int(round(c.real)))
            offset += 4
            struct.pack_into("<i", buf, offset, int(round(c.imag)))
            offset += 4
        proto.samples = bytes(buf)
        return proto.SerializeToString()

    @classmethod
    def decode(cls, wire: bytes) -> TartRawDataBlock:
        """Decode a block from protobuf bytes."""
        proto = _ProtoBlock()
        proto.ParseFromString(wire)

        n_ant = proto.num_antennas
        n_samp = proto.num_samples
        n_vals = n_ant * n_samp

        # Unpack interleaved int32 → complex64
        data = np.empty(n_vals, dtype=np.complex64)
        fmt = f"<{n_vals * 2}i"
        unpacked = struct.unpack_from(fmt, proto.samples, 0)
        re = np.array(unpacked[0::2], dtype=np.float32)
        im = np.array(unpacked[1::2], dtype=np.float32)
        data.real = re
        data.imag = im
        data = data.reshape(n_ant, n_samp)

        return cls(timestamp=proto.timestamp, data=data)

    def __repr__(self) -> str:
        return (
            f"TartRawDataBlock(t={self.timestamp:.3f}, "
            f"ants={self.num_antennas}, "
            f"samples={self.num_samples})"
        )


# ── Writer ────────────────────────────────────────


class TartRawDataWriter:
    """Writer for appending raw data blocks to a Zarr store.

    Parameters
    ----------
    path : str
        Directory path for the Zarr store.
    """

    def __init__(self, path: str):
        self._path = path
        self._meta = TartMetadata(DATA_TYPE, num_antennas=1)
        self._arr = _open_or_create_store(path, ARRAY_NAME, self._meta.to_attrs())

    # ── metadata convenience properties ──────────

    @property
    def telescope(self) -> Optional[str]:
        return self._meta.telescope

    @telescope.setter
    def telescope(self, value: Optional[str]):
        self._meta.telescope = value
        self._sync_attrs()

    @property
    def frequency_hz(self) -> Optional[float]:
        return self._meta.frequency_hz

    @frequency_hz.setter
    def frequency_hz(self, value: Optional[float]):
        self._meta.frequency_hz = value
        self._sync_attrs()

    @property
    def bandwidth_hz(self) -> Optional[float]:
        return self._meta.bandwidth_hz

    @bandwidth_hz.setter
    def bandwidth_hz(self, value: Optional[float]):
        self._meta.bandwidth_hz = value
        self._sync_attrs()

    @property
    def integration_time_s(self) -> Optional[float]:
        return self._meta.integration_time_s

    @integration_time_s.setter
    def integration_time_s(self, value: Optional[float]):
        self._meta.integration_time_s = value
        self._sync_attrs()

    @property
    def timestamp(self) -> Optional[str]:
        return self._meta.timestamp

    @timestamp.setter
    def timestamp(self, value: Optional[str]):
        self._meta.timestamp = value
        self._sync_attrs()

    def _sync_attrs(self):
        for k, v in self._meta.to_attrs().items():
            self._arr.attrs[k] = v

    # ── append ───────────────────────────────────

    def append_block(self, block: TartRawDataBlock) -> int:
        """Append a single raw data block. Returns the block index."""
        self._meta.num_antennas = block.num_antennas
        self._sync_attrs()
        wire = block.encode()
        return _append_chunk(self._arr, wire)

    @property
    def num_blocks(self) -> int:
        """Number of blocks written so far."""
        return _count_chunks(self._arr)

    def close(self):
        """Flush and close the store."""
        self._arr.store.close()


# ── Reader ────────────────────────────────────────


class TartRawDataReader:
    """Reader for raw data blocks from a Zarr store.

    Parameters
    ----------
    path : str
        Directory path to an existing Zarr store.
    """

    def __init__(self, path: str):
        import zarr

        self._path = path
        from zarr.storage import LocalStore

        root = zarr.open(LocalStore(path), mode="r", zarr_format=2)
        self._arr = root[ARRAY_NAME]
        self._meta = TartMetadata.from_attrs(dict(root.attrs))

    @property
    def num_blocks(self) -> int:
        return _count_chunks(self._arr)

    def read_block(self, index: int) -> TartRawDataBlock:
        return TartRawDataBlock.decode(_read_chunk(self._arr, index))

    def read_all_blocks(self) -> List[TartRawDataBlock]:
        return [self.read_block(i) for i in range(self.num_blocks)]

    def iter_blocks(self) -> Iterator[TartRawDataBlock]:
        for i in range(self.num_blocks):
            yield self.read_block(i)

    @property
    def metadata(self) -> TartMetadata:
        return self._meta

    def close(self):
        self._arr.store.close()
