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

"""TART DSP data — channelised (post-FFT) data."""

from __future__ import annotations

import struct
from typing import Iterator, List, Optional

import numpy as np

from tart.tart_dsp_data_pb2 import TartDspDataBlock as _ProtoBlock
from tart.types import (
    TartMetadata,
    _append_chunk,
    _count_chunks,
    _open_or_create_store,
    _read_chunk,
)

ARRAY_NAME = "dsp_data"
DATA_TYPE = "tart_dsp_data"


class TartDspDataBlock:
    """A single integration of TART DSP (channelised) data.

    Parameters
    ----------
    timestamp : float
        Unix timestamp with fractional precision.
    data : np.ndarray
        Complex channelised data, shape ``(num_antennas, num_channels)``,
        dtype ``np.complex64``.
    num_accumulations : int
        Number of time accumulations integrated into this block.
    """

    __slots__ = (
        "timestamp",
        "num_antennas",
        "num_channels",
        "num_accumulations",
        "data",
    )

    def __init__(
        self,
        timestamp: float,
        data: np.ndarray,
        num_accumulations: int = 1,
    ):
        if data.dtype != np.complex64:
            data = data.astype(np.complex64)
        if data.ndim != 2:
            raise ValueError("data must be 2-D (antennas × channels)")

        self.timestamp = float(timestamp)
        self.num_antennas = data.shape[0]
        self.num_channels = data.shape[1]
        self.num_accumulations = int(num_accumulations)
        self.data = data

    def encode(self) -> bytes:
        """Encode this block to protobuf bytes."""
        proto = _ProtoBlock()
        proto.timestamp = self.timestamp
        proto.num_antennas = self.num_antennas
        proto.num_channels = self.num_channels
        proto.num_accumulations = self.num_accumulations

        n_vals = self.num_antennas * self.num_channels * 2
        buf = bytearray(n_vals * 4)
        offset = 0
        flat = self.data.ravel()
        for c in flat:
            struct.pack_into("<f", buf, offset, c.real)
            offset += 4
            struct.pack_into("<f", buf, offset, c.imag)
            offset += 4
        proto.data = bytes(buf)
        return proto.SerializeToString()

    @classmethod
    def decode(cls, wire: bytes) -> TartDspDataBlock:
        """Decode a block from protobuf bytes."""
        proto = _ProtoBlock()
        proto.ParseFromString(wire)

        n_ant = proto.num_antennas
        n_ch = proto.num_channels
        n_vals = n_ant * n_ch

        data = np.empty(n_vals, dtype=np.complex64)
        fmt = f"<{n_vals * 2}f"
        unpacked = struct.unpack_from(fmt, proto.data, 0)
        re = np.array(unpacked[0::2], dtype=np.float32)
        im = np.array(unpacked[1::2], dtype=np.float32)
        data.real = re
        data.imag = im
        data = data.reshape(n_ant, n_ch)

        return cls(
            timestamp=proto.timestamp,
            data=data,
            num_accumulations=proto.num_accumulations,
        )

    def __repr__(self) -> str:
        return (
            f"TartDspDataBlock(t={self.timestamp:.3f}, "
            f"ants={self.num_antennas}, "
            f"channels={self.num_channels})"
        )


# ── Writer ────────────────────────────────────────


class TartDspDataWriter:
    """Writer for appending DSP data blocks to a Zarr store.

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
    def channel_width_hz(self) -> Optional[float]:
        return self._meta.channel_width_hz

    @channel_width_hz.setter
    def channel_width_hz(self, value: Optional[float]):
        self._meta.channel_width_hz = value
        self._sync_attrs()

    @property
    def num_channels(self) -> Optional[int]:
        return self._meta.num_channels

    @num_channels.setter
    def num_channels(self, value: Optional[int]):
        self._meta.num_channels = value
        self._sync_attrs()

    def _sync_attrs(self):
        for k, v in self._meta.to_attrs().items():
            self._arr.attrs[k] = v

    def append_block(self, block: TartDspDataBlock) -> int:
        """Append a single DSP data block. Returns the block index."""
        self._meta.num_antennas = block.num_antennas
        self._meta.num_channels = block.num_channels
        self._sync_attrs()
        wire = block.encode()
        return _append_chunk(self._arr, wire)

    @property
    def num_blocks(self) -> int:
        return _count_chunks(self._arr)

    def close(self):
        self._arr.store.close()


# ── Reader ────────────────────────────────────────


class TartDspDataReader:
    """Reader for DSP data blocks from a Zarr store.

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

    def read_block(self, index: int) -> TartDspDataBlock:
        return TartDspDataBlock.decode(_read_chunk(self._arr, index))

    def read_all_blocks(self) -> List[TartDspDataBlock]:
        return [self.read_block(i) for i in range(self.num_blocks)]

    def iter_blocks(self) -> Iterator[TartDspDataBlock]:
        for i in range(self.num_blocks):
            yield self.read_block(i)

    @property
    def metadata(self) -> TartMetadata:
        return self._meta

    def close(self):
        self._arr.store.close()
