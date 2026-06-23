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

"""TART visibility data — correlated visibility measurements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional

from tart.tart_visibility_data_pb2 import VisibilityBlock as _ProtoBlock
from tart.tart_visibility_data_pb2 import VisibilityElement as _ProtoElement
from tart.types import (
    TartMetadata,
    _append_chunk,
    _count_chunks,
    _open_or_create_store,
    _read_chunk,
)

ARRAY_NAME = "visibility"
DATA_TYPE = "visibility"


@dataclass
class VisibilityElement:
    """A single visibility measurement on one baseline and channel."""

    antenna1: int
    antenna2: int
    channel: int
    real: float
    imag: float
    polarisation: int = 0
    weight: float = 1.0


class VisibilityBlock:
    """A single integration of correlated visibility data.

    Parameters
    ----------
    timestamp : float
        Unix timestamp with fractional precision.
    num_antennas : int
        Number of antennas in the array.
    num_channels : int
        Number of frequency channels.
    visibilities : list of VisibilityElement
        One element per baseline, channel, and polarisation.
    """

    __slots__ = ("timestamp", "num_antennas", "num_channels", "visibilities")

    def __init__(
        self,
        timestamp: float,
        num_antennas: int,
        num_channels: int,
        visibilities: List[VisibilityElement],
    ):
        self.timestamp = float(timestamp)
        self.num_antennas = int(num_antennas)
        self.num_channels = int(num_channels)
        self.visibilities = visibilities

    def encode(self) -> bytes:
        """Encode this block to protobuf bytes."""
        proto = _ProtoBlock()
        proto.timestamp = self.timestamp
        proto.num_antennas = self.num_antennas
        proto.num_channels = self.num_channels
        for v in self.visibilities:
            e = proto.visibilities.add()
            e.antenna1 = v.antenna1
            e.antenna2 = v.antenna2
            e.channel = v.channel
            e.real = v.real
            e.imag = v.imag
            e.polarisation = v.polarisation
            e.weight = v.weight
        return proto.SerializeToString()

    @classmethod
    def decode(cls, wire: bytes) -> VisibilityBlock:
        """Decode a block from protobuf bytes."""
        proto = _ProtoBlock()
        proto.ParseFromString(wire)
        vis = [
            VisibilityElement(
                antenna1=v.antenna1,
                antenna2=v.antenna2,
                channel=v.channel,
                real=v.real,
                imag=v.imag,
                polarisation=v.polarisation,
                weight=v.weight,
            )
            for v in proto.visibilities
        ]
        return cls(
            timestamp=proto.timestamp,
            num_antennas=proto.num_antennas,
            num_channels=proto.num_channels,
            visibilities=vis,
        )

    @staticmethod
    def num_baselines(num_antennas: int) -> int:
        """Number of baselines (including auto-correlations)."""
        return num_antennas * (num_antennas + 1) // 2

    def __repr__(self) -> str:
        return (
            f"VisibilityBlock(t={self.timestamp:.3f}, "
            f"ants={self.num_antennas}, "
            f"ch={self.num_channels}, "
            f"vis={len(self.visibilities)})"
        )


# ── Writer ────────────────────────────────────────


class VisibilityWriter:
    """Writer for appending visibility data blocks to a Zarr store.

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

    def append_block(self, block: VisibilityBlock) -> int:
        """Append a single visibility block. Returns the block index."""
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


class VisibilityReader:
    """Reader for visibility data blocks from a Zarr store.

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

    def read_block(self, index: int) -> VisibilityBlock:
        return VisibilityBlock.decode(_read_chunk(self._arr, index))

    def read_all_blocks(self) -> List[VisibilityBlock]:
        return [self.read_block(i) for i in range(self.num_blocks)]

    def iter_blocks(self) -> Iterator[VisibilityBlock]:
        for i in range(self.num_blocks):
            yield self.read_block(i)

    @property
    def metadata(self) -> TartMetadata:
        return self._meta

    def close(self):
        self._arr.store.close()
