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

"""Common types and metadata shared across all TART data formats."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

# zarr v3 moved compressors to numcodecs
import numcodecs
import zarr

# ── Zarr attribute keys ───────────────────────────

ATTR_DATA_TYPE = "data_type"
ATTR_VERSION = "version"
ATTR_TELESCOPE = "telescope"
ATTR_FREQUENCY_HZ = "frequency_hz"
ATTR_BANDWIDTH_HZ = "bandwidth_hz"
ATTR_INTEGRATION_TIME_S = "integration_time_s"
ATTR_NUM_ANTENNAS = "num_antennas"
ATTR_NUM_CHANNELS = "num_channels"
ATTR_CHANNEL_WIDTH_HZ = "channel_width_hz"
ATTR_TIMESTAMP = "timestamp"

# ── Metadata ─────────────────────────────────────


class TartMetadata:
    """Group-level metadata stored in Zarr `.zattrs`."""

    __slots__ = (
        "data_type",
        "version",
        "telescope",
        "frequency_hz",
        "bandwidth_hz",
        "integration_time_s",
        "num_antennas",
        "num_channels",
        "channel_width_hz",
        "timestamp",
        "_extra",
    )

    def __init__(
        self,
        data_type: str,
        num_antennas: int,
        *,
        version: str = "0.1.0",
        telescope: Optional[str] = None,
        frequency_hz: Optional[float] = None,
        bandwidth_hz: Optional[float] = None,
        integration_time_s: Optional[float] = None,
        num_channels: Optional[int] = None,
        channel_width_hz: Optional[float] = None,
        timestamp: Optional[str] = None,
        **extra,
    ):
        self.data_type = data_type
        self.num_antennas = num_antennas
        self.version = version
        self.telescope = telescope
        self.frequency_hz = frequency_hz
        self.bandwidth_hz = bandwidth_hz
        self.integration_time_s = integration_time_s
        self.num_channels = num_channels
        self.channel_width_hz = channel_width_hz
        self.timestamp = timestamp
        self._extra = extra

    def to_attrs(self) -> Dict[str, Any]:
        attrs = {
            ATTR_DATA_TYPE: self.data_type,
            ATTR_VERSION: self.version,
            ATTR_NUM_ANTENNAS: self.num_antennas,
        }
        if self.telescope is not None:
            attrs[ATTR_TELESCOPE] = self.telescope
        if self.frequency_hz is not None:
            attrs[ATTR_FREQUENCY_HZ] = self.frequency_hz
        if self.bandwidth_hz is not None:
            attrs[ATTR_BANDWIDTH_HZ] = self.bandwidth_hz
        if self.integration_time_s is not None:
            attrs[ATTR_INTEGRATION_TIME_S] = self.integration_time_s
        if self.num_channels is not None:
            attrs[ATTR_NUM_CHANNELS] = self.num_channels
        if self.channel_width_hz is not None:
            attrs[ATTR_CHANNEL_WIDTH_HZ] = self.channel_width_hz
        if self.timestamp is not None:
            attrs[ATTR_TIMESTAMP] = self.timestamp
        attrs.update(self._extra)
        return attrs

    @classmethod
    def from_attrs(cls, attrs: Dict[str, Any]) -> TartMetadata:
        return cls(
            data_type=attrs[ATTR_DATA_TYPE],
            num_antennas=attrs[ATTR_NUM_ANTENNAS],
            version=attrs.get(ATTR_VERSION, "0.1.0"),
            telescope=attrs.get(ATTR_TELESCOPE),
            frequency_hz=attrs.get(ATTR_FREQUENCY_HZ),
            bandwidth_hz=attrs.get(ATTR_BANDWIDTH_HZ),
            integration_time_s=attrs.get(ATTR_INTEGRATION_TIME_S),
            num_channels=attrs.get(ATTR_NUM_CHANNELS),
            channel_width_hz=attrs.get(ATTR_CHANNEL_WIDTH_HZ),
            timestamp=attrs.get(ATTR_TIMESTAMP),
        )

    def __repr__(self) -> str:
        return (
            f"TartMetadata(data_type={self.data_type!r}, "
            f"num_antennas={self.num_antennas}, "
            f"telescope={self.telescope!r})"
        )


# ── Zarr store helpers ────────────────────────────

_ZARR_ARRAY_META = {
    "chunks": [1],
    "compressor": {"id": "gzip", "level": 6},
    "dtype": "|b1",
    "fill_value": None,
    "filters": None,
    "order": "C",
    "dimension_separator": ".",
}


def _open_or_create_store(
    path: str, array_name: str, attrs: Dict[str, Any]
) -> zarr.Array:
    """Open an existing Zarr v2 array or create a new one."""
    from zarr.storage import LocalStore

    store = LocalStore(path)

    # Use zarr.open with explicit v2 format
    root = zarr.open(store, mode="a", zarr_format=2)

    # Write group attributes
    for k, v in attrs.items():
        root.attrs[k] = v

    if array_name in root:
        return root[array_name]

    # Create the array as a child of the group
    arr = root.create_array(
        array_name,
        shape=(0,),
        chunks=(1,),
        dtype="|b1",
        compressor=numcodecs.GZip(level=6),
    )
    return arr


def _count_chunks(arr: zarr.Array) -> int:
    """Return the number of blocks currently stored."""
    # shape[0] is the authoritative count
    return arr.shape[0]


def _append_chunk(arr: zarr.Array, data: bytes) -> int:
    """Append one protobuf-encoded chunk and return its index."""
    idx = _count_chunks(arr)
    arr.resize(idx + 1)
    arr[idx] = data
    return idx


def _read_chunk(arr: zarr.Array, index: int) -> bytes:
    """Read a protobuf-encoded chunk by index."""
    n = _count_chunks(arr)
    if index < 0 or index >= n:
        raise IndexError(f"block index {index} out of range (max {n - 1})")
    return arr[index]
