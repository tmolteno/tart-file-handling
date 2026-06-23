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

"""TART File Handling — Python client.

Read and write TART radio telescope data files in Zarr v2 format
with Protocol Buffer-encoded integration blocks.

Three data formats are supported:

* ``tart.raw_data`` — raw ADC voltage samples (I/Q pairs)
* ``tart.dsp_data`` — channelised (post-FFT) DSP data
* ``tart.visibility`` — correlated visibility data
"""

from tart import dsp_data, raw_data, types, visibility

__version__ = "0.1.0"
