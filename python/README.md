# TART File Handling — Python Client

Python client for reading and writing [TART radio telescope] data files.

Data is stored on disk in **Zarr v2** directory format, with each
integration (time step) encoded as a **Protocol Buffer** message.

[TART radio telescope]: https://tart.elec.ac.nz/

## Installation

```bash
pip install -e /path/to/python
```

## Usage

### Writing raw data

```python
import numpy as np
from tart.raw_data import TartRawDataWriter, TartRawDataBlock

writer = TartRawDataWriter("/tmp/observation")
writer.telescope = "TART-3"
writer.frequency_hz = 1.420405751e9

# 2 antennas, 100 samples each — complex I/Q as (N_ant, N_samp) float32
data = np.zeros((2, 100), dtype=np.complex64)
data[0, :] = 100.0 + 0j   # antenna 0
data[1, :] = -30.0 + 80j  # antenna 1

block = TartRawDataBlock(timestamp=1_234_567_890.0, data=data)
writer.append_block(block)
```

### Reading visibility data

```python
from tart.visibility import VisibilityReader

reader = VisibilityReader("/tmp/observation")
print(f"Integrations: {reader.num_blocks}")

for block in reader.iter_blocks():
    for vis in block.visibilities:
        print(f"  ant{vis.antenna1} × ant{vis.antenna2} "
              f"ch{vis.channel}: {vis.real} + {vis.imag}i")
```

## On-disk layout

Same Zarr v2 layout as the Rust crate:

```
<observation>/
├── .zgroup
├── .zattrs
└── raw_data/              # or dsp_data / visibility
    ├── .zarray
    ├── 0.0                # gzip-compressed protobuf chunk
    └── 1.0
```

## License

GNU General Public License v3.0 or later.
