"""Process-local, bounded HDF5 chunk caches for static BEV maps.

Keep datasets open across episode resets. Reading a slice decompresses only
the intersecting chunks; the three full Town12/13 masks never enter RAM.
"""

from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np


LAYERS = ('road', 'lane_marking_all', 'lane_marking_white_broken')
CHUNK_CACHE_BYTES = 4 * 1024 * 1024  # Per dataset, at most 12 MiB per map.


@lru_cache(maxsize=4)
def _open_map(path, mtime_ns, file_size):
    # File identity in the key also invalidates maps regenerated between runs.
    hf = h5py.File(path, 'r', libver='latest', swmr=True,
                   rdcc_nbytes=CHUNK_CACHE_BYTES, rdcc_nslots=1009, rdcc_w0=0.0)
    try:
        data = {name: hf[name] for name in LAYERS}
        shape = data['road'].shape
        if len(shape) != 2 or any(data[name].shape != shape for name in LAYERS):
            raise ValueError(f'BEV map layers must have the same 2D shape: {path}')
        data['world_offset'] = np.array(hf.attrs['world_offset_in_meters'], dtype=np.float32)
        data['pixels_per_meter'] = float(hf.attrs['pixels_per_meter'])
        data['_file'] = hf  # Owners retain this handle even after LRU eviction.
    except Exception:
        hf.close()
        raise
    print(f'[birdview] {Path(path).stem}: HDF5 ROI {shape}, '
          'chunk cache <= 12 MiB/map', flush=True)
    return data


def load_map_data(path, pixels_per_meter):
    """Share read-only datasets across configured BEV/label observers in a worker."""
    path = Path(path).resolve()
    stat = path.stat()
    data = _open_map(str(path), stat.st_mtime_ns, stat.st_size)
    # Validate every caller, including cache hits with a different configuration.
    # Allow uniform downsampling (obs_ppm <= map_ppm) so 2.5 px/m BEV reuses 5.0 px/m maps.
    if pixels_per_meter <= 0 or pixels_per_meter > data['pixels_per_meter'] + 1e-6:
        raise ValueError(f'BEV pixels_per_meter incompatible for {path}: '
                         f"config={pixels_per_meter}, map={data['pixels_per_meter']}")
    return data
