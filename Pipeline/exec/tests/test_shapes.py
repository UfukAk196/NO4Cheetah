"""Shapes of the in- and output components of ``CheetahDataset``.

Generates a small file (n=3, res 16) and prints and checks the shape of every
component along the way from the .h5 file to the model input:
- in the file:     rho/phi (N, res, res, res), grid_dimensions (N, 3), gamma (N,),
                   params (N,) per key
- one sample:      x = [rho, grid_dimensions, gamma] (5, res, res, res),
                   y = phi (1, res, res, res)
- a batch:         (B, 5, res, res, res) in, (B, 1, res, res, res) out

Call with ``-s`` to see the printed table: pytest exec/tests/test_shapes.py -s
"""

from __future__ import annotations

import h5py
from torch.utils.data import default_collate

from scno.data.dataset import CheetahDataset

N, RES = 3, 16
PARAM_KEYS = ("sigma_x", "sigma_y", "sigma_tau", "energy")
IN_CHANNELS = 5  # rho + grid_dimensions (x, y, tau) + gamma


def test_component_shapes(tmp_path, small_ranges):
    ds = CheetahDataset(tmp_path, N, [], RES, [], ranges=small_ranges).train_db
    item = ds[0]
    with h5py.File(ds.data_path, "r") as f:
        _check_file(f, item, ds)


def _check_file(f, item, ds):
    params = f["params"]
    rows = [
        ("rho  file", f["rho"].shape),
        ("phi  file", f["phi"].shape),
        ("grid_dimensions  file", f["grid_dimensions"].shape),
        ("gamma  file", f["gamma"].shape),
        *((f"{k}  file", params[k].shape) for k in PARAM_KEYS),
        ("x = [rho, grid_dimensions, gamma]  sample", tuple(item["x"].shape)),
        ("y = phi  sample", tuple(item["y"].shape)),
    ]

    assert f["rho"].shape == (N, RES, RES, RES)
    assert f["phi"].shape == (N, RES, RES, RES)
    assert f["grid_dimensions"].shape == (N, 3)
    assert f["gamma"].shape == (N,)
    for k in PARAM_KEYS:
        assert params[k].shape == (N,), k
        assert params[k][0] > 0, k
    assert item["x"].shape == (IN_CHANNELS, RES, RES, RES)
    assert item["y"].shape == (1, RES, RES, RES)

    batch = default_collate([ds[i] for i in range(N)])
    rows += [
        ("model input  batch", tuple(batch["x"].shape)),
        ("model output batch", tuple(batch["y"].shape)),
    ]
    assert batch["x"].shape == (N, IN_CHANNELS, RES, RES, RES)
    assert batch["y"].shape == (N, 1, RES, RES, RES)

    width = max(len(name) for name, _ in rows)
    print()
    for name, shape in rows:
        print(f"  {name:<{width}}  {shape}")
