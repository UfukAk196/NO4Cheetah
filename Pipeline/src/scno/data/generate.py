"""HDF5 generator for ``dataset.CheetahDataset`` (neuralop ``H5pyDataset``).

Writes exactly the files ``H5pyDataset`` reads:
    {root}/cheetah_sc_train_{train_res}.h5   and   {root}/cheetah_sc_test_{res}.h5
plus, for evaluation only (``generate_astra``), {root}/cheetah_sc_astra_{bundle}_{res}.h5
with one sample per ``{root}/astra/{bundle}/*.astra.gz`` file.

Each file holds ``rho`` and ``phi``, both ``(N, nx, ny, nz)`` float32 with no
channel dim, plus a ``params`` group (cheap, makes every sample reproducible). The
physical fields are stored as they come out of Cheetah -- no nondimensionalization,
no metadata. Loading and encoding are done by ``dataset.py``.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from cheetah.accelerator import SpaceChargeKick
from cheetah.particles import ParticleBeam
from tqdm import tqdm

DATASET_NAME = "cheetah_sc"

# Beam parameter bounds: sigmas log-uniform, the rest uniform (``_draw_params``).
# operation ranges for XFEL
DEFAULT_RANGES: dict[str, dict[str, float]] = {
    "sigma_x": {"min": 1.0e-6, "max": 1.0e-3},           # [m]
    "sigma_y": {"min": 1.0e-6, "max": 1.0e-3},           # [m]
    "sigma_tau": {"min": 1.0e-6, "max": 1.0e-3},         # [m]
    "energy": {"min": 1.0e6, "max": 50.0e6},             # [eV]
    "total_charge": {"min": 1.0e-12, "max": 250.0e-12},  # [C]; TODO: prob. too big; Jan & Christian check it
    "n_particles": {"min": 1.0e6, "max": 1.0e6},
}

_LOG_UNIFORM_KEYS = ("sigma_x", "sigma_y", "sigma_tau", "energy", "total_charge")
_UNIFORM_KEYS = ("n_particles",)


def dataset_path(root: str | Path, kind: str, res: int) -> Path:
    """File name of a split file, e.g. ``root/cheetah_sc_train_32.h5``."""
    return Path(root) / f"{DATASET_NAME}_{kind}_{res}.h5"


def _draw_params(rng: np.random.Generator, ranges: dict) -> dict:
    """One set of beam parameters: log-uniform sigmas, uniform energy/charge/n."""
    p = {
        k: float(rng.uniform(ranges[k]["min"], ranges[k]["max"])) for k in _UNIFORM_KEYS
    }
    p["n_particles"] = max(1, int(round(p["n_particles"])))
    for k in _LOG_UNIFORM_KEYS:
        lo, hi = float(ranges[k]["min"]), float(ranges[k]["max"])
        p[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return p


def _build_beam(
    params: dict | str | Path, kind: str = "from_parameters", device: str | None = None
) -> ParticleBeam:
    """Beam with batch dim (1,), which ``_simulate`` expects: particles
    (1, num_particles, 7). Seed ``torch`` before for a reproducible beam.

    :param params: ``n_particles`` plus the scalar arguments of the constructor ``kind``, or
        the path of a beam file.
    :param kind: Name of the ``ParticleBeam`` constructor: ``from_parameters``,
        ``from_twiss``, ``uniform_3d_ellipsoid`` or ``make_linspaced`` for a dict,
        ``from_astra`` or ``from_elegant`` for a path.
    """
    build = getattr(ParticleBeam, kind)
    if not isinstance(params, dict):
        return build(str(params))[None].to(device)
    tensors = {k: torch.tensor([float(v)]) for k, v in params.items() if k != "n_particles"}
    return build(num_particles=int(params["n_particles"]), **tensors).to(device)


def _build_kick(
    effect_length: float | torch.Tensor = 0.0,
    kick_class: type[SpaceChargeKick] = SpaceChargeKick,
    device: str | None = None,
    **kwargs,
) -> SpaceChargeKick:
    """Space charge kick; everything not given keeps Cheetah's default.

    :param effect_length: Length in m; irrelevant (0.0) if only the fields are needed.
    :param kick_class: ``SpaceChargeKick`` or a subclass of it.
    :param kwargs: Further arguments of ``kick_class``, e.g. ``grid_shape`` or ``name``.
    """
    return kick_class(torch.as_tensor(effect_length), **kwargs).to(device)


def _grid(beam: ParticleBeam, sck: SpaceChargeKick) -> tuple[torch.Tensor, torch.Tensor]:
    """(grid_dimensions, cell_size), both (1, 3), as in ``SpaceChargeKick.track``."""
    grid_dimensions = torch.stack(   #TODO: optionally apply jitter on grid_extent (arbitrary anyway), so model learns sth from sigmas
        [
            sck.grid_extent_x * beam.sigma_x,
            sck.grid_extent_y * beam.sigma_y,
            sck.grid_extent_tau * beam.sigma_tau,
        ],
        dim=-1,
    )
    cell_size = (       
        2
        * grid_dimensions
        / torch.tensor(
            sck.grid_shape, device=grid_dimensions.device, dtype=grid_dimensions.dtype
        )
    )
    return grid_dimensions, cell_size


def _simulate(beam: ParticleBeam, sck: SpaceChargeKick) -> tuple[torch.Tensor, ...]:
    """(rho, phi, igf) of one beam (batch (1,)), mirroring
    ``SpaceChargeKick.track`` blocks 2-7."""
    grid_dimensions, cell_size = _grid(beam, sck)
    xp = beam.to_xyz_pxpypz()
    nx, ny, nz = sck.grid_shape

    rho = sck._array_rho(beam, xp, cell_size, grid_dimensions)[..., :nx, :ny, :nz][0]
    igf = sck._integrated_green_function(beam, cell_size)[..., :nx, :ny, :nz][0]
    phi = sck._solve_poisson_equation(beam, xp, cell_size, grid_dimensions)[0]
    
    return rho.float(), phi.float(), igf.float()

def _write_split(
    path: Path,
    n: int,
    res: int,
    seed: int,
    ranges: dict,
    desc: str,
    astra_files: list[Path] | None = None,
) -> Path:
    """Generates ``n`` samples at resolution ``res`` and writes them to ``path``: beams
    drawn within ``ranges``, or, if ``astra_files`` is given, one beam per Astra file
    (then ``seed`` and ``ranges`` are unused, and a ``source`` dataset holds the file
    names in sample order)."""
    sck = _build_kick(grid_shape=(res, res, res))
    rng = np.random.default_rng(seed)

    _rho = torch.empty((n, res, res, res), dtype=torch.float32)
    _phi = torch.empty((n, res, res, res), dtype=torch.float32)
    _igf = torch.empty((n, res, res, res), dtype=torch.float32)

    params = {
        k: np.empty(n, dtype="float64") for k in _UNIFORM_KEYS + _LOG_UNIFORM_KEYS
    }

    for i in tqdm(range(n), desc=desc):
        if astra_files is None:
            p = _draw_params(rng, ranges)
            torch.manual_seed(seed + i)  # reproducible beam per sample
            beam = _build_beam(p)
        else:
            beam = _build_beam(astra_files[i], "from_astra")
            # nothing is drawn: record the parameters measured on the Astra beam instead
            p = {k: float(getattr(beam, k)) for k in _LOG_UNIFORM_KEYS}
            p["n_particles"] = beam.num_particles

        rho, phi, igf = _simulate(beam, sck)

        if not (rho.isfinite().all() and igf.isfinite().all() and phi.isfinite().all()):
            raise ValueError(f"NaN/Inf in sample {i} ({path.name}, params={p})")
        
        _rho[i], _igf[i], _phi[i] = rho, igf, phi
        
        for k in params:
            params[k][i] = p[k]

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("rho", data=_rho.numpy())
        f.create_dataset("phi", data=_phi.numpy())
        f.create_dataset("igf", data=_igf.numpy())

        group = f.create_group("params")
        for k, v in params.items():
            group.create_dataset(
                k, data=v.astype("int64") if k == "n_particles" else v
            )

        if astra_files is not None:
            names = [a.name for a in astra_files]
            f.create_dataset("source", data=np.array(names, dtype=h5py.string_dtype()))
    return path


def _has_samples(path: Path, n: int) -> bool:
    """True if ``path`` exists and holds at least ``n`` samples."""
    if not path.exists():
        return False
    try:
        with h5py.File(path, "r") as f:
            return f["rho"].shape[0] >= n
    except Exception:
        return False


def generate_cheetah_sc(
    root: str | Path,
    n_train: int,
    n_tests: list[int],
    train_resolution: int,
    test_resolutions: list[int],
    seed: int = 0,
    ranges: dict | None = None,
) -> list[Path]:
    """Generates the missing .h5 files for ``CheetahDataset``.

    Only files that are absent or hold fewer than the requested number of samples
    are (re)written, so a call on existing data is a no-op. Train and test samples
    never overlap: each file uses its own seed (``seed`` for train, ``seed + 1 + j``
    for test file ``j``). Astra beams are not part of it: see ``generate_astra``.

    Returns the paths of the files that were written.
    """
    if len(n_tests) != len(test_resolutions):
        raise ValueError(
            f"n_tests ({len(n_tests)}) must match "
            f"test_resolutions ({len(test_resolutions)})"
        )
    if ranges is None:
        ranges = DEFAULT_RANGES

    written = []
    train_path = dataset_path(root, "train", train_resolution)
    if not _has_samples(train_path, n_train):
        written.append(
            _write_split(
                train_path,
                n_train,
                train_resolution,
                seed,
                ranges,
                desc=f"train @ {train_resolution}",
            )
        )

    for j, (res, n_test) in enumerate(zip(test_resolutions, n_tests)):
        test_path = dataset_path(root, "test", res)
        if not _has_samples(test_path, n_test):
            written.append(
                _write_split(
                    test_path,
                    n_test,
                    res,
                    seed + 1 + j,
                    ranges,
                    desc=f"test @ {res}",
                )
            )

    return written


def generate_astra(root: str | Path, bundle: str, resolutions: list[int]) -> dict[int, Path]:
    """``{res: path}`` of ``cheetah_sc_astra_{bundle}_{res}.h5``, one sample per
    ``root/astra/{bundle}/*.astra.gz`` (``ParticleBeam.from_astra``) in sorted file-name
    order, plus a ``source`` dataset with the file names. Missing files are written first.
    """
    astra_files = sorted((Path(root) / "astra" / bundle).glob("*.astra.gz"))
    if not astra_files:
        raise FileNotFoundError(f"no *.astra.gz in {Path(root) / 'astra' / bundle}")
    paths = {}
    for res in resolutions:
        path = paths[res] = dataset_path(root, f"astra_{Path(bundle).name}", res)
        # shortcut: only the file count is checked, so replacing an Astra file by another
        # keeps the stale .h5; delete cheetah_sc_astra_*.h5 by hand then
        if not _has_samples(path, len(astra_files)):
            _write_split(
                path, len(astra_files), res, seed=0, ranges=None,
                desc=f"astra {bundle} @ {res}", astra_files=astra_files,
            )
    return paths
