from pathlib import Path
from typing import List, Union

import h5py
import torch
from scipy.constants import epsilon_0
from torch.utils.data import DataLoader
from neuralop.data.datasets.hdf5_dataset import H5pyDataset
from neuralop.data.transforms.data_processors import DefaultDataProcessor
from neuralop.data.transforms.normalizers import UnitGaussianNormalizer

from scno.config import DATA_DIR

from .generate import dataset_path, generate_cheetah_sc


def scale_per_sample(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x_hat, phi_scale)``: every sample in units of its own mean fields.

    The potential is ``phi = 1 / (4 pi eps0) * sum_j rho_j * igf_(i-j)`` (Hockney
    convolution in ``SpaceChargeKick``), i.e. linear in rho and in the IGF. Dividing

        rho_hat = rho / mean(rho),  igf_hat = igf / mean(igf),  phi_hat = phi / phi_scale,
        phi_scale = mean(rho) * sum(igf) / (4 pi eps0)

    leaves ``phi_hat_i = 1/N^3 * sum_j rho_hat_j * igf_hat_(i-j)``: charge, beam size and
    cell volume cancel, so the model only learns the shape. Under grid refinement the
    IGF of a cell shrinks with the cell volume while the number of cells grows, so all
    three stay fixed up to discretization, except the IGF cell at the origin.
    ``phi_scale`` is the potential in the grid corner if the charge filled the grid evenly.

    :param x: ``[rho, igf]`` of shape (B, 2, nx, ny, nz), rho in C/m^3, igf in m^2.
    :return: ``[rho_hat, igf_hat]`` of the shape of ``x``, dimensionless, and
        ``phi_scale`` of shape (B, 1, 1, 1, 1) in V.
    """
    mean = x.mean(dim=(2, 3, 4), keepdim=True)
    num_cells = x[0, 0].numel()
    phi_scale = mean[:, :1] * mean[:, 1:] * num_cells / (4 * torch.pi * epsilon_0)
    return x / mean, phi_scale


class CheetahH5Dataset(H5pyDataset):
    """One .h5 file of ``generate.py``: sample ``{"x": [rho, igf], "y": phi}``, of
    shapes (2, res, res, res) and (1, res, res, res), i.e. with the channel dim the
    model expects.

    neuralop's ``H5pyDataset`` is written for 2D data: its ``resolution`` argument only
    picks a subsampling step for the first two spatial axes of the 1024^2 Navier-Stokes
    files. Here the grids are loaded as stored, so ``__init__`` and ``__getitem__`` are
    replaced; the lazy h5 file handle (``data``) and ``__len__`` are inherited.
    """

    def __init__(self, data_path, n_samples=None):
        self.data_path = data_path
        with h5py.File(str(data_path), "r") as f:
            n = n_samples or f["rho"].shape[0]
            self.rho = torch.tensor(f["rho"][:n], dtype=torch.float32)
            self.igf = torch.tensor(f["igf"][:n], dtype=torch.float32)
            self.phi = torch.tensor(f["phi"][:n], dtype=torch.float32)
        self.n_samples = n

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        rho = self.rho[idx].unsqueeze(0)
        igf = self.igf[idx].unsqueeze(0)
        phi = self.phi[idx].unsqueeze(0)
        return {"x": torch.cat([rho, igf]), "y": phi}

class CheetahDataset:
    """
    CheetahDataset stores data from the Cheetah simulation: input is the 3D charge
    density rho and the integrated Green function igf (first octant),
    output the 3D potential phi, all on the same (res, res, res) grid, in physical units
    as written by ``generate.py``.

    Missing .h5 files are generated first (``generate_cheetah_sc`` only writes files that
    are absent or hold too few samples, so on existing data this is a no-op).

    Parameters
    ----------
    root_dir : Union[Path, str]
        folder of the .h5 files
    n_train : int
        number of train instances
    n_tests : List[int]
        number of test instances per test dataset
    train_resolution : int
        resolution of data for training set
    test_resolutions : List[int], optional
        resolution of data for testing sets, by default [32, 64]
    encode_input : bool, optional
        whether to normalize all input channels in the DataProcessor, by default True
    encode_output : bool, optional
        whether to normalize the output phi in the DataProcessor, by default True
    encoding : str, optional
        "channel-wise": one mean/std per channel over all samples and grid points,
        "pixel-wise": one mean/std per grid point over all samples;
        default "channel-wise"
    channel_dim : int, optional
        dimension of saved tensors to index data channels, by default 1
    seed : int, optional
        seed of the data generation, by default 0
    ranges : dict, optional
        beam parameter bounds of the data generation, by default ``DEFAULT_RANGES``

    Attributes
    ----------
    train_db: torch.utils.data.Dataset of training examples
    test_dbs: dict ``{res: Dataset}`` of test examples
    data_processor: neuralop.data.transforms.DefaultDataProcessor with the fitted normalizers
    """

    def __init__(
        self,
        root_dir: Union[Path, str],
        n_train: int,
        n_tests: List[int],
        train_resolution: int,
        test_resolutions: List[int],
        encode_input: bool = True,
        encode_output: bool = True,
        encoding="channel-wise",
        channel_dim=1,
        seed=0,
        ranges=None,
    ):
        root_dir = Path(root_dir)

        if test_resolutions is None:
            test_resolutions = [train_resolution, train_resolution * 2]  # for zero-shot evaluation

        generate_cheetah_sc(
            root=root_dir,
            n_train=n_train,
            n_tests=n_tests,
            train_resolution=train_resolution,
            test_resolutions=test_resolutions,
            seed=seed,
            ranges=ranges,
        )

        train_path = dataset_path(root_dir, "train", train_resolution)
        self._train_db = CheetahH5Dataset(train_path, n_samples=n_train)
        self._test_dbs = {}
        for res, n_test in zip(test_resolutions, n_tests):
            path = dataset_path(root_dir, "test", res)
            self._test_dbs[res] = CheetahH5Dataset(path, n_samples=n_test)

        # Normalization: ``scale_per_sample``, then z = (field - mean) / std (neuralop
        # UnitGaussianNormalizer) with mean/std fitted on the training data only. The DataProcessor applies it to x
        # (encode_input) before the model and, in training, to y (encode_output); in eval
        # mode it decodes the model output back to phi [V].
        in_normalizer = out_normalizer = None
        if encode_input or encode_output:
            db = self._train_db
            x_train, phi_scale = scale_per_sample(torch.stack([db.rho, db.igf], dim=1))
            y_train = db.phi.unsqueeze(1) / phi_scale
        if encode_input:
            in_normalizer = self._fit_normalizer(x_train, encoding, channel_dim)
        if encode_output:
            out_normalizer = self._fit_normalizer(y_train, encoding, channel_dim)

        self._data_processor = SampleScaleDataProcessor(
            in_normalizer=in_normalizer, out_normalizer=out_normalizer
        )


    @staticmethod
    def _reduce_dims(ndim: int, encoding: str, channel_dim: int) -> list[int]:
        """As in neuralop's ``PTDataset``: the dims mean/std are reduced over."""
        if encoding == "channel-wise":
            reduce_dims = list(range(ndim))
            reduce_dims.pop(channel_dim)  # keep the mean per channel
        elif encoding == "pixel-wise":
            reduce_dims = [0]
        else:
            raise ValueError(f"unknown encoding: {encoding}")
        return reduce_dims

    @classmethod
    def _fit_normalizer(
        cls, data: torch.Tensor, encoding: str, channel_dim: int
    ) -> UnitGaussianNormalizer:
        normalizer = UnitGaussianNormalizer(dim=cls._reduce_dims(data.ndim, encoding, channel_dim))
        normalizer.fit(data)
        return normalizer

    @property
    def train_db(self):
        return self._train_db

    @property
    def test_dbs(self):
        return self._test_dbs

    @property
    def data_processor(self):
        return self._data_processor

class SampleScaleDataProcessor(DefaultDataProcessor):
    """``scale_per_sample`` before and its inverse after neuralop's z-score. ``x``
    (B, 2, nx, ny, nz) and ``y`` (B, 1, nx, ny, nz) come in physical units; in ``eval``
    mode the output is returned in V and ``y`` stays untouched in V."""

    def preprocess(self, data_dict, batched=True):
        data_dict["x"], data_dict["phi_scale"] = scale_per_sample(data_dict["x"].to(self.device))
        if self.training:
            data_dict["y"] = data_dict["y"].to(self.device) / data_dict["phi_scale"]
        return super().preprocess(data_dict, batched)

    def postprocess(self, output, data_dict):
        output, data_dict = super().postprocess(output, data_dict)  # z-score -> phi_hat
        if not self.training:
            output = output * data_dict["phi_scale"]  # phi_hat -> phi [V]
        return output, data_dict


def load_cheetah_sc(
    n_train,
    n_tests,
    batch_size,
    test_batch_sizes,
    data_root=DATA_DIR,
    train_resolution=32,
    test_resolutions=[32, 64],
    encode_input=True,
    encode_output=True,
    encoding="channel-wise",
    channel_dim=1,
    num_workers=0,
    pin_memory=False,
    persistent_workers=False,
    seed=0,
    ranges=None,
):
    """``(train_loader, test_loaders, data_processor)`` as neuralop's ``load_*`` functions;
    the arguments are those of ``CheetahDataset`` plus the batch sizes."""
    dataset = CheetahDataset(
        root_dir=data_root,
        n_train=n_train,
        n_tests=n_tests,
        train_resolution=train_resolution,
        test_resolutions=test_resolutions,
        encode_input=encode_input,
        encode_output=encode_output,
        encoding=encoding,
        channel_dim=channel_dim,
        seed=seed,
        ranges=ranges,
    )

    train_loader = DataLoader(
        dataset.train_db,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    test_loaders = {}
    for res, test_bsize in zip(test_resolutions, test_batch_sizes):
        test_loaders[res] = DataLoader(
            dataset.test_dbs[res],
            batch_size=test_bsize,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )

    return train_loader, test_loaders, dataset.data_processor
