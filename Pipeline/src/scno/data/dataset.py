from pathlib import Path
from typing import List, Union

import h5py
import numpy as np
import torch
from scipy.constants import c, e, m_e
from torch.utils.data import DataLoader
from neuralop.data.datasets.hdf5_dataset import H5pyDataset
from neuralop.data.transforms.data_processors import DefaultDataProcessor
from neuralop.data.transforms.normalizers import UnitGaussianNormalizer

from scno.config import DATA_DIR
from scno.utils.common import EPS

from .generate import dataset_path, generate_cheetah_sc

ELECTRON_MASS_EV = m_e * c**2 / e  # as cheetah's ``Species("electron").mass_eV``

# log and exp rho and phi respectively for pre- and postprocessing
def _log(data):   # rho >= 0
    return torch.log(data + EPS)

def _exp(data):
    return torch.exp(data)

class CheetahH5Dataset(H5pyDataset):
    """One .h5 file of ``generate.py``: sample ``{"x": [rho, cell_size, gamma], "y": phi}``, of
    shapes (5, res, res, res) and (1, res, res, res), i.e. with the channel dim the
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
            self.phi = torch.tensor(f["phi"][:n], dtype=torch.float32)
            self.grid_dimensions = torch.tensor(f["grid_dimensions"][:n], dtype=torch.float32)
            self.gamma = torch.tensor(f["gamma"][:n], dtype=torch.float32)
        self.n_samples = n

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        rho = self.rho[idx].unsqueeze(0)
        phi = self.phi[idx].unsqueeze(0)
        grid_dimensions = self.grid_dimensions[idx][:, None, None, None].expand(-1, *rho.shape[1:])
        gamma = self.gamma[idx].reshape(1, 1, 1, 1).expand(1, *rho.shape[1:])
        return {"x": torch.cat([rho, grid_dimensions, gamma]), "y": phi}

class CheetahDataset:
    """
    CheetahDataset stores data from the Cheetah simulation: input is the 3D charge
    density rho plus 3D-grid_dimensions and gamma as constant channels,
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

        # Normalization (neuralop UnitGaussianNormalizer): z = (field - mean) / std, with
        # mean/std fitted on the training data only. The DataProcessor applies it to x
        # (encode_input) before the model and, in training, to y (encode_output); in eval
        # mode it decodes the model output back to phi [V].
        in_normalizer = out_normalizer = None
        if encode_input or encode_output:
            with h5py.File(train_path, "r") as f:
                rho_train = _log(torch.from_numpy(f["rho"][:n_train]).unsqueeze(channel_dim))
                grid_dimensions_train = torch.from_numpy(f["grid_dimensions"][:n_train])[:, :, None, None, None].expand(-1, -1, *rho_train.shape[2:])
                #DONE: grid_dimensions statt cell_size verwended, da wenn Auflösung erhöht wurde, phi proportional verkleinert, was Modell bei Zero-Shot nicht berücksichtigt
                gamma_train = torch.from_numpy(f["gamma"][:n_train])[:, None, None, None, None].expand(-1, 1, *rho_train.shape[2:])
                
                x_train = torch.cat([rho_train, grid_dimensions_train, gamma_train], dim=channel_dim)
                
                y_train = _log(torch.from_numpy(f["phi"][:n_train]).unsqueeze(channel_dim))
        if encode_input:
            in_normalizer = self._fit_normalizer(x_train, encoding, channel_dim)
        if encode_output:
            out_normalizer = self._fit_normalizer(y_train, encoding, channel_dim)

        self._data_processor = LogExpDataProcessor(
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

class LogExpDataProcessor(DefaultDataProcessor):
    def preprocess(self, data_dict, batched=True):
        # the normalizers are fitted on log rho / log phi, so log here before normalizing
        x = data_dict["x"]
        data_dict["x"] = torch.cat([_log(x[:, :1]), x[:, 1:]], dim=1)
        data_dict["y"] = _log(data_dict["y"])
        return super().preprocess(data_dict, batched)

    def postprocess(self, output, data_dict):
        output, data_dict = super().postprocess(output, data_dict)  # z-score -> log phi
        if not self.training:
            output = _exp(output)                 # log phi -> phi [V]
            data_dict["y"] = _exp(data_dict["y"])  # y is log phi in eval mode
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
