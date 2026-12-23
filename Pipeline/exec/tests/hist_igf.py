import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

from scno.config import DATA, DATA_DIR, SEED
from scno.data.dataset import load_cheetah_sc
from scno.data.generate import dataset_path
from scno.utils.common import EPS

if torch.cuda.is_available():
    device = "cuda"
    num_workers = 4
else:
    device = "cpu"
    num_workers = 0

train_loader, test_loaders, data_processor = load_cheetah_sc(
    n_train=1,
    batch_size=1,
    n_tests=[100, 100],
    test_resolutions=DATA["test_resolutions"],
    test_batch_sizes=DATA["test_batch_sizes"],
    seed=SEED,
    ranges=None,
)
data_processor = data_processor.to(device)

# igf straight from the test file at the training resolution (same as the rho/phi histograms)
res = DATA["test_resolutions"][0]
with h5py.File(dataset_path(DATA_DIR, "test", res), "r") as f:
    igf = f["igf"][: DATA["n_tests"][0]].flatten()

# log(igf + EPS) is NaN for igf < -EPS, so check the sign first
print(f"igf: n={igf.size}, min={igf.min():.3e}, max={igf.max():.3e}, "
      f"mean={igf.mean():.3e}, median={np.median(igf):.3e}, std={igf.std():.3e}")
print(f"negative: {(igf < 0).sum()}, zero: {(igf == 0).sum()}")

# what the model sees: log, then standardized (as LogExpDataProcessor + UnitGaussianNormalizer)
power = np.log(np.max(igf))  # power for decimal scaling
igf_scaled = igf / 10**power
igf_log = np.log(igf_scaled + EPS)
#igf_log = igf_log[np.isfinite(igf_log)]
igf_log_std = (igf_log - igf_log.mean()) / igf_log.std()

for data, title in [
    (igf, "raw igf distribution"),
    (igf_log, "log_igf distribution"),
    (igf_log_std, "standardized log_igf distribution"),
]:
    plt.hist(data, bins=200, alpha=0.6)
    plt.errorbar(data.mean(), 0, xerr=data.std(), fmt="o", color="red", label="mean ± std")
    plt.axvline(np.median(data), color="green", linestyle="dashed", linewidth=1, label="median")
    plt.title(title)
    plt.xlabel("value")
    plt.ylabel("frequency")
    plt.legend()
    plt.show()
