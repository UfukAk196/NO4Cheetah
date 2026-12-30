"""Histograms of every model input and output channel, before and after preprocessing.

One row per channel of ``x`` (inputs) and ``y`` (output): left as stored in the .h5 file
(physical units), right as the model sees it in training, i.e. after
``data_processor.preprocess``. The channels are read from the batches, so the script needs
no change when the inputs, the output or the preprocessing change.

    python exec/tests/hist.py
"""

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

from scno.config import DATA, DATA_DIR, SEED
from scno.data.dataset import load_cheetah_sc, scale_per_sample
from scno.data.generate import dataset_path
from scno.utils.common import print_data_settings

RES = DATA["test_resolutions"][0]  # resolution of the test file that is plotted
BINS = 200

print_data_settings(DATA)
device = "cuda" if torch.cuda.is_available() else "cpu"

_, test_loaders, data_processor = load_cheetah_sc(
    data_root=DATA_DIR,
    n_train=DATA["n_train"],  # the normalizers are fitted on these
    batch_size=DATA["batch_size"],
    n_tests=[DATA["n_tests"][0]],
    train_resolution=DATA["train_resolution"],
    test_resolutions=[RES],
    test_batch_sizes=DATA["test_batch_sizes"][:1],
    seed=SEED,
)
data_processor = data_processor.to(device)
data_processor.train()  # in eval mode y would stay in physical units


# load_cheetah_sc overwrites files with fewer samples than requested, so never ask for more
# than the files hold; a missing file raises FileNotFoundError here.
with h5py.File(dataset_path(DATA_DIR, "train", DATA["train_resolution"]), "r") as f:
    n_train = min(DATA["n_train"], len(f["rho"]))
with h5py.File(dataset_path(DATA_DIR, "test", RES), "r") as f:
    n_test = min(DATA["n_tests"][0], len(f["rho"]))
    first_samples = {k: d[0] for k, d in f.items() if isinstance(d, h5py.Dataset)}

raw, scaled, processed = {"x": [], "y": []}, {"x": [], "y": []}, {"x": [], "y": []}
for batch in test_loaders[RES]:
    for key in raw:
        raw[key].append(batch[key])

    scaled_x, phi_scale = scale_per_sample(batch["x"])
    scaled["x"].append(scaled_x)
    scaled["y"].append(batch["y"] / phi_scale)

    batch = data_processor.preprocess(batch)
    for key in processed:
        processed[key].append(batch[key].cpu())


def channel_name(key: str, channel: int, sample: np.ndarray) -> str:
    """``x[0]: rho``: the name is that of the .h5 dataset with the same first sample; a
    channel that is not stored as such keeps only its index."""
    names = [k for k, stored in first_samples.items() if np.array_equal(stored, sample)]
    return f"{key}[{channel}]" + (f": {names[0]}" if names else "")


rows = []  # (name, values before, values after) per channel
for key in raw:
    before, inbetw, after = torch.cat(raw[key]).numpy(), torch.cat(scaled[key]).numpy(), torch.cat(processed[key]).numpy()
    assert np.isfinite(before).all() and np.isfinite(inbetw).all() and np.isfinite(after).all(), f"NaN/Inf in {key}"
    assert before.shape == inbetw.shape, f"scaling changed the channels of {key}"
    assert before.shape == after.shape, f"preprocessing changed the channels of {key}"
    for c in range(before.shape[1]):
        name = channel_name(key, c, before[0, c])
        rows.append((name, before[:, c].ravel(), inbetw[:, c].ravel(), after[:, c].ravel()))

fig, axes = plt.subplots(
    len(rows), 3, figsize=(18, 3 * len(rows)), squeeze=False, layout="constrained"
)
print(f"\n{n_test} test samples at {RES}^3, normalizers fitted on {n_train} train samples")
for (name, before, inbetw, after), row_axes in zip(rows, axes):
    for ax, values, stage in zip(row_axes, (before, inbetw, after), ("raw", "scaled", "preprocessed")):
        # float64: a float32 sum over the ~4e7 grid points of a full test set loses digits
        mean, std = values.mean(dtype="float64"), values.std(dtype="float64")
        median = np.median(values)
        print(
            f"{name:<12} {stage:<12} min={values.min():.3e} max={values.max():.3e} "
            f"mean={mean:.3e} median={median:.3e} std={std:.3e} "
            f"zero={(values == 0).mean():.1%} negative={(values < 0).mean():.1%}"
        )
        ax.hist(values, bins=BINS, alpha=0.6)
        ax.axvspan(mean - std, mean + std, color="red", alpha=0.1, label="mean ± std")
        ax.axvline(mean, color="red", linewidth=1, label="mean")
        ax.axvline(median, color="green", linestyle="dashed", linewidth=1, label="median")
        ax.set_yscale("log")  # the fields are so skewed that a linear axis shows one bar
        ax.set(title=f"{name} ({stage})", xlabel="value", ylabel="frequency")
axes[0, 0].legend()
plt.show()
