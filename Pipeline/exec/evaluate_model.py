"""
Evaluates the model trained by ``train_model.py`` (on ``ParticleBeam.from_parameters``
beams only), with the functions of ``scno.evaluate``: trained resolution vs. zero-shot
super-resolution (``DATA["test_resolutions"]``), either on Astra beams
(``ParticleBeam.from_astra``, the default) or on the Gaussian test beams of training.

Loads ``outputs/models/final_model_*`` (``TFNO.from_checkpoint``) and the data processor
fitted in training (``final_model_data_processor.pt``), so the normalization is exactly
the one of the training run.

Usage (from the Pipeline folder, env ``no4cheetah`` active):

    python exec/evaluate_model.py BUNDLE [RUN]

    BUNDLE  a folder in data/astra/ holding *.astra.gz files, e.g. 5cm or 50cm;
            missing data/cheetah_sc_astra_<BUNDLE>_<res>.h5 are generated first
            (``generate_astra``, ~15 s per beam and resolution).
            or: gaussian -> the from_parameters test files cheetah_sc_test_<res>.h5,
            loaded via ``load_cheetah_sc(**DATA)``, which also loads the whole training
            file and fits normalizers that are not used (~10 GB RAM at n_train=10000).
    RUN     run ID whose output folders are written to, e.g. 2026-12-15_02;
            default: the latest run. The model is always outputs/models/final_model_*.

    e.g.  python exec/evaluate_model.py 5cm                 # evaluate astra beams with model from last run
          python exec/evaluate_model.py 50cm 2026-12-15_02  # evaluate astra beams with model from specified run
          python exec/evaluate_model.py gaussian            # evaluate from_parametrs beams (gaussian) with model from last run

Writes only to ``outputs/`` (PREFIX = astra_<BUNDLE> or gaussian):
    tables/<RUN>/evaluation_<PREFIX>.csv   rel. L2 of phi and force, absolute phi [V];
                                           mean and max over the samples, per resolution
    tables/<RUN>/samples_<PREFIX>.csv      the same numbers per sample (+ source)
    figures/<RUN>/<BUNDLE>/beam_<i>.png    phase space of the first beams
                                           (Cheetah ``ParticleBeam.plot_distribution``)
    figures/<RUN>/<BUNDLE>/phi_<res>_<i>.png, central_cut_<res>_<i>.png
                                           phi GT vs. Pred of these samples
"""

import sys

import h5py
import pandas as pd
import torch
from cheetah.accelerator import SpaceChargeKick
from neuralop.models import TFNO

from scno.config import DATA, DATA_DIR, FIGURES_DIR, MODELS_DIR, SEED, TABLES_DIR
from scno.data.dataset import CheetahH5Dataset, load_cheetah_sc
from scno.data.generate import _build_beam, _build_astra_beam, generate_astra
from scno.evaluate import _save_figures, evaluate, plot_central_cut, plot_field_comparison, predict
from scno.utils.common import existing_runs

N_PLOTS = 3


def main(bundle: str, run: str | None = None) -> int:
    if run is None:
        runs = existing_runs(FIGURES_DIR, TABLES_DIR)
        if not runs:
            raise FileNotFoundError("No run found, run train_model.py first.")
        run = runs[-1]
    print(f"Run: {run}, Astra bundle: {bundle}")

    figures_dir, tables_dir = FIGURES_DIR / run / bundle, TABLES_DIR / run
    tables_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TFNO.from_checkpoint(MODELS_DIR, "final_model", map_location=device).to(device)
    data_processor = torch.load(
        MODELS_DIR / "final_model_data_processor.pt", map_location=device, weights_only=False
    ).to(device)
    manifest = MODELS_DIR / "checkpoints" / "manifest.pt"
    if manifest.exists():
        print(f"Best checkpoint at epoch: {torch.load(manifest).get('epoch')}")

    in_channels = 2  # rho + igf
    if model.in_channels != in_channels:
        raise ValueError(
            f"model has {model.in_channels} input channels,"
            f"DATA gives {in_channels}: config changed since training?"
        )

    gaussian = bundle == "gaussian"
    if gaussian:  # for testing new functions etc.: the from_parameters test files of training
        _, test_loaders, _ = load_cheetah_sc(
            n_train=1,
            n_tests=DATA["n_tests"],
            batch_size=1,
            test_batch_sizes=DATA["test_batch_sizes"],
            data_root=DATA_DIR,
            train_resolution=DATA["train_resolution"],
            test_resolutions=DATA["test_resolutions"],
            encode_input=False,
            encode_output=False)
        datasets = {res: loader.dataset for res, loader in test_loaders.items()}
        sources = [f"test_{i}" for i in range(max(len(d) for d in datasets.values()))]
    else:  # default: Astra beams
        paths = generate_astra(DATA_DIR, bundle, DATA["test_resolutions"])
        datasets = {res: CheetahH5Dataset(path) for res, path in paths.items()}
        with h5py.File(next(iter(paths.values())), "r") as f:
            sources = list(f["source"].asstr()[:])  # same file order at every resolution

    report, samples = {}, []
    for res, dataset in datasets.items():
        rows = []
        report[f"res_{res}"] = evaluate(model, dataset, data_processor, samples=rows)
        samples += [{"res": res, "source": sources[row["sample"]], **row} for row in rows]
    
    # Rows "res_<res>.<quantity>.<mean|max>", value
    prefix = bundle if gaussian else f"astra_{bundle}"
    eval_csv, samples_csv = tables_dir / f"evaluation_{prefix}.csv", tables_dir / f"samples_{prefix}.csv"

    pd.json_normalize(report).T.to_csv(eval_csv, header=["value"], index_label="quantity")
    pd.DataFrame(samples).to_csv(samples_csv, index=False)
    print(f"Evaluation saved: {eval_csv}, {samples_csv}")
    for row in samples[:N_PLOTS]:
        print(
            f"  res {row['res']} {row['source']}: "
            f"max|phi| GT {row['gt_max_abs']:.4g} V, Pred {row['pred_max_abs']:.4g} V | "
            f"mean GT {row['gt_mean']:.4g} V, Pred {row['pred_mean']:.4g} V | "
            f"max|err| {row['max_abs_error']:.4g} V"
        )

    model.eval()
    for i, source in enumerate(sources[:N_PLOTS]):
        if gaussian:
            # rebuilt exactly: params from the file, seed as in generate._write_split
            # (first test file j=0: seed SEED + 1, per sample + i)
            with h5py.File(next(iter(datasets.values())).data_path, "r") as f:
                params = {k: f["params"][k][i] for k in f["params"]}
            torch.manual_seed(SEED + 1 + i)
            beam = _build_beam(params)
        else:
            beam = _build_astra_beam(DATA_DIR / "astra" / bundle / source)
        fig, _ = beam[0].plot_distribution(dimensions=("x", "y", "tau"))
        fig.suptitle(f"{'Gaussian' if gaussian else 'Astra'} beam {i}: {source}")
        _save_figures({f"beam_{i}": fig}, save_dir=figures_dir)

    sck = SpaceChargeKick(effect_length=torch.tensor(0.0))  # grid extents as in generate.py
    extent = torch.stack([sck.grid_extent_x, sck.grid_extent_y, sck.grid_extent_tau])
    for res, dataset in datasets.items():
        for i in range(min(N_PLOTS, len(dataset))):
            # (3,) in m, as in generate._grid. For Gaussian beams ``params`` holds the drawn
            # sigmas, which the sampled beam meets up to noise; only the plot axes use this.
            with h5py.File(dataset.data_path, "r") as f:
                sigmas = torch.tensor([f["params"][k][i] for k in ("sigma_x", "sigma_y", "sigma_tau")])
            cell_size = 2 * extent * sigmas / res
            item = dataset[i]
            with torch.no_grad():
                pred = predict(model, torch.utils.data.default_collate([item]), data_processor)
            plot_field_comparison(
                {"phi GT": item["y"][0], "phi Pred": pred[0, 0]},
                cell_size,
                title=f"{sources[i]} @ {res}: phi projections",
                name=f"phi_{res}_{i}",
                save_dir=figures_dir,
            )
            plot_central_cut(
                fields={"rho": item["x"][0], "phi GT": item["y"][0], "phi Pred": pred[0, 0]},
                title=f"{sources[i]} @ {res}: central cuts",
                name=f"central_cut_{res}_{i}",
                save_dir=figures_dir,
            )
    return 0


if __name__ == "__main__":
    if not 2 <= len(sys.argv) <= 3:
        raise SystemExit(__doc__)
    raise SystemExit(main(*sys.argv[1:]))
