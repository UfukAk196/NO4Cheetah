"""
Evaluates the model trained by ``train_model.py`` (on ``ParticleBeam.from_parameters``
beams only) on Astra beams only (``ParticleBeam.from_astra``), with the functions of
``scno.evaluate``: trained resolution vs. zero-shot super-resolution
(``DATA["test_resolutions"]``).

Loads ``outputs/models/final_model_*`` (``TFNO.from_checkpoint``) and the data processor
fitted in training (``final_model_data_processor.pt``), so the normalization is exactly
the one of the training run. The Astra samples come from
``data/astra/<BUNDLE>/*.astra.gz``; missing ``data/cheetah_sc_astra_<BUNDLE>_<res>.h5``
files are generated first (``generate_astra``).

Writes only to ``outputs/`` (``RUN`` = the given run, default: the latest one):
    tables/<RUN>/evaluation_<BUNDLE>.csv   rel. L2 of phi and force, absolute phi [V];
                                           mean and max over the samples, per resolution
    tables/<RUN>/samples_<BUNDLE>.csv      the same numbers per sample (+ Astra file name)
    figures/<RUN>/<BUNDLE>/beam_<i>.png    phase space of the first Astra beams
                                           (Cheetah ``ParticleBeam.plot_distribution``)
    figures/<RUN>/<BUNDLE>/phi_<res>_<i>.png, central_cut_<res>_<i>.png
                                           phi GT vs. Pred of these samples

Call: python exec/evaluate_model.py BUNDLE [RUN]
      e.g. python exec/evaluate_model.py space_charge_study_bundle_euxfel_5cm 2026-11-05_02
"""

import sys

import h5py
import pandas as pd
import torch
from neuralop.models import TFNO

from scno.config import DATA, DATA_DIR, FIGURES_DIR, MODELS_DIR, TABLES_DIR
from scno.data.dataset import CheetahH5Dataset, load_cheetah_sc
from scno.data.generate import _build_astra_beam, generate_astra, dataset_path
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

    in_channels = 5
    if model.in_channels != in_channels:
        raise ValueError(
            f"model has {model.in_channels} input channels,"
            f"DATA gives {in_channels}: config changed since training?"
        )
    if bundle is not None:
        paths = generate_astra(DATA_DIR, bundle, DATA["test_resolutions"])
        datasets = {res: CheetahH5Dataset(path) for res, path in paths.items()}
    else:
        paths = {dataset_path(DATA_DIR, bundle, res): res for res in DATA["test_resolutions"]}
        _, datasets, _ = load_cheetah_sc(**DATA, encode_output=False)
    
    with h5py.File(next(iter(paths.values())), "r") as f:
        sources = list(f["source"].asstr()[:])  # same file order at every resolution

    report, samples = {}, []
    for res, dataset in datasets.items():
        rows = []
        report[f"res_{res}"] = evaluate(model, dataset, data_processor, samples=rows)
        samples += [{"res": res, "source": sources[row["sample"]], **row} for row in rows]
    # Rows "res_<res>.<quantity>.<mean|max>", value
    eval_csv, samples_csv = tables_dir / f"evaluation_{bundle}.csv", tables_dir / f"samples_{bundle}.csv"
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
        # The beam is the same at every resolution, so it is loaded (slow, 1e6 particles) once.
        beam = _build_astra_beam(DATA_DIR / "astra" / bundle / source)
        fig, _ = beam[0].plot_distribution(dimensions=("x", "y", "tau"))
        fig.suptitle(f"Astra beam {i}: {source}")
        _save_figures({f"beam_{i}": fig}, save_dir=figures_dir)

    for res, dataset in datasets.items():
        for i in range(min(N_PLOTS, len(dataset))):
            # as in generate._grid: cell_size = 2 * grid_dimensions / grid_shape
            cell_size = 2 * dataset.grid_dimensions[i] / res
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
