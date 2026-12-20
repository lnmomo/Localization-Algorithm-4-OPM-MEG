"""Measure sensitivity to permuting multichannel frames within each input window."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import measure, plt
from opm_meg.models.evaluate_candidate_simnet import digest, predict
from opm_meg.localization.localize_real import load_model, read_waveforms

SEED = 20261217
REPEATS = 12


def inspect(wave, model, control, xyz, permutations, masks=None, share=None):
    peaks = control.argmax(axis=1)
    rows = []
    for repeat, order in enumerate(permutations):
        shuffled = predict(model, np.take_along_axis(wave, order[:, None, :], axis=2))
        other = shuffled.argmax(axis=1)
        shifts = np.linalg.norm(xyz[other] - xyz[peaks], axis=1)
        for i, shift in enumerate(shifts):
            row = dict(sample=i, repeat=repeat, unchanged_peak=int(other[i] == peaks[i]),
                       peak_shift_mm=float(shift))
            if masks is not None:
                before, after = (measure(m[i], masks[i], xyz, share) for m in (control, shuffled))
                row.update(peak_error_change_mm=after["peak_mm"] - before["peak_mm"],
                           dice_change=after["dice"] - before["dice"])
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "weights", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rng = np.random.default_rng(SEED)
    files = {Path(__file__).resolve()}
    rows, summary = [], []
    for asset in sorted((args.run / "origin-simnet-assets-0").glob("EPNC-*")):
        case = asset.name
        sim = args.run / "origin-common-0" / case
        real = args.run / "origin-simnet-results-0" / case
        epochs = args.run / "opm-input" / case / "opm-spike-epo.fif"
        paths = dict(epochs=epochs, assets=asset / "assets.npz", test=asset / "independent_test.npz")
        meta = json.loads((real / "summary.json").read_text(encoding="utf-8"))
        for name, path in paths.items():
            if digest(path) != meta[f"{name}_sha256"]:
                raise ValueError(f"{case}: {name} fingerprint differs")
        files.update(paths.values())
        files.update((real / "summary.json", real / "opm_source_maps.npz", sim / "predictions.npz"))
        wave, events, channels = read_waveforms(epochs)
        with np.load(paths["assets"]) as data:
            xyz, share = data["xyz_mm"], data["share_cm2"]
            if channels != data["channel_names"].tolist():
                raise ValueError(f"{case}: channel order differs")
        with np.load(paths["test"]) as data:
            sim_wave, masks = data["X"], data["P"].astype(bool)
        sim_wave -= sim_wave[:, :, :20].mean(axis=-1, keepdims=True)
        datasets = {"simulation": (sim_wave, masks), "real_opm": (wave, None)}
        orders = {label: rng.random((REPEATS, len(w), w.shape[-1])).argsort(axis=2)
                  for label, (w, _) in datasets.items()}
        with np.load(sim / "predictions.npz") as sim_maps, np.load(real / "opm_source_maps.npz") as real_maps:
            if not np.array_equal(real_maps["events"], events) or not np.array_equal(real_maps["xyz_mm"], xyz):
                raise ValueError(f"{case}: real map event or grid mismatch")
            for arm, mode in enumerate(("off", "on")):
                checkpoint = args.weights / f"origin-simnet-0-{case}-emd{arm}/best.pt"
                if digest(checkpoint) != meta["methods"][f"SimNet EMD-{mode}"]["checkpoint_sha256"]:
                    raise ValueError(f"{case}: checkpoint differs")
                files.add(checkpoint)
                model = load_model(checkpoint)
                expected = {"simulation": sim_maps[f"SimNet-{mode}"],
                            "real_opm": real_maps[f"SimNet EMD-{mode}"]}
                for dataset, (waves, truth) in datasets.items():
                    control = predict(model, waves)
                    if (not np.allclose(control, expected[dataset], rtol=2e-6, atol=1e-7)
                            or not np.array_equal(control.argmax(axis=1), expected[dataset].argmax(axis=1))):
                        raise ValueError(f"{case}/{mode}/{dataset}: control does not reproduce archive")
                    res = inspect(waves, model, control, xyz, orders[dataset], truth, share)
                    key = dict(case=case, emd=mode, dataset=dataset)
                    rows.extend(dict(key, event=events[row["sample"]] if truth is None else "",
                                     **row) for row in res)
                    shift = np.array([row["peak_shift_mm"] for row in res])
                    summary.append(dict(key, n=len(waves), permutations=REPEATS,
                                        unchanged_fraction=float(np.mean(shift == 0)),
                                        median_peak_shift_mm=float(np.median(shift)),
                                        median_peak_error_change_mm=float(np.median(
                                            [row["peak_error_change_mm"] for row in res])) if truth is not None else "",
                                        median_dice_change=float(np.median(
                                            [row["dice_change"] for row in res])) if truth is not None else ""))
        print(case, flush=True)
    args.output.mkdir(parents=True)
    # Use a consistent schema for simulated scores and real coordinates.
    for row in rows:
        row.setdefault("peak_error_change_mm", "")
        row.setdefault("dice_change", "")
    write_csv(args.output / "per_permutation.csv", rows)
    write_csv(args.output / "per_case.csv", summary)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, dataset in zip(axes, ("simulation", "real_opm"), strict=True):
        items = [row for row in summary if row["dataset"] == dataset]
        for i, row in enumerate(items):
            color = "#147a83" if row["emd"] == "on" else "#b46950"
            ax.barh(i, row["unchanged_fraction"], color=color)
        ax.set_yticks(range(len(items)), [f'{r["case"]} · EMD {r["emd"]}' for r in items])
        ax.set(title=dataset.replace("_", " "), xticks=[0, .25, .5, .75, 1],
               xlim=(0, 1), xlabel="Fraction of identical peak locations")
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    figure.suptitle("SimNet after shuffling the order of multichannel frames")
    figure.savefig(args.output / "unchanged_peaks.png", dpi=155)
    plt.close(figure)
    (args.output / "provenance.json").write_text(json.dumps(dict(
        seed=SEED, repeats=REPEATS, files={str(path): digest(path) for path in sorted(files)}),
        indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
