"""Report fixed-split SimNet seed repetitions for the EPNC-012 registration check."""

import argparse
import json
from pathlib import Path

import numpy as np
from mne.transforms import apply_trans

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.compare_squid_reference import compare
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.data.prepare_squid_pairs import head_to_mri

CASE = "EPNC-012"
METHODS = ("SimNet EMD-off", "SimNet EMD-on")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run = args.run
    coreg = run / "coreg-python-batch" / CASE
    ref_path = run / "reproduced/squid_dipoles.csv"
    squid = coreg / "squid/opm-candidate-trans.fif"
    ref = apply_trans(head_to_mri(squid), coordinates(
        [r for r in read_table(ref_path) if r["case"] == CASE], "") / 1000) * 1000
    if len(ref) != 58:
        raise ValueError("Unexpected SQUID point count")
    files = {ref_path, squid, Path(__file__)}
    epochs = run / "opm-input" / CASE / "opm-spike-epo.fif"
    files.add(epochs)
    epoch_sha = digest(epochs)
    split = run.parent / f"origin-simnet-0-{CASE}-emd0/split.json"
    split_sha = digest(split)
    rows, paired = [], []
    original = {}
    event_ids = None
    for geometry, assets, original_results, original_weights, trans in (
        ("nominal", "origin-simnet-assets-0", "origin-simnet-results-0", "origin-simnet-0",
         coreg / "opm/opm-candidate-trans.fif"),
        ("lpa10", "opm-lpa-simnet-assets", "opm-lpa-simnet-results", "lpa10-simnet",
         run / "opm-lpa-sensitivity-v2" / CASE / "lpa-10-trans.fif"),
    ):
        test = run / assets / CASE / "independent_test.npz"
        asset = test.with_name("assets.npz")
        files.update((test, asset, trans))
        test_sha, asset_sha = digest(test), digest(asset)
        registration = head_to_mri(trans)
        for seed in range(3):
            prefix = f"lpa-seed-{geometry}-s{seed}"
            result = run / (prefix if seed else original_results) / CASE
            weights = prefix if seed else original_weights
            paths = [result / name for name in ("summary.json", "opm_points.csv", "independent_simulation.csv")]
            files.update(paths)
            meta = json.loads(paths[0].read_text(encoding="utf-8"))
            if (meta["test_sha256"], meta["epochs_sha256"], meta["assets_sha256"]) != (test_sha, epoch_sha, asset_sha):
                raise ValueError(f"{result}: simulation or real input differs")
            opm = group_events(read_table(paths[1]), CASE)
            if event_ids is None:
                event_ids = sorted(opm[METHODS[0]])
            if opm.keys() != set(METHODS) or len(event_ids) != 102 or any(
                    group.keys() != set(event_ids) for group in opm.values()):
                raise ValueError(f"{result}: different OPM event inventory")
            sim = read_table(paths[2])
            if len(sim) != 400 or {(r["method"], int(r["sample"])) for r in sim} != {
                    (name, i) for name in METHODS for i in range(200)}:
                raise ValueError(f"{result}: different independent simulation sample inventory")
            for arm, method in enumerate(METHODS):
                folder = run.parent / f"{weights}-{CASE}-emd{arm}"
                checkpoint, manifest = folder / "best.pt", folder / "split.json"
                files.update((checkpoint, manifest))
                if (digest(manifest) != split_sha
                        or digest(checkpoint) != meta["methods"][method]["checkpoint_sha256"]):
                    raise ValueError(f"{folder}: split or checkpoint differs")
                xyz = apply_trans(registration, coordinates(
                    [opm[method][event] for event in event_ids], "peak_") / 1000) * 1000
                key = dict(seed=seed, method=method)
                distance = compare(xyz, np.ones(len(xyz)), ref)["wasserstein_mm"]
                group = [r for r in sim if r["method"] == method]
                peak = float(np.median([float(r["peak_mm"]) for r in group]))
                dice = float(np.median([float(r["dice"]) for r in group]))
                rows.append(dict(key, geometry=geometry, opm_points=len(xyz), squid_points=len(ref),
                                 simulated_samples=len(group), sq_distance_mm=distance,
                                 simulation_peak_mm=peak, simulation_dice=dice))
                if geometry == "nominal":
                    original[seed, method] = xyz, distance, peak
                else:
                    initial, value, error = original[seed, method]
                    paired.append(dict(key, distance_change_mm=distance-value,
                                       simulation_peak_change_mm=peak-error,
                                       median_event_shift_mm=float(np.median(np.linalg.norm(xyz-initial, axis=1)))))
    args.output.mkdir(parents=True)
    write_csv(args.output / "by_seed.csv", rows)
    write_csv(args.output / "registration_changes.csv", paired)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, field, title in zip(axes, ("sq_distance_mm", "simulation_peak_mm"),
                                ("Distance to SQUID", "Simulated peak error"), strict=True):
        for i, method in enumerate(METHODS):
            group = [row for row in rows if row["method"] == method]
            for seed in range(3):
                values = [row[field] for row in group if row["seed"] == seed]
                ax.plot([0, 1], values, marker="o", alpha=.75, color=("#a85540", "#147782")[i],
                        label=method if seed == 0 else None)
        ax.set(title=title, ylabel="mm", xticks=[0, 1], xticklabels=["Nominal", "Higher LPA weight"])
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8)
    fig.suptitle(f"{CASE} · three training seeds, one fixed split")
    fig.savefig(args.output / "seed_comparison.png", dpi=160)
    plt.close(fig)
    (args.output / "provenance.json").write_text(json.dumps(
        {str(path): digest(path) for path in sorted(files)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
