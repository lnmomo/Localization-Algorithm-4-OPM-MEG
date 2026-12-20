"""Summarize the matched EMD ablation across patient geometries."""

import argparse
import json
from pathlib import Path

import numpy as np
import ot
from mne.transforms import apply_trans
from scipy.spatial.distance import cdist

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.data.prepare_squid_pairs import head_to_mri
from opm_meg.experiments.report_origin_benchmark import inventory

MODES = ("off", "on")
OFFSETS = (-6, 0, 6)
METRICS = {"peak_mm": "Peak error (mm)", "centroid_mm": "Centroid error (mm)",
           "dice": "Area-weighted Dice", "area_error_cm2": "Area error (cm²)"}
SEED = 20261217


def summarize(delta, draws):
    low, high = np.quantile(draws, [.025, .975])
    return dict(delta=float(delta), lower_95=float(low), upper_95=float(high),
                fraction_draws_below_zero=float(np.mean(draws < 0)))


def sim_rows(path, indices):
    source = [row for row in read_table(path) if row["method"] in ("SimNet-off", "SimNet-on")]
    rows = {(row["method"], int(row["sample"])): row for row in source}
    expected = {(f"SimNet-{mode}", i) for mode in MODES for i in range(indices.shape[1])}
    if len(source) != len(expected) or rows.keys() != expected:
        raise ValueError(f"{path}: incomplete or duplicate simulation ablation")
    summaries = []
    for metric in METRICS:
        off, on = (np.array([float(rows[f"SimNet-{mode}", i][metric]) for i in
                             range(indices.shape[1])]) for mode in MODES)
        delta = on - off
        if not np.isfinite(delta).all():
            raise ValueError(f"{path}: nonfinite {metric}")
        summaries.append(dict(metric=metric, n=len(delta), off=float(np.median(off)),
                              on=float(np.median(on)),
                              **summarize(np.median(delta), np.median(delta[indices], axis=1))))
    return summaries


def weighted_distance(cost, a, b):
    # Collapse repeated bootstrap points into their empirical masses.
    return float(ot.emd2(a, b, cost, check_marginals=True))


def real_row(path, case, opm_transform, squid, weights, anchor):
    groups = group_events(read_table(path), case)
    keys = [f"SimNet EMD-{mode}" for mode in MODES]
    events = sorted(groups[keys[0]])
    if set(groups) != set(keys) or groups[keys[0]].keys() != groups[keys[1]].keys():
        raise ValueError(f"{path}: OPM event pairing mismatch")
    a, b = weights
    if (a.shape[1], b.shape[1]) != (len(events), len(squid)):
        raise ValueError(f"{path}: OPM or SQUID event inventory changed")
    costs = [cdist(apply_trans(opm_transform, coordinates(
        [groups[key][event] for event in events], "peak_") / 1000) * 1000, squid) for key in keys]
    uniform = np.full(len(events), 1/len(events)), np.full(len(squid), 1/len(squid))
    off, on = [weighted_distance(cost, *uniform) for cost in costs]
    if not np.allclose([off, on], anchor, rtol=0, atol=1e-7):
        raise ValueError(f"{path}: full-sample Wasserstein distances differ from the archived comparison")
    draws = np.fromiter((weighted_distance(costs[1], x, y) - weighted_distance(costs[0], x, y)
                         for x, y in zip(a, b, strict=True)), dtype=float, count=len(a))
    return dict(opm_points=len(events), squid_points=len(squid), off=off, on=on,
                **summarize(on - off, draws))


def plot(simulation, real, output):
    panels = [(label, [row for row in simulation if row["metric"] == metric])
              for metric, label in METRICS.items()]
    panels.append(("Distance to SQUID (mm)", real))
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 5), sharey=True, layout="constrained")
    labels = [f'{row["case"]}  {row["offset_mm"]:+d} mm' for row in real]
    for ax, (metric, rows) in zip(axes, panels, strict=True):
        for i, row in enumerate(rows):
            color = "#19777b" if row["offset_mm"] == 0 else "#70858e"
            ax.hlines(i, row["lower_95"], row["upper_95"], color=color)
            ax.scatter(row["delta"], i, color=color, s=18, zorder=3)
        ax.axvline(0, color="#b27262", ls="--", lw=.9)
        ax.set(xlabel=metric, yticks=range(len(labels)), yticklabels=labels)
        ax.grid(axis="x", alpha=.22)
    axes[0].invert_yaxis()
    fig.suptitle("SimNet EMD on minus off · fixed checkpoints and patient geometries")
    fig.savefig(output / "emd_ablation.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--real-repeats", type=int, default=500)
    args = parser.parse_args()
    if args.real_repeats < 2:
        parser.error("--real-repeats must be at least two")
    run = args.run
    reference = run / "reproduced/squid_dipoles.csv"
    agreement = run / "origin-agreement-all/per_case.csv"
    ref = read_table(reference)
    anchor = inventory(agreement, "offset_local_z_mm", {})
    files = {reference, agreement}
    rng = np.random.default_rng(SEED)
    sim, real = [], []
    for case in sorted({row["case"] for row in ref}):
        coreg = run / "coreg-python-batch" / case
        trans = [coreg / device / "opm-candidate-trans.fif" for device in ("opm", "squid")]
        files.update(trans)
        opm, mri = map(head_to_mri, trans)
        squid = apply_trans(mri, coordinates([row for row in ref if row["case"] == case], "") / 1000) * 1000
        n_opm = int(anchor[case, 0, "SimNet EMD-off"]["opm_points"])
        weights = [rng.multinomial(n, np.full(n, 1/n), size=args.real_repeats) / n
                   for n in (n_opm, len(squid))]
        indices = rng.integers(200, size=(10000, 200))
        case_events = None
        for offset in OFFSETS:
            common = run / f"origin-common-{offset}" / case
            separate = run / f"origin-simnet-results-{offset}" / case
            path = separate / "opm_points.csv"
            point_rows = read_table(path)
            events = {row["event"] for row in point_rows}
            if case_events is None:
                case_events = events
            if events != case_events:
                raise ValueError(f"{case}: OPM event IDs differ across geometry settings")
            archive = json.loads((common / "provenance.json").read_text(encoding="utf-8"))
            metadata = json.loads((separate / "summary.json").read_text(encoding="utf-8"))
            epochs = run / "opm-input" / case / "opm-spike-epo.fif"
            if (archive["test_sha256"] != metadata["test_sha256"]
                    or metadata["epochs_sha256"] != digest(epochs)
                    or any(archive["checkpoints"][f"SimNet-{mode}"]
                           != metadata["methods"][f"SimNet EMD-{mode}"]["checkpoint_sha256"]
                           for mode in MODES)):
                raise ValueError(f"{case}/{offset}: inconsistent simulation and OPM provenance")
            files.update((common / "per_sample.csv", common / "provenance.json", path,
                          separate / "summary.json", epochs))
            key = dict(case=case, offset_mm=offset)
            sim.extend(dict(key, **row) for row in sim_rows(common / "per_sample.csv", indices))
            full_distances = [float(anchor[case, offset, f"SimNet EMD-{mode}"]["wasserstein_mm"])
                              for mode in MODES]
            real.append(dict(key, **real_row(path, case, opm, squid, weights, full_distances)))
            print(case, offset, flush=True)
    args.output.mkdir(parents=True)
    write_csv(args.output / "simulation_paired.csv", sim)
    write_csv(args.output / "squid_resampling.csv", real)
    plot(sim, real, args.output)
    files.add(Path(__file__))
    (args.output / "provenance.json").write_text(json.dumps(dict(
        seed=SEED, simulation_resamples=10000, real_resamples=args.real_repeats,
        files={str(path): digest(path) for path in sorted(files)}), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
