"""Verify and summarize the common simulation benchmark across sensor origin hypotheses."""

import argparse
import json
from pathlib import Path

import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.experiments.compare_benchmark_gain import load
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


OFFSETS = (-6, 0, 6)
METRICS = ("peak_mm", "centroid_mm", "dice", "area_error_cm2")


def checked_rows(run, case, offset, reference_truth, mismatch=False):
    held_fixed = mismatch and offset != 0
    bench = run / f"origin-{'mismatch' if held_fixed else 'common'}-{offset}" / case
    assets = run / f"origin-simnet-assets-{offset}" / case / "independent_test.npz"
    provenance = json.loads((bench / "provenance.json").read_text(encoding="utf-8"))
    forward = run / f"origin-fwd-{offset}" / case / "opm-point-sphere-fwd.fif"
    inverse = run / "origin-fwd-0" / case / forward.name if held_fixed else forward
    if (provenance["test_sha256"] != digest(assets)
            or provenance.get("generation_forward_sha256", provenance["forward_sha256"]) != digest(forward)
            or provenance["forward_sha256"] != digest(inverse)):
        raise ValueError(f"{case}/{offset}: test or forward fingerprint differs")
    with np.load(assets) as data:
        for key, values in reference_truth.items():
            if not np.array_equal(data[key], values):
                raise ValueError(f"{case}/{offset}: {key} differs across test inputs")
    rows = load(bench)
    scores = run / f"origin-simnet-results-{0 if held_fixed else offset}" / case
    settings = json.loads((scores / "summary.json").read_text(encoding="utf-8"))
    checkpoints = {key.replace(" EMD", ""): record["checkpoint_sha256"]
                   for key, record in settings["methods"].items()}
    if checkpoints != provenance["checkpoints"] or (
            not held_fixed and settings["test_sha256"] != provenance["test_sha256"]):
        raise ValueError(f"{case}/{offset}: independent SimNet inputs differ")
    if held_fixed:
        return rows
    models = read_table(scores / "independent_simulation.csv")
    for row in models:
        key = (row["method"].replace(" EMD", ""), int(row["sample"]))
        if any(not np.isclose(float(rows[key][metric]), float(row[metric]), atol=1e-8, rtol=1e-7)
               for metric in METRICS):
            raise ValueError(f"{case}/{offset}: SimNet score differs from independent evaluation")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mismatch", action="store_true", help="Use fixed zero-offset inverse results")
    args = parser.parse_args()
    cases = sorted(path.name for path in (args.run / "origin-common-0").glob("EPNC-*"))
    if not cases or any(sorted(path.name for path in
            (args.run / f"origin-{'mismatch' if args.mismatch and offset else 'common'}-{offset}")
            .glob("EPNC-*")) != cases for offset in OFFSETS):
        raise ValueError("Expected matching case inventories at all offsets")
    results = []
    for case in cases:
        with np.load(args.run / "origin-simnet-assets-0" / case / "independent_test.npz") as data:
            truth = {key: data[key] for key in data.files if key != "X"}
        by_offset = {offset: checked_rows(args.run, case, offset, truth, args.mismatch)
                     for offset in OFFSETS}
        matched = ({offset: checked_rows(args.run, case, offset, truth) for offset in OFFSETS}
                   if args.mismatch else {})
        methods = list(dict.fromkeys(name for name, _ in by_offset[0]))
        n = len(truth["P"])
        expected = {(name, sample) for name in methods for sample in range(n)}
        if len(methods) != 11 or n != 200 or any(rows.keys() != expected for rows in by_offset.values()):
            raise ValueError(f"{case}: expected 11 methods and 200 samples at all offsets")
        for name in methods:
            keys = [(name, sample) for sample in range(n)]
            for offset, rows in by_offset.items():
                result = dict(case=case, method=name, offset_mm=offset, n=n)
                for metric in METRICS:
                    values = np.array([float(rows[key][metric]) for key in keys])
                    baseline = np.array([float(by_offset[0][key][metric]) for key in keys])
                    result[metric] = float(np.median(values))
                    result[f"paired_delta_{metric}"] = float(np.median(values - baseline))
                    if matched:
                        control = np.array([float(matched[offset][key][metric]) for key in keys])
                        result[f"paired_delta_vs_matched_{metric}"] = float(np.median(values - control))
                results.append(result)
    args.output.mkdir(parents=True)
    write_csv(args.output / "per_case_method_offset.csv", results)
    fig, axes = plt.subplots(1, len(cases), figsize=(12, 4.5), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, case in zip(axes.flat, cases, strict=True):
        rows = [row for row in results if row["case"] == case]
        for name in dict.fromkeys(row["method"] for row in rows):
            selected = [row for row in rows if row["method"] == name]
            ax.plot([row["offset_mm"] for row in selected], [row["peak_mm"] for row in selected],
                    marker="o", ms=3, label=name)
        ax.set(title=case, xticks=OFFSETS)
        ax.grid(alpha=.2)
    axes[0,-1].legend(fontsize=7, bbox_to_anchor=(1,1), loc="upper left")
    fig.supxlabel("Sensor origin offset along local Z (mm)")
    fig.supylabel("Median simulated peak error (mm)")
    fig.suptitle("Zero-offset inverse on three simulated sensor origins" if args.mismatch else
                 "Common simulations under three candidate sensor origins")
    fig.savefig(args.output / "peak_error_by_offset.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
