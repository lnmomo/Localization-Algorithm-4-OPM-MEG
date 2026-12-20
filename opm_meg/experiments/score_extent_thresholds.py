"""Evaluate region metrics across fixed relative thresholds on saved source maps."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


THRESHOLDS = (.25, .4, .5, .6, .75)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    truth_path = args.run / "test_data.npz"
    prediction_path = args.run / "predictions.npz"
    with np.load(truth_path) as data:
        truth = data["P"].astype(bool)
        share = data["share_cm2"]
    if not truth.any(axis=1).all() or not np.isfinite(share).all() or not (share > 0).all():
        raise ValueError("Expected nonempty truth regions and positive point areas")
    true_area = truth @ share
    rows = []
    values = {}
    with np.load(prediction_path) as predictions:
        for name in predictions.files:
            if name == "ECD-grid":
                continue
            maps = predictions[name].astype(float)
            if (maps.shape != truth.shape or not np.isfinite(maps).all()
                    or not (maps.max(axis=1) > 0).all() or (maps < 0).any()):
                raise ValueError(f"Invalid source maps for {name}")
            for threshold in THRESHOLDS:
                active = maps >= threshold * maps.max(axis=1, keepdims=True)
                area = active @ share
                dice = 2*((active & truth) @ share)/(area + true_area)
                error = np.abs(area - true_area)
                values[name, threshold] = dice, error
                rows.extend(dict(method=name, threshold=threshold, sample=i,
                                 dice=d, area_error_cm2=e)
                            for i, (d, e) in enumerate(zip(dice, error)))
    comparisons = {f"SimNet seed {i}": (f"SimNet-on-s{i}", f"SimNet-off-s{i}") for i in range(3)}
    comparisons["Two-stage Champagne-NL"] = ("TS-Champagne-NL adaptation", "Champagne-NL")
    pairs = []
    for contrast, (method, reference) in comparisons.items():
        for threshold in THRESHOLDS:
            dice, error = (a-b for a, b in zip(values[method, threshold], values[reference, threshold]))
            pairs.append(dict(contrast=contrast, threshold=threshold, n=len(dice),
                              dice=np.median(dice), area_error_cm2=np.median(error)))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in (("per_sample.csv", rows), ("paired_medians.csv", pairs)):
        with (args.output/name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (truth_path, prediction_path, Path(__file__))}
    (args.output/"summary.json").write_text(json.dumps(
        dict(samples=len(truth), thresholds=THRESHOLDS, sha256=sources), indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, key, label in zip(axes, ("dice", "area_error_cm2"), ("Dice overlap", "Area error (cm²)")):
        for contrast in comparisons:
            ax.plot(np.array(THRESHOLDS)*100, [r[key] for r in pairs if r["contrast"] == contrast],
                    marker="o", label=contrast)
        ax.axhline(0, color="#8b8b8b", ls=":")
        ax.axvline(50, color="#8b8b8b", ls=":")
        ax.set(xlabel="Threshold (% of each map peak)", ylabel=f"Paired median change in {label}")
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=8)
    fig.savefig(args.output/"extent_thresholds.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
