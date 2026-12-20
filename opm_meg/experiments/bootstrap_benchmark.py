"""Summarize paired uncertainty for the saved single-source benchmark."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from opm_meg.experiments.compare_benchmark_gain import load

METRICS = {
    "peak_mm": "Peak distance (mm)",
    "centroid_mm": "Centroid distance (mm)",
    "dice": "Dice overlap",
    "area_error_cm2": "Area error (cm²)",
    "transport_mm": "Full-map EMD (mm)",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("transport_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    benchmark = load(args.benchmark)
    transport = load(args.transport_run)
    provenance = json.loads((args.transport_run / "summary.json").read_text(encoding="utf-8"))
    for name in ("test_data.npz", "predictions.npz"):
        digest = hashlib.sha256((args.benchmark / name).read_bytes()).hexdigest()
        if digest != provenance["sha256"][name]:
            raise ValueError(f"Transport results were computed from different {name}")
    if benchmark.keys() != transport.keys():
        raise ValueError("Expected identical method and sample keys")
    sample_ids = sorted({sample for _, sample in benchmark})
    if len(sample_ids) < 2:
        raise ValueError("At least two paired simulations are required")
    n_boot = 10000
    seed = 20261217
    index = np.random.default_rng(seed).integers(0, len(sample_ids), size=(n_boot, len(sample_ids)))
    comparisons = {f"SimNet seed {seed}": (f"SimNet-on-s{seed}", f"SimNet-off-s{seed}")
                   for seed in range(3)}
    comparisons["Two-stage vs single-stage"] = ("TS-Champagne-NL adaptation", "Champagne-NL")
    rows = []
    for title, (method, reference) in comparisons.items():
        for metric in METRICS:
            table = transport if metric == "transport_mm" else benchmark
            delta = np.array([float(table[method, i][metric])-float(table[reference, i][metric])
                              for i in sample_ids])
            if not np.isfinite(delta).all():
                raise ValueError("Paired scores must be finite")
            bootstrap = np.median(delta[index], axis=1)
            lo, hi = np.percentile(bootstrap, [2.5, 97.5])
            rows.append(dict(contrast=title, method=method, reference=reference, metric=metric,
                             n=len(delta), median=np.median(delta), lower_95=lo, upper_95=hi))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "paired_intervals.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    inputs = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in
              (args.benchmark/"per_sample.csv", args.transport_run/"per_sample.csv", Path(__file__))}
    (args.output/"summary.json").write_text(json.dumps(
        dict(samples=len(sample_ids), n_resamples=n_boot, seed=seed, sha256=inputs), indent=2),
        encoding="utf-8")
    fig, axes = plt.subplots(1, len(METRICS), figsize=(17, 4), layout="constrained", sharey=True)
    for ax, (metric, label) in zip(axes, METRICS.items()):
        for i, row in enumerate(r for r in rows if r["metric"] == metric):
            ax.plot([row["lower_95"], row["upper_95"]], [i, i], color="#2c657c")
            ax.scatter(row["median"], i, color="#2c657c", zorder=3)
        ax.axvline(0, ls="--", color="#9d6256", linewidth=1)
        ax.set(xlabel=label, yticks=range(len(comparisons)), yticklabels=list(comparisons))
        ax.grid(axis="x", alpha=.22)
    axes[0].invert_yaxis()
    fig.suptitle("Paired median change and 95% bootstrap intervals on common simulations")
    fig.savefig(args.output / "paired_intervals.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
