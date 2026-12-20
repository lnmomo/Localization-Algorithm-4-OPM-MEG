"""Measure peak bias for noiseless point sources on the benchmark lead field."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from opm_meg.evaluation.benchmark_sources import ASSETS, min_norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(ASSETS) as asset:
        xyz = asset["xyz_mm"].astype(float)
        lead = asset["L"].astype(float)
    g = lead / np.median(np.linalg.norm(lead, axis=0))
    true_index = np.arange(len(xyz))
    rows = []
    summary = {}
    curves = {}
    for method, kernel in min_norm(g).items():
        # Each column is the reconstructed map for a source at one known point.
        response = np.abs(kernel @ g)
        peaks = response.argmax(axis=0)
        distance = np.linalg.norm(xyz[peaks] - xyz, axis=1)
        summary[method] = dict(exact_peaks=int(np.sum(peaks == true_index)),
                               median_mm=float(np.median(distance)), max_mm=float(distance.max()))
        curves[method] = distance
        rows.extend(dict(method=method, true_index=i, peak_index=p, peak_error_mm=d)
                    for i, p, d in zip(true_index, peaks, distance))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "point_sources.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (ASSETS, Path(__file__), Path(__file__).parents[1] / "evaluation/benchmark_sources.py")}
    (args.output / "summary.json").write_text(json.dumps(
        dict(points=len(xyz), methods=summary, sha256=hashes), indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for method, distance in curves.items():
        ax.ecdf(distance, label=method)
    ax.set(xlabel="Peak-to-source distance (mm)", ylabel="Fraction of source points",
           title=f"Noiseless matched lead field · {len(xyz)} fixed-direction point sources")
    ax.grid(alpha=.2)
    ax.legend()
    fig.savefig(args.output / "point_error_ecdf.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
