"""Score the saved benchmark maps with spatial transport and a multi-peak distance."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
from scipy.spatial.distance import cdist


def transport(cost, truth, prediction):
    """Compute exact normalized transport, with unthresholded map mass."""
    support = prediction > 0
    p = truth / truth.sum()
    q = prediction[support] / prediction[support].sum()
    return float(ot.emd2(p, q, cost[:, support], numItermax=1_000_000, numThreads=1))


def peak_distance(map_values, grid, center, neighbors):
    """Use FLEX-AP's 75% cutoff and symmetric nearest-peak scoring."""
    candidates = np.flatnonzero(map_values >= .75 * map_values.max())
    peaks = [i for i in candidates if np.all(map_values[i] > map_values[neighbors[i]])]
    if not peaks:
        peaks = [map_values.argmax()]
    distances = np.linalg.norm(grid[peaks] - center, axis=1)
    return float((distances.min() + distances.mean()) / 2), len(peaks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    data_file = args.run / "test_data.npz"
    maps_file = args.run / "predictions.npz"
    with np.load(data_file) as data:
        grid = data["grid_mm"]
        share = data["share_cm2"]
        masks = data["P"].astype(bool)
    with np.load(maps_file) as maps:
        predictions = {key: maps[key].astype(float) for key in maps.files}
    if any(m.shape != masks.shape or not np.isfinite(m).all() or np.any(m < 0)
           or np.any(m.sum(axis=1) <= 0) for m in predictions.values()):
        raise ValueError("Expected finite nonnegative maps with nonzero mass on the benchmark grid")
    if not masks.any(axis=1).all() or not np.all(share > 0):
        raise ValueError("Expected nonempty truth masks and positive point areas")

    distances = cdist(grid, grid)
    nearest = np.argsort(distances, axis=1, kind="stable")[:, 1:9]
    neighbors = [set(indices[distances[i, indices] <= 15]) for i, indices in enumerate(nearest)]
    for i, adjacent in enumerate(neighbors):
        for j in adjacent:
            neighbors[j].add(i)
    neighbors = [np.array(sorted(indices), dtype=int) for indices in neighbors]
    rows = []
    for i, mask in enumerate(masks):
        truth_mass = share[mask]
        center = np.average(grid[mask], weights=truth_mass, axis=0)
        cost = distances[mask]
        for name, maps in predictions.items():
            values = maps[i]
            mle, n_peaks = peak_distance(values, grid, center, neighbors)
            rows.append(dict(sample=i, method=name,
                             transport_mm=transport(cost, truth_mass, values * share),
                             symmetric_peak_mm=mle, n_peaks=n_peaks))
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(masks)}", flush=True)

    out = args.run / datetime.now().strftime("transport-%Y%m%d-%H%M%S")
    out.mkdir()
    with (out / "per_sample.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {name: [row for row in rows if row["method"] == name] for name in predictions}
    metrics = ("transport_mm", "symmetric_peak_mm", "n_peaks")
    medians = {name: {key: float(np.median([r[key] for r in group])) for key in metrics}
               for name, group in groups.items()}
    ablation = {
        str(seed): float(np.median(
            np.array([r["transport_mm"] for r in groups[f"SimNet-on-s{seed}"]])
            - np.array([r["transport_mm"] for r in groups[f"SimNet-off-s{seed}"]])
        )) for seed in range(3)
    }
    provenance = {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                  for file in (data_file, maps_file, Path(__file__))}
    (out / "summary.json").write_text(json.dumps(
        dict(samples=len(masks), medians=medians, paired_emd_on_minus_off=ablation,
             pot=ot.__version__, sha256=provenance), indent=2, allow_nan=False), encoding="utf-8")
    names = sorted(groups, key=lambda name: medians[name]["transport_mm"], reverse=True)
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    ax.boxplot([[r["transport_mm"] for r in groups[name]] for name in names],
               tick_labels=names, orientation="horizontal")
    ax.set(xlabel="Earth Mover’s Distance to simulated source distribution (mm)",
           title=f"Full source maps on {len(masks)} common simulated inputs")
    ax.grid(axis="x", alpha=.25)
    fig.savefig(out / "transport.png", dpi=150)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
