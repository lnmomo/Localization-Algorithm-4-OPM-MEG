"""Describe paired SimNet predictions on real OPM signals without reference labels."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    with (args.run / "opm_points.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    points = {}
    for row in rows:
        key = int(row["epoch_row"]), row["method"]
        if key in points or row["coordinate_space"] != "head_mm":
            raise ValueError("Expected unique predictions in OPM head coordinates")
        points[key] = row
    with np.load(args.run / "source_maps.npz") as data:
        events, xyz = data["events"], data["xyz_mm"]
    out = args.run / datetime.now().strftime("ablation-%Y%m%d-%H%M%S")
    out.mkdir()
    paired = []
    n_rows = (len(events) + 1) // 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(10, 4*n_rows),
                             layout="constrained", squeeze=False)
    labels = {"off": "EMD off", "on": "EMD on"}
    for i, event in enumerate(events):
        ax = axes.flat[i]
        ax.scatter(xyz[:, 0], xyz[:, 2], s=2, c="#dedfe1")
        ax.set(title=event, xlabel="Head X (mm)", ylabel="Head Z (mm)", aspect="equal")
        for seed in range(3):
            positions = {}
            for mode in ("off", "on"):
                row = points[i, f"SimNet-{mode}-s{seed}"]
                if row["event"] != event:
                    raise ValueError("Event label conflicts with the saved source maps")
                positions[mode] = {key: np.array([float(row[f"{key}_{axis}_mm"]) for axis in "xyz"])
                                   for key in ("peak", "centroid")}
            distance = {key: float(np.linalg.norm(positions["on"][key]-positions["off"][key]))
                        for key in ("peak", "centroid")}
            paired.append(dict(epoch_row=i, event=event, seed=seed,
                               peak_shift_mm=distance["peak"], centroid_shift_mm=distance["centroid"]))
            x0, _, z0 = positions["off"]["peak"]
            x1, _, z1 = positions["on"]["peak"]
            ax.plot((x0, x1), (z0, z1), alpha=.45, color="#758392")
            ax.scatter(x0, z0, marker="o", c="#247888", label=labels["off"] if seed == 0 else None)
            ax.scatter(x1, z1, marker="x", c="#af4539", label=labels["on"] if seed == 0 else None)
        if i == 0:
            ax.legend()
    with (out / "paired_shifts.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    for ax in axes.flat[len(events):]:
        ax.set_axis_off()
    fig.suptitle("SimNet peak displacement under the EMD ablation · OPM only")
    fig.savefig(out / "peak_shifts.png", dpi=150)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
