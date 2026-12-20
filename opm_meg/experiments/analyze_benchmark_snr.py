"""Summarize existing benchmark predictions by signal-to-noise ratio."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BANDS = ((-20, -10), (-10, 0), (0, 10))
METRICS = ("peak_mm", "centroid_mm", "dice", "area_error_cm2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    by_method = {}
    with (args.benchmark / "per_sample.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows = by_method.setdefault(row["method"], {})
            sample = int(row["sample"])
            if sample in rows:
                raise ValueError(f"Duplicate prediction: {row['method']}, {sample}")
            rows[sample] = row
    if not by_method:
        raise ValueError("No benchmark predictions")
    first = next(iter(by_method.values()))
    if any(rows.keys() != first.keys() or any(rows[i]["snr_db"] != first[i]["snr_db"]
           for i in first) for rows in by_method.values()):
        raise ValueError("Expected identical samples and SNR for every method")

    records = []
    paired = []
    for lo, hi in BANDS:
        band = f"[{lo}, {hi})"
        ids = [i for i, row in first.items() if lo <= float(row["snr_db"]) < hi]
        if not ids:
            raise ValueError(f"No samples in {band} dB")
        for method, rows in by_method.items():
            result = {"method": method, "snr_db_band": band, "n": len(ids)}
            for metric in METRICS:
                values = [float(rows[i][metric]) for i in ids if rows[i][metric]]
                result[metric] = float(np.median(values)) if values else None
            records.append(result)
        for seed in range(3):
            off, on = (by_method[f"SimNet-{mode}-s{seed}"] for mode in ("off", "on"))
            result = {"seed": seed, "snr_db_band": band, "n": len(ids)}
            for metric in METRICS:
                result[metric] = float(np.median(
                    [float(on[i][metric]) - float(off[i][metric]) for i in ids]))
            paired.append(result)

    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("snr_method_medians.csv", records), ("snr_emd_paired_delta.csv", paired)):
        with (args.output / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, (key, title, unit) in zip(axes, (
            ("peak_mm", "EMD effect on peak distance", "mm"),
            ("area_error_cm2", "EMD effect on area error", "cm²"))):
        for seed in range(3):
            rows = [row for row in paired if row["seed"] == seed]
            ax.plot([f"{r['snr_db_band']}\nn={r['n']}" for r in rows],
                    [r[key] for r in rows], marker="o", label=f"Seed {seed}")
        ax.axhline(0, color="gray", lw=1)
        ax.set(title=title, xlabel="Input SNR (dB)", ylabel=f"Median paired on − off ({unit})")
        ax.legend()
        ax.grid(axis="y", alpha=.25)
    fig.savefig(args.output / "emd_by_snr.png", dpi=160)


if __name__ == "__main__":
    main()
