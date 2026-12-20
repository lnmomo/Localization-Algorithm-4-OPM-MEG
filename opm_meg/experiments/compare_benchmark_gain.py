"""Compare nominal and stress predictions on paired simulations."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(run):
    with (run / "per_sample.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keyed = {(row["method"], int(row["sample"])): row for row in rows}
    if len(keyed) != len(rows) or not keyed:
        raise ValueError("Expected unique method/sample results")
    return keyed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nominal", type=Path)
    parser.add_argument("stress", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    original, perturbed = map(load, (args.nominal, args.stress))
    a, b = [json.loads((run / "summary.json").read_text(encoding="utf-8"))
            for run in (args.nominal, args.stress)]
    gain_stress = bool(b.get("gain_stress"))
    noise_stress = bool(b.get("noise_template"))
    whitened = bool(b.get("whiten_classical"))
    if whitened:
        valid_contrast = (noise_stress and a.get("noise_template") == b["noise_template"]
                          and not a.get("whiten_classical")
                          and a["signal_channel_gains"] == b["signal_channel_gains"])
    else:
        valid_contrast = (gain_stress != noise_stress
                          and not a.get("gain_stress") and not a.get("noise_template"))
    if (not valid_contrast
            or any(a[k] != b[k] for k in ("seed", "assets_sha256", "checkpoints_sha256"))
            or original.keys() != perturbed.keys()):
        raise ValueError("Inputs are not a paired nominal/stress benchmark")
    with np.load(args.nominal / "test_data.npz") as left, np.load(args.stress / "test_data.npz") as right:
        pairing_fields = ["P", "snr_db", "grid_mm", "share_cm2"]
        if gain_stress or whitened:
            pairing_fields.append("noise_sigma")
        for key in pairing_fields:
            if not np.array_equal(left[key], right[key]):
                raise ValueError(f"Pairing mismatch for {key}")
        if np.array_equal(left["X"], right["X"]) != whitened:
            raise ValueError("Expected identical waveforms for whitening, different for noise or gain stress")

    rows = []
    for method in dict.fromkeys(m for m, _ in original):
        keys = [key for key in original if key[0] == method]
        row = {"method": method, "n": len(keys)}
        for metric in ("peak_mm", "centroid_mm", "dice", "area_error_cm2"):
            units = [(original[k][metric], perturbed[k][metric]) for k in keys]
            if all(x == y == "" for x, y in units):
                continue
            nominal, stress = np.array(units, dtype=float).T
            delta = stress - nominal
            row.update({
                f"nominal_{metric}": float(np.median(nominal)),
                f"stress_{metric}": float(np.median(stress)),
                f"paired_delta_{metric}": float(np.median(delta)),
            })
            if metric == "peak_mm":
                row.update(peak_worse=int(np.sum(delta > 1e-8)),
                           peak_better=int(np.sum(delta < -1e-8)),
                           peak_unchanged=int(np.sum(np.abs(delta) <= 1e-8)))
        rows.append(row)

    args.output.mkdir(parents=True, exist_ok=False)
    prefix = "whitening" if whitened else "gain" if gain_stress else "noise"
    with (args.output / f"{prefix}_paired_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "inputs.json").write_text(json.dumps(
        {name: str(getattr(args, name).resolve()) for name in ("nominal", "stress")}, indent=2),
        encoding="utf-8")
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    labels = {"whitening": ("Unwhitened", "Classical methods whitened",
                           "Matched whitening under correlated sensor noise"),
              "gain": ("Nominal", "Gain stress", "Fixed ±10% signal-channel gain mismatch"),
              "noise": ("Nominal", "Correlated sensor noise",
                        "Simulated noise with baseline-derived sensor correlations")}
    reference_label, label, title = labels[prefix]
    for i, row in enumerate(reversed(rows)):
        n, s = row["nominal_peak_mm"], row["stress_peak_mm"]
        ax.plot((n, s), (i, i), color="#8c969d", zorder=1)
        ax.scatter(n, i, color="#457394", label=reference_label if i == 0 else None, zorder=2)
        ax.scatter(s, i, marker="x", color="#ad4a35", label=label if i == 0 else None, zorder=3)
    ax.set(yticks=range(len(rows)), yticklabels=[r["method"] for r in reversed(rows)],
           xlabel="Median peak-to-truth center distance (mm)",
           title=f"{title}, n={rows[0]['n']} per method")
    ax.grid(axis="x", alpha=.22)
    ax.legend()
    fig.savefig(args.output / f"{prefix}_peak_distance.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
