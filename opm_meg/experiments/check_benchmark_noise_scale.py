"""Compare supplied and early-window noise scales on saved benchmark waveforms."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from opm_meg.evaluation.benchmark_sources import ASSETS, flex_setup, measure, sbl, scores, solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    asset_hash = hashlib.sha256(ASSETS.read_bytes()).hexdigest()
    if (summary["assets_sha256"] != asset_hash or summary.get("gain_stress")
            or summary.get("noise_template") or summary.get("whiten_classical")):
        parser.error("Expected the nominal independent-noise run with matching assets")
    data_path = args.run / "test_data.npz"
    with np.load(data_path) as data, np.load(ASSETS) as assets:
        signals, masks, sigmas = (data[key] for key in ("X", "P", "noise_sigma"))
        xyz, share = data["grid_mm"], data["share_cm2"]
        lead = assets["L"].astype(float)
        if not np.array_equal(xyz, assets["xyz_mm"]):
            raise ValueError("Benchmark grid differs from the lead-field asset")
    lead /= np.median(np.linalg.norm(lead, axis=0))
    _, _, _, neighbors, stage1 = flex_setup(lead, xyz)
    identity = np.eye(len(lead))
    rows = []
    for i, (signal, mask, sigma) in enumerate(zip(signals, masks, sigmas)):
        baseline = signal[:, :20]
        y = (signal - baseline.mean(axis=1, keepdims=True)).astype(float) / 1e-12
        covariance = y @ y.T / y.shape[1]
        supplied = (sigma / 1e-12)**2
        estimated = np.var(baseline.astype(float) / 1e-12, axis=1, ddof=1).mean()
        for mode, variance in (("supplied", supplied), ("estimated", estimated)):
            noise = variance * 1.03
            bayesian = sbl(lead, y, covariance, noise)
            q, _ = stage1(y, lead, identity * noise, n_iter=30)
            selected = np.flatnonzero(q > .01 * q.max())
            subset = np.unique(np.concatenate([neighbors[j] for j in selected]))
            f = lead[:, subset]
            ridge = .001 * np.sum(f*f) / len(subset)
            two_stage = np.zeros(lead.shape[1])
            two_stage[subset] = scores(f.T @ solve(f @ f.T + ridge * identity, y))
            for method, source in (("SBL", bayesian), ("TS-Champagne approx", two_stage)):
                rows.append(dict(sample=i, method=method, noise_scale=mode,
                                 variance_ratio_to_supplied=variance/supplied,
                                 **measure(source, mask, xyz, share)))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "per_sample.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = ("peak_mm", "dice", "area_error_cm2")
    values = {}
    fig, axes = plt.subplots(1, len(metrics), figsize=(10.5, 4.5), layout="constrained")
    for method in ("SBL", "TS-Champagne approx"):
        groups = {mode: [row for row in rows if row["method"] == method
                         and row["noise_scale"] == mode] for mode in ("supplied", "estimated")}
        values[method] = {}
        for ax, metric, label in zip(axes, metrics, ("Peak distance (mm)", "Dice", "Area error (cm²)")):
            left, right = (np.array([r[metric] for r in group]) for group in groups.values())
            delta = right - left
            values[method][metric] = dict(supplied=float(np.median(left)), estimated=float(np.median(right)),
                                          paired_delta=float(np.median(delta)),
                                          changed=int(np.count_nonzero(np.abs(delta) > 1e-9)))
            ax.ecdf(delta, label=method)
            ax.set(xlabel=f"Estimated minus supplied: {label}", ylabel="Fraction of samples")
    for ax in axes:
        ax.axvline(0, color="#888888", linestyle=":")
    axes[0].legend()
    fig.savefig(args.output / "paired_deltas.png", dpi=150)
    plt.close(fig)
    provenance = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (data_path, Path(__file__), Path(__file__).parents[1] / "evaluation/benchmark_sources.py")}
    (args.output / "summary.json").write_text(json.dumps(
        dict(samples=len(signals), baseline_samples=20, medians=values, sha256=provenance,
             assets_sha256=asset_hash), indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
