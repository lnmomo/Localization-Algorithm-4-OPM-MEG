"""Verify matched SimNet origin experiments and summarize independent simulation scores."""

import argparse
import json
from pathlib import Path

import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = []
    for nominal in sorted((args.run / "origin-simnet-assets-0").glob("EPNC-*")):
        case = nominal.name
        for offset in (0, -6, 6):
            assets = args.run / f"origin-simnet-assets-{offset}" / case
            run = args.run / f"origin-simnet-results-{offset}" / case
            provenance = json.loads((assets / "provenance.json").read_text(encoding="utf-8"))
            forward = args.run / f"origin-fwd-{offset}" / case / "opm-point-sphere-fwd.fif"
            result = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            if (provenance["forward_sha256"] != digest(forward)
                    or result["test_sha256"] != digest(assets / "independent_test.npz")
                    or result["assets_sha256"] != digest(assets / "assets.npz")):
                raise ValueError(f"{case}/{offset}: forward, assets, or test input differs")
            if offset:
                for filename in ("assets.npz", "train.npz", "independent_test.npz"):
                    with np.load(nominal / filename) as a, np.load(assets / filename) as b:
                        if set(a.files) != set(b.files) or any(
                                not np.array_equal(a[key], b[key]) for key in a.files if key != "X"):
                            raise ValueError(f"{case}/{offset}: different grid or truth in {filename}")
                        if "X" in a.files and np.array_equal(a["X"], b["X"]):
                            raise ValueError(f"{case}/{offset}: expected waveforms to change")
            splits = [(args.weights / f"origin-simnet-{offset}-{case}-emd{emd}/split.json")
                      .read_bytes() for emd in (0, 1)]
            if not offset:
                reference_split = splits[0]
            if any(split != reference_split for split in splits):
                raise ValueError(f"{case}/{offset}: training split differs")
            rows = read_table(run / "independent_simulation.csv")
            keyed = {(r["method"], int(r["sample"])): r for r in rows}
            methods = ("SimNet EMD-off", "SimNet EMD-on")
            for emd, method in enumerate(methods):
                checkpoint = args.weights / f"origin-simnet-{offset}-{case}-emd{emd}/best.pt"
                if result["methods"][method]["checkpoint_sha256"] != digest(checkpoint):
                    raise ValueError(f"{case}/{offset}: {method} checkpoint differs")
            if len(rows) != 400 or set(keyed) != {(name, i) for name in methods for i in range(200)}:
                raise ValueError(f"{case}/{offset}: incomplete test coverage")
            for metric in ("peak_mm", "centroid_mm", "dice", "area_error_cm2"):
                off, on = (np.array([float(keyed[name, i][metric]) for i in range(200)])
                           for name in methods)
                summary.append(dict(case=case, offset_mm=offset, metric=metric, n=200,
                                    emd_off_median=float(np.median(off)),
                                    emd_on_median=float(np.median(on)),
                                    median_paired_change=float(np.median(on - off))))
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "independent_simulation_summary.csv", summary)
    cases = list(dict.fromkeys(row["case"] for row in summary))
    figure, axes = plt.subplots(1, len(cases), figsize=(10, 3.5), sharey=True,
                                squeeze=False, layout="constrained")
    for ax, case in zip(axes.flat, cases, strict=True):
        rows = sorted((row for row in summary if row["case"] == case and row["metric"] == "peak_mm"),
                      key=lambda row: row["offset_mm"])
        for mode, color in (("off", "#a05132"), ("on", "#157b85")):
            ax.plot([row["offset_mm"] for row in rows], [row[f"emd_{mode}_median"] for row in rows],
                    marker="o", color=color, label=f"EMD {mode}")
        ax.set(title=case, xticks=[-6, 0, 6])
        ax.grid(alpha=.2)
    axes[0, -1].legend()
    figure.supxlabel("Sensor origin offset along local Z (mm)")
    figure.supylabel("Median simulated peak error (mm)")
    figure.savefig(args.output / "simulation_peak_error.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
