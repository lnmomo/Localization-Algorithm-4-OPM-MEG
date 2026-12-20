"""Compare fixed OPM dipole fit times using the same events and geometry."""

import argparse
import json
from pathlib import Path

import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = args.run / "opm-ecd-grid"
    summary, events = [], []
    for time in (-20, -10, 0, 10, 20):
        directory = args.run / f"opm-ecd-time-{time}" if time else base
        for row in read_table(directory / "per_case.csv"):
            case = row["case"]
            left, right = base / case, directory / case
            a, b = [json.loads((p / "provenance.json").read_text(encoding="utf-8"))
                    for p in (left, right)]
            if a["inputs"] != b["inputs"] or b["fit_time_ms"] != time:
                raise ValueError(f"{case}/{time}: input or fit-time mismatch")
            old, new = [read_table(p / "opm_points.csv") for p in (left, right)]
            if [r["event"] for r in old] != [r["event"] for r in new] or len(new) != int(row["opm_events"]):
                raise ValueError(f"{case}/{time}: event inventory mismatch")
            shift = np.linalg.norm(coordinates(old, "peak_") - coordinates(new, "peak_"), axis=1)
            summary.append(dict(case=case, fit_time_ms=time, n=len(shift),
                                median_shift_from_0ms_mm=float(np.median(shift)),
                                median_whitened_gof_pct=float(row["median_whitened_gof_pct"]),
                                wasserstein_mm=float(row["wasserstein_mm"])))
            events.extend(dict(case=case, fit_time_ms=time, event=r["event"],
                               shift_from_0ms_mm=value, whitened_gof_pct=r["gof_pct"])
                          for r, value in zip(new, shift, strict=True))
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "per_case.csv", summary)
    write_csv(args.output / "per_event.csv", events)
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for ax, (key, label) in zip(axes, (
            ("median_shift_from_0ms_mm", "Median peak movement (mm)"),
            ("median_whitened_gof_pct", "Median whitened fit (%)"),
            ("wasserstein_mm", "Distance to SQUID cloud (mm)")), strict=True):
        for case in sorted({r["case"] for r in summary}):
            rows = [r for r in summary if r["case"] == case]
            ax.plot([r["fit_time_ms"] for r in rows], [r[key] for r in rows], marker="o", label=case)
        ax.set(xlabel="Time relative to marker (ms)", ylabel=label)
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8)
    figure.savefig(args.output / "ecd_timing.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
