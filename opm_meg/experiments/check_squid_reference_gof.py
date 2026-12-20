"""Compare all-dipole results with SQUID reference subsets selected by Xfit GOF."""

import argparse
from pathlib import Path

import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.compare_squid_reference import compare
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = read_table(args.run / "reproduced/squid_dipoles_mri_candidate.csv")
    cases = sorted({row["case"] for row in source})
    conditions = {
        "sphere": ("candidate-overlays-with-simnet", "squid-reference-comparison"),
        "cortical_envelope": ("candidate-envelope-overlays", "squid-reference-envelope"),
    }
    anchors = {}
    for geometry, (_, folder) in conditions.items():
        anchors[geometry] = {(row["case"], row["method"]): row for row in read_table(
            args.run / folder / "peak_distributions.csv")}
    rows = []
    for case in cases:
        fits = [r for r in source if r["case"] == case]
        xyz = coordinates(fits, "candidate_mri_")
        gof = np.array([float(r["gof_pct"]) for r in fits])
        if not np.isfinite(gof).all() or np.any((gof < 0) | (gof > 100)):
            raise ValueError(f"{case}: invalid Xfit GOF percentage")
        for geometry, (overlays, _) in conditions.items():
            methods = group_events(read_table(
                args.run / overlays / f"{case}_opm_mri_candidate.csv"), case)
            for method, events in methods.items():
                opm = coordinates(events.values(), "candidate_mri_peak_")
                baseline = anchors[geometry][case, method]
                if len(opm) != int(baseline["opm_events"]) or len(fits) != int(baseline["squid_points"]):
                    raise ValueError(f"{case}/{method}: anchor coverage differs")
                for threshold in (None, 80, 90, 95):
                    ref = xyz if threshold is None else xyz[gof >= threshold]
                    if not len(ref):
                        raise ValueError(f"{case}: no reference fits at {threshold}% GOF")
                    score = compare(opm, np.ones(len(opm)), ref)
                    delta = score["wasserstein_mm"] - float(baseline["wasserstein_mm"])
                    if threshold is None and abs(delta) > 1e-4:
                        raise ValueError(f"{case}/{method}: all-fit result differs from anchor")
                    rows.append(dict(case=case, geometry=geometry, method=method,
                                     min_xfit_gof_pct="all" if threshold is None else threshold,
                                     opm_points=len(opm), reference_total=len(fits),
                                     **score, change_wasserstein_mm=delta))
    args.output.mkdir(parents=True)
    write_csv(args.output / "per_case.csv", rows)
    fig, axes = plt.subplots(2, len(cases), squeeze=False, figsize=(13, 7), sharey=True,
                             layout="constrained")
    for i, geometry in enumerate(conditions):
        for j, case in enumerate(cases):
            ax = axes[i, j]
            group = [r for r in rows if r["case"] == case and r["geometry"] == geometry]
            for method in dict.fromkeys(r["method"] for r in group):
                selected = [r for r in group if r["method"] == method]
                ax.plot(range(4), [r["change_wasserstein_mm"] for r in selected],
                        marker="o", ms=3, label=method)
            ax.set(title=f"{case} | {geometry.replace('_', ' ')}")
            ax.set_xticks(range(4), [str(r["squid_points"]) for r in selected])
            ax.axhline(0, color="#777777", linewidth=.6)
            ax.grid(alpha=.2)
    axes[0, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    fig.supxlabel("SQUID points retained at all, 80%, 90%, and 95% Xfit GOF")
    fig.supylabel("Change in Wasserstein distance to SQUID (mm)")
    fig.suptitle("Sensitivity to SQUID reference fit selection")
    fig.savefig(args.output / "gof_sensitivity.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
