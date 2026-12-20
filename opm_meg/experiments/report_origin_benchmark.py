"""Report patient-weighted simulation and SQUID agreement summaries."""

import argparse
from pathlib import Path

import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def inventory(path, offset_column, aliases):
    rows = read_table(path)
    result = {}
    for row in rows:
        method = aliases.get(row["method"], row["method"])
        key = row["case"], int(row[offset_column]), method
        if key in result:
            raise ValueError(f"{path}: duplicate case, offset and method")
        result[key] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    aliases = {"SimNet-on": "SimNet EMD-on", "SimNet-off": "SimNet EMD-off"}
    simulation = inventory(args.run / "origin-common-summary/per_case_method_offset.csv",
                           "offset_mm", aliases)
    real = inventory(args.run / "origin-agreement-all/per_case.csv", "offset_local_z_mm", {})
    if simulation.keys() != real.keys() or len(real) != 99:
        raise ValueError("Expected the same 99 patient, offset and method combinations")
    cases = sorted({case for case, _, _ in real})
    methods = sorted({method for _, _, method in real})
    offsets = (-6, 0, 6)
    metrics = (
        ("simulation_peak_mm", simulation, "peak_mm"),
        ("simulation_centroid_mm", simulation, "centroid_mm"),
        ("simulation_dice", simulation, "dice"),
        ("simulation_area_error_cm2", simulation, "area_error_cm2"),
        ("real_peak_wasserstein_mm", real, "wasserstein_mm"),
        ("real_peak_center_distance_mm", real, "center_distance_mm"),
        ("real_peak_opm_fraction_within_15mm", real, "opm_mass_within_15mm"),
        ("real_squid_coverage_within_15mm", real, "squid_coverage_within_15mm"),
    )
    rows = []
    for offset in offsets:
        for method in methods:
            keys = [(case, offset, method) for case in cases]
            row = dict(offset_mm=offset, method=method, cases=len(cases),
                       simulated_samples=sum(int(simulation[k]["n"]) for k in keys),
                       opm_points=sum(int(real[k]["opm_points"]) for k in keys),
                       squid_reference_points=sum(int(real[k]["squid_points"]) for k in keys))
            for name, table, field in metrics:
                values = [float(table[k][field]) for k in keys]
                if not np.isfinite(values).all():
                    raise ValueError(f"{method}/{offset}: nonfinite {field}")
                row[f"patient_mean_{name}"] = float(np.mean(values))
                row[f"patient_min_{name}"] = min(values)
                row[f"patient_max_{name}"] = max(values)
            rows.append(row)
    args.output.mkdir(parents=True)
    write_csv(args.output / "patient_weighted_summary.csv", rows)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, field, xlabel in (
            (axes[0], "simulation_peak_mm", "Mean of patient median peak errors (mm)"),
            (axes[1], "real_peak_wasserstein_mm", "Mean patient distance to SQUID (mm)")):
        ordered = sorted(methods, key=lambda method: next(
            row[f"patient_mean_{field}"] for row in rows
            if row["method"] == method and row["offset_mm"] == 0))
        for i, method in enumerate(ordered):
            values = [row[f"patient_mean_{field}"] for row in rows if row["method"] == method]
            ax.hlines(i, min(values), max(values), color="#a8b8c1")
            ax.scatter(values[1], i, color="#117b86")
        ax.set(yticks=range(len(ordered)), yticklabels=ordered, xlabel=xlabel)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    axes[0].set_title("Simulated sources")
    axes[1].set_title("Patient-level agreement with SQUID")
    figure.suptitle("Three patients equally weighted · dot: zero offset · line: range across offsets")
    figure.savefig(args.output / "patient_weighted_comparison.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
