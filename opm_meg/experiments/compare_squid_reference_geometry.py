"""Compare SQUID-referenced distances under two candidate head models."""

import argparse
from pathlib import Path

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def keyed(path):
    rows = read_table(path)
    table = {(r["case"], r["method"]): r for r in rows}
    if not rows or len(table) != len(rows):
        raise ValueError(f"{path}: expected unique case/method scores")
    return table


def compare(sphere, envelope, filename):
    first, second = (keyed(path / filename) for path in (sphere, envelope))
    if first.keys() != second.keys():
        raise ValueError(f"{filename}: case or method inventory differs")
    results = []
    for (case, method), left in first.items():
        right = second[case, method]
        if any(left[key] != right[key] for key in ("opm_events", "squid_points")):
            raise ValueError(f"{case}/{method}: event counts differ")
        row = dict(case=case, method=method, opm_events=left["opm_events"],
                   squid_points=left["squid_points"])
        for key in ("wasserstein_mm", "center_distance_mm", "opm_mass_within_15mm"):
            a, b = float(left[key]), float(right[key])
            row.update({f"sphere_{key}": a, f"envelope_{key}": b, f"delta_{key}": b-a})
        results.append(row)
    return results


def plot(results, output, label):
    cases = list(dict.fromkeys(row["case"] for row in results))
    figure, axes = plt.subplots(1, len(cases), figsize=(11, 5), squeeze=False,
                                sharex=True, sharey=True, layout="constrained")
    for ax, case in zip(axes.flat, cases, strict=True):
        rows = [row for row in results if row["case"] == case]
        for i, row in enumerate(rows):
            a, b = row["sphere_wasserstein_mm"], row["envelope_wasserstein_mm"]
            ax.plot([a, b], [i, i], color="#999999")
            ax.scatter(a, i, c="#147c85", label="Sphere" if i == 0 else None)
            ax.scatter(b, i, c="#ad4a35", marker="x", label="Cortical envelope" if i == 0 else None)
        ax.set(title=case, yticks=range(len(rows)), yticklabels=[row["method"] for row in rows])
        ax.grid(axis="x", alpha=.2)
    axes[0, 0].invert_yaxis()
    axes[0, -1].legend()
    figure.supxlabel("Wasserstein distance to SQUID reference (mm)")
    figure.suptitle(f"{label} | candidate head models")
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sphere", "envelope", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    for filename, label in (("peak_distributions.csv", "OPM source peaks"),
                            ("source_map_distributions.csv", "Full OPM source maps")):
        result = compare(args.sphere, args.envelope, filename)
        write_csv(args.output / filename, result)
        plot(result, args.output / Path(filename).with_suffix(".png"), label)


if __name__ == "__main__":
    main()
