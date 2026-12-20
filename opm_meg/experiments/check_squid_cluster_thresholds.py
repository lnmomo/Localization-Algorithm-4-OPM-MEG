"""Check how retained SQUID clusters and OPM coverage change with spatial radius."""

import argparse
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ref = read_table(args.run / "reproduced/squid_dipoles_mri_candidate.csv")
    results = []
    for case in sorted({row["case"] for row in ref}):
        xyz = coordinates([row for row in ref if row["case"] == case], "candidate_mri_")
        tree = linkage(xyz, method="complete")
        for geometry, folder in (("sphere", "candidate-overlays-with-simnet"),
                                 ("envelope", "candidate-envelope-overlays")):
            methods = group_events(read_table(args.run / folder / f"{case}_opm_mri_candidate.csv"), case)
            for radius in (10, 15, 20):
                labels = fcluster(tree, radius, criterion="distance")
                kept = [xyz[labels == k] for k in np.unique(labels) if (labels == k).sum() >= 3]
                for method, events in methods.items():
                    opm = coordinates(events.values(), "candidate_mri_peak_")
                    assigned = np.zeros(len(opm), dtype=bool)
                    covered = 0
                    if kept:
                        distances = np.column_stack([cdist(opm, points).min(axis=1) for points in kept])
                        closest = distances.argmin(axis=1)
                        assigned = distances[np.arange(len(opm)), closest] <= radius
                        covered = len(np.unique(closest[assigned]))
                    results.append(dict(case=case, geometry=geometry, radius_mm=radius, method=method,
                                        squid_points=len(xyz), squid_clusters=len(kept),
                                        squid_in_clusters=sum(map(len, kept)), opm_points=len(opm),
                                        opm_clusters_covered=covered,
                                        opm_points_in_clusters=int(assigned.sum()),
                                        opm_fraction_in_clusters=float(assigned.mean())))
    args.output.mkdir(parents=True)
    write_csv(args.output / "cluster_thresholds.csv", results)
    cases = list(dict.fromkeys(row["case"] for row in results))
    fig, axes = plt.subplots(2, len(cases), figsize=(12, 7), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    for j, case in enumerate(cases):
        for ax, geometry in zip(axes[:, j], ("sphere", "envelope"), strict=True):
            group = [row for row in results if row["case"] == case and row["geometry"] == geometry]
            for method in dict.fromkeys(row["method"] for row in group):
                rows = [row for row in group if row["method"] == method]
                ax.plot([row["radius_mm"] for row in rows],
                        [row["opm_fraction_in_clusters"] for row in rows], marker="o",
                        ms=3, lw=1.2, label=method)
            ax.set(title=f"{case} | {geometry}", xticks=[10, 15, 20], ylim=(-.02, 1.02))
            ax.grid(alpha=.2)
    axes[0, -1].legend(fontsize=7, bbox_to_anchor=(1, 1), loc="upper left")
    fig.supxlabel("Cluster diameter and OPM assignment threshold (mm)")
    fig.supylabel("Fraction of OPM peaks assigned to a SQUID cluster")
    fig.savefig(args.output / "cluster_thresholds.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
