"""Visualize the existing SQUID cluster association for each OPM method."""

import argparse
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist

from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def plot_case(case, reference, methods, audit, geometry, output):
    labels = fcluster(linkage(reference, method="complete"), 15, criterion="distance")
    clusters = [reference[labels == k] for k in np.unique(labels) if (labels == k).sum() >= 3]
    if not clusters:
        raise ValueError(f"{case}: no retained reference clusters")
    xyz_by_method = {name: coordinates(events.values(), "candidate_mri_peak_")
                     for name, events in methods.items()}
    figure, axes = plt.subplots(3, 4, figsize=(15, 10), squeeze=False, sharex=True, sharey=True,
                                layout="constrained")
    colors = plt.get_cmap("tab10")
    for ax, (name, xyz) in zip(axes.flat, xyz_by_method.items()):
        d = np.column_stack([cdist(xyz, cluster).min(axis=1) for cluster in clusters])
        closest = d.argmin(axis=1)
        outside = d.min(axis=1) > 15
        stored = sorted((r for r in audit if r["case"] == case and r["method"] == name),
                        key=lambda r: int(r["cluster"]))
        if len(stored) != len(clusters):
            raise ValueError(f"{case}/{name}: missing audited cluster")
        ax.scatter(reference[:, 0], reference[:, 2], s=9, marker="x", color="#a3a3a3")
        ax.scatter(xyz[outside, 0], xyz[outside, 2], s=10, alpha=.34, color="#555c67")
        covered = 0
        for i, (cluster, row) in enumerate(zip(clusters, stored, strict=True)):
            hit = (closest == i) & ~outside
            if (hit.sum() != int(row["opm_points_assigned"])
                    or outside.sum() != int(row["opm_points_outside_all_clusters"])):
                raise ValueError(f"{case}/{name}: cluster counts differ from score table")
            covered += int(hit.any())
            color = colors(i % 10)
            ax.scatter(cluster[:, 0], cluster[:, 2], color=color, marker="x", s=24)
            ax.scatter(xyz[hit, 0], xyz[hit, 2], color=color, s=15, alpha=.55)
            center = cluster.mean(axis=0)
            ax.annotate(str(i + 1), (center[0], center[2]), xytext=(2, 3),
                        textcoords="offset points", fontsize=7, color=color)
        ax.set(title=f"{name}\n{covered}/{len(clusters)} clusters covered; {outside.sum()}/{len(xyz)} OPM outside",
               aspect="equal")
        ax.grid(alpha=.16)
    for ax in list(axes.flat)[len(xyz_by_method):]:
        ax.set_visible(False)
    figure.supxlabel("MRI X (mm)")
    figure.supylabel("MRI Z (mm)")
    figure.suptitle(f"{case} | {geometry} | SQUID crosses, OPM circles, grey OPM outside clusters\n"
                    "3-D association within 15 mm, shown in XZ projection")
    figure.savefig(output, dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    references = read_table(args.run / "reproduced/squid_dipoles_mri_candidate.csv")
    args.output.mkdir(parents=True)
    settings = (("sphere", "candidate-overlays-with-simnet", "squid-reference-comparison"),
                ("cortical_envelope", "candidate-envelope-overlays", "squid-reference-envelope"))
    for geometry, overlays, scores in settings:
        audit = read_table(args.run / scores / "squid_clusters.csv")
        for case in sorted({row["case"] for row in references}):
            ref = coordinates([r for r in references if r["case"] == case], "candidate_mri_")
            methods = group_events(read_table(
                args.run / overlays / f"{case}_opm_mri_candidate.csv"), case)
            plot_case(case, ref, methods, audit, geometry, args.output / f"{case}_{geometry}.png")


if __name__ == "__main__":
    main()
