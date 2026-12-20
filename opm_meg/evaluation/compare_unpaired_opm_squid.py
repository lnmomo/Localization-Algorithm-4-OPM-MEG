"""Compare unpaired OPM and SQUID location distributions in candidate MRI space."""

import argparse
from collections import defaultdict
from pathlib import Path

import mne
import numpy as np
from scipy.spatial.distance import cdist

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.data.prepare_squid_pairs import head_to_mri


def coordinates(rows, prefix):
    xyz = np.array([[float(row[f"{prefix}{axis}_mm"]) for axis in "xyz"] for row in rows])
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError(f"Expected finite 3-D coordinates for {prefix}")
    return xyz


def spatial_statistics(opm, squid):
    between = cdist(opm, squid)
    within_opm = cdist(opm, opm)
    within_squid = cdist(squid, squid)
    # Empirical energy statistic using each acquisition's uniform probability weights.
    energy = max(0., 2 * between.mean() - within_opm.mean() - within_squid.mean())
    return dict(opm_events=len(opm), squid_fits=len(squid), energy_statistic_mm=float(energy),
                median_center_distance_mm=float(np.linalg.norm(np.median(opm, axis=0)
                                                               - np.median(squid, axis=0))),
                median_opm_to_nearest_squid_mm=float(np.median(between.min(axis=1))),
                median_squid_to_nearest_opm_mm=float(np.median(between.min(axis=0))))


def group_events(rows, case):
    groups = defaultdict(dict)
    for row in rows:
        method, event = row["method"], row["event"]
        if row["case"] != case or row["coordinate_space"] != "head_mm" or event in groups[method]:
            raise ValueError(f"{case}: invalid or duplicate OPM point")
        groups[method][event] = row
    return groups


def plot(rows, output, point="peak"):
    cases = list(dict.fromkeys(row["case"] for row in rows))
    methods = list(dict.fromkeys(row["method"] for row in rows))
    fig, axes = plt.subplots(1, len(cases), figsize=(12, 5.5), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    for ax, case in zip(axes.flat, cases):
        group = {(r["method"], r["conductor"]): r for r in rows if r["case"] == case}
        for i, method in enumerate(methods):
            first = group.get((method, "sphere"))
            second = group.get((method, "cortical_envelope"))
            left = first["energy_statistic_mm"]
            ax.scatter(left, i, color="#157b85", label="Sphere" if i == 0 else None)
            if second:
                right = second["energy_statistic_mm"]
                ax.plot((left, right), (i, i), color="#a5a5a5", zorder=0)
                ax.scatter(right, i, color="#ad4a35", marker="x",
                           label="Cortical envelope" if i == 0 else None)
        ax.set(title=case, yticks=range(len(methods)), yticklabels=methods)
        ax.grid(axis="x", alpha=.2)
    axes[0, 0].invert_yaxis()
    axes[0, -1].legend()
    fig.supxlabel("Empirical energy statistic (mm)")
    fig.suptitle(f"Candidate geometry | OPM {point} and SQUID Xfit distributions")
    fig.savefig(output / "unpaired_distributions.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sphere", "envelope", "squid_audit", "coreg", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--envelope-simnet", type=Path)
    parser.add_argument("--point", choices=("peak", "centroid"), default="peak")
    parser.add_argument("--all-xfit-only", action="store_true",
                        help="Use all SQUID Xfit points per patient without filtering spike types")
    args = parser.parse_args()
    references = read_table(args.squid_audit / "squid_dipoles_mri_candidate.csv")
    markers = [] if args.all_xfit_only else read_table(args.squid_audit / "squid_markers.csv")
    rows = []
    for case in sorted({r["case"] for r in references}):
        all_fits = [r for r in references if r["case"] == case]
        class_a = {r["tentative_bdip_row"] for r in markers
                   if r["case"] == case and r["label"] == "A" and r["tentative_bdip_row"]}
        ref_sets = {"all_xfit": all_fits}
        if not args.all_xfit_only:
            ref_sets["tentative_class_A_xfit"] = [r for r in all_fits if r["bdip_row"] in class_a]
        files = {"sphere": args.sphere / f"{case}_opm_mri_candidate.csv",
                 "cortical_envelope": args.envelope / case / "opm_points.csv"}
        groups = {key: group_events(read_table(path), case) for key, path in files.items()}
        if args.envelope_simnet:
            points = read_table(args.envelope_simnet / case / "opm_points.csv")
            models = group_events(points, case)
            if groups["cortical_envelope"].keys() & models.keys():
                raise ValueError(f"{case}: duplicate envelope methods")
            groups["cortical_envelope"].update(models)
            if groups["cortical_envelope"].keys() != groups["sphere"].keys():
                raise ValueError(f"{case}: methods differ across conductors")
        for method, events in groups["cortical_envelope"].items():
            if events.keys() != groups["sphere"][method].keys():
                raise ValueError(f"{case}: event inventory differs for {method}")
        transform = head_to_mri(args.coreg / case / "opm/opm-candidate-trans.fif")
        for conductor, methods in groups.items():
            for method, events in methods.items():
                opm_head = coordinates(events.values(), args.point + "_")
                opm = mne.transforms.apply_trans(transform, opm_head / 1000) * 1000
                for label, fits in ref_sets.items():
                    squid = coordinates(fits, "candidate_mri_")
                    row = dict(case=case, conductor=conductor, method=method, reference=label)
                    if args.all_xfit_only:
                        row.update(comparison_level="patient", geometry_status="candidate",
                                   opm_point=args.point)
                    else:
                        row["confirmed_cross_device_pairs"] = 0
                    rows.append(dict(row, **spatial_statistics(opm, squid)))
    args.output.mkdir(parents=True)
    write_csv(args.output / "per_case.csv", rows)
    plot([row for row in rows if row["reference"] == "all_xfit"], args.output, args.point)


if __name__ == "__main__":
    main()
