"""Compare independent OPM point clouds and source maps with SQUID reference points."""

import argparse
from pathlib import Path

import mne
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance_nd

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.data.prepare_squid_pairs import head_to_mri


def compare(xyz, weights, reference):
    weights = weights / weights.sum()
    distances = cdist(xyz, reference)
    near_opm = distances.min(axis=1)
    near_ref = distances.min(axis=0)
    result = dict(squid_points=len(reference),
                  center_distance_mm=float(np.linalg.norm(weights @ xyz - reference.mean(axis=0))),
                  wasserstein_mm=float(wasserstein_distance_nd(xyz, reference, u_weights=weights)))
    for radius in (10, 15, 20):
        result[f"opm_mass_within_{radius}mm"] = float(weights[near_opm <= radius].sum())
        # Coverage uses peak clouds only; tiny nonzero map tails cover much of the grid.
        result[f"squid_coverage_within_{radius}mm"] = float(np.mean(near_ref <= radius))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="SQUID/OPM handoff run root")
    parser.add_argument("output", type=Path)
    parser.add_argument("--conductor", choices=("sphere", "envelope"), default="sphere")
    parser.add_argument("--area-weighted-maps", action="store_true",
                        help="Also score source maps weighted by each vertex's cortical area")
    args = parser.parse_args()
    run = args.run
    sphere = args.conductor == "sphere"
    overlays = "candidate-overlays-with-simnet" if sphere else "candidate-envelope-overlays"
    baselines = "candidate-baselines" if sphere else "candidate-envelope-baselines"
    simnet = "candidate-simnet-results" if sphere else "candidate-envelope-simnet-results"
    assets = "candidate-simnet" if sphere else "candidate-envelope-simnet"
    geometry = "candidate_sphere" if sphere else "candidate_cortical_envelope"
    all_ref = read_table(run / "reproduced/squid_dipoles_mri_candidate.csv")
    peaks, maps, clusters, area_maps = [], [], [], []
    for case in sorted({row["case"] for row in all_ref}):
        ref = coordinates([r for r in all_ref if r["case"] == case], "candidate_mri_")
        labels = fcluster(linkage(ref, method="complete"), 15, criterion="distance")
        retained = [ref[labels == k] for k in np.unique(labels) if np.sum(labels == k) >= 3]
        transform = head_to_mri(run / "coreg" / case / "opm/opm-candidate-trans.fif")
        point_file = run / overlays / f"{case}_opm_mri_candidate.csv"
        case_points = group_events(read_table(point_file), case)
        if args.area_weighted_maps:
            with np.load(run / assets / case / "assets.npz") as grid:
                grid_xyz, area = grid["xyz_mm"], grid["share_cm2"]
            if area.shape != (len(grid_xyz),) or not np.isfinite(area).all() or np.any(area <= 0):
                raise ValueError(f"{case}: invalid cortical area")
        for method, events in case_points.items():
            xyz = mne.transforms.apply_trans(transform, coordinates(events.values(), "peak_") / 1000) * 1000
            key = dict(case=case, method=method, opm_events=len(events), geometry=geometry)
            peaks.append(dict(key, **compare(xyz, np.ones(len(xyz)), ref)))
            if retained:
                distances = np.stack([cdist(xyz, cluster).min(axis=1) for cluster in retained], axis=1)
                assignment = distances.argmin(axis=1)
                for j, cluster in enumerate(retained):
                    hit = (assignment == j) & (distances[:, j] <= 15)
                    center_distance = (float(np.linalg.norm(xyz[hit].mean(axis=0) - cluster.mean(axis=0)))
                                       if hit.any() else "")
                    clusters.append(dict(key, cluster=j+1, squid_cluster_points=len(cluster),
                                         squid_points_outside_retained_clusters=len(ref)-sum(map(len, retained)),
                                         opm_points_assigned=int(hit.sum()),
                                         opm_points_outside_all_clusters=int((distances.min(axis=1) > 15).sum()),
                                         center_distance_mm=center_distance))
        for filename in (run / baselines / case / "source_maps.npz",
                         run / simnet / case / "opm_source_maps.npz"):
            with np.load(filename) as archive:
                if args.area_weighted_maps and not np.array_equal(grid_xyz, archive["xyz_mm"]):
                    raise ValueError(f"{case}: cortical areas and source maps use different grid order")
                xyz = mne.transforms.apply_trans(transform, archive["xyz_mm"] / 1000) * 1000
                for method in (name for name in archive.files if name not in {"xyz_mm", "events"}):
                    event_ids = archive["events"].tolist()
                    values = archive[method]
                    if (len(event_ids) != len(values) or len(set(event_ids)) != len(event_ids)
                            or set(event_ids) != case_points[method].keys()
                            or values.shape != (len(event_ids), len(xyz))
                            or not np.isfinite(values).all() or np.any(values < 0)
                            or np.any(values.sum(axis=1) <= 0)):
                        raise ValueError(f"{case}/{method}: invalid source maps or event coverage")
                    mass = (values / values.sum(axis=1, keepdims=True)).mean(axis=0)
                    keep = mass > 0
                    scores = compare(xyz[keep], mass[keep], ref)
                    key = dict(case=case, method=method, opm_events=len(values), geometry=geometry)
                    maps.append(dict(key,
                                     **{k: v for k, v in scores.items() if not k.startswith("squid_coverage")}))
                    if args.area_weighted_maps:
                        weighted = values * area
                        area_mass = (weighted / weighted.sum(axis=1, keepdims=True)).mean(axis=0)
                        keep = area_mass > 0
                        score = compare(xyz[keep], area_mass[keep], ref)
                        area_maps.append(dict(key,
                            **{k: v for k, v in score.items() if not k.startswith("squid_coverage")},
                            unweighted_wasserstein_mm=scores["wasserstein_mm"],
                            change_wasserstein_mm=score["wasserstein_mm"]-scores["wasserstein_mm"]))
    args.output.mkdir(parents=True)
    write_csv(args.output / "peak_distributions.csv", peaks)
    write_csv(args.output / "source_map_distributions.csv", maps)
    if area_maps:
        write_csv(args.output / "area_weighted_source_maps.csv", area_maps)
    if clusters:
        write_csv(args.output / "squid_clusters.csv", clusters)


if __name__ == "__main__":
    main()
