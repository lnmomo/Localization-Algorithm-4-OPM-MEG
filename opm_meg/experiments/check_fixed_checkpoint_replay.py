"""Verify whether fixed weights reproduce the archived patient-level scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from mne.transforms import apply_trans

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.compare_squid_reference import compare
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.data.prepare_squid_pairs import head_to_mri


def check(case, original, fixed, retrained, reference, run):
    summaries = [json.loads((path / "summary.json").read_text(encoding="utf-8"))
                 for path in (original, fixed, retrained)]
    for key in ("assets_sha256", "test_sha256", "epochs_sha256"):
        if len({record[key] for record in summaries}) != 1:
            raise ValueError(f"{case}: inconsistent {key}")
    files = [np.load(path / "opm_source_maps.npz") for path in (original, fixed, retrained)]
    try:
        if any(not np.array_equal(files[0][key], other[key])
               for other in files[1:] for key in ("xyz_mm", "events")):
            raise ValueError(f"{case}: grid and event order differ")
        points = [group_events(read_table(path / "opm_points.csv"), case)
                  for path in (original, fixed, retrained)]
        scores = []
        transform = head_to_mri(run / "coreg-python-batch" / case / "opm/opm-candidate-trans.fif")
        events = files[0]["events"].tolist()
        for method, expected in summaries[0]["methods"].items():
            if expected["checkpoint_sha256"] != summaries[1]["methods"][method]["checkpoint_sha256"]:
                raise ValueError(f"{case}/{method}: fixed weight differs")
            maps = [data[method] for data in files]
            if any(group[method].keys() != set(events) for group in points):
                raise ValueError(f"{case}/{method}: point inventory differs")
            clouds = [apply_trans(transform, coordinates([group[method][i] for i in events],
                                                         "peak_") / 1000) * 1000 for group in points]
            dist = [compare(cloud, np.ones(len(events)), reference)["wasserstein_mm"] for cloud in clouds]
            metric = [float(s["methods"][method]["peak_mm"]) for s in summaries]
            scores.append(dict(case=case, method=method, events=len(events),
                               fixed_peak_changes=int(np.count_nonzero(
                                   maps[1].argmax(axis=1) != maps[0].argmax(axis=1))),
                               retrained_peak_changes=int(np.count_nonzero(
                                   maps[2].argmax(axis=1) != maps[0].argmax(axis=1))),
                               fixed_map_max_abs_delta=float(np.abs(maps[1]-maps[0]).max()),
                               retrained_map_max_abs_delta=float(np.abs(maps[2]-maps[0]).max()),
                               fixed_sq_delta_mm=dist[1]-dist[0], retrained_sq_delta_mm=dist[2]-dist[0],
                               fixed_sim_median_delta_mm=metric[1]-metric[0],
                               retrained_sim_median_delta_mm=metric[2]-metric[0]))
        return scores
    finally:
        for data in files:
            data.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    ref = read_table(args.archive / "reproduced/squid_dipoles.csv")
    rows = []
    for case in sorted({row["case"] for row in ref}):
        trans = head_to_mri(args.archive / "coreg-python-batch" / case / "squid/opm-candidate-trans.fif")
        reference = apply_trans(trans, coordinates([r for r in ref if r["case"] == case], "") / 1000) * 1000
        rows.extend(check(case, args.archive / "origin-simnet-results-0" / case,
                          args.replay / "fixed-checkpoint-replay" / case,
                          args.replay / "origin-simnet-results-0" / case, reference, args.archive))
    write_csv(args.replay / "fixed_checkpoint_comparison.csv", rows)


if __name__ == "__main__":
    main()
