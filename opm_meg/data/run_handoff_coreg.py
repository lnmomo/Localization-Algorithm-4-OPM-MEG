"""Run Python-only registration for each OPM and SQUID recording and its shared MRI."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from mne.transforms import apply_trans

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates
from opm_meg.data.estimate_opm_coreg import register
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.data.prepare_squid_pairs import head_to_mri


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit_summary", "mri_root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--opm-overlays", type=Path, help="Optional prior OPM point tables for sensitivity statistics")
    args = parser.parse_args()
    recordings = json.loads(args.audit_summary.read_text(encoding="utf-8"))
    subjects = sorted(p.parent.parent for p in args.mri_root.rglob("mri/T1.mgz"))
    squid_points = read_table(args.audit_summary.parent / "squid_dipoles.csv")
    rows = []
    for record in recordings:
        case = record["case"]
        number = int(case.removeprefix("EPNC-"))
        matches = [path for path in subjects
                   if number in [int(value) for value in re.findall(
                       r"epnc(\d+)", path.relative_to(args.mri_root).as_posix(), re.I)]]
        if len(matches) != 1:
            raise ValueError(f"{case}: expected exactly one MRI subject, found {len(matches)}")
        subject, = matches
        for device in ("opm", "squid"):
            path = args.output / case / device
            stats = register(Path(record[f"{device}_fif"]), subject, path, device=device, omit_mm=10)
            standard = head_to_mri(path / "opm-candidate-trans.fif")
            trimmed = head_to_mri(path / "trimmed-candidate-trans.fif")
            movement = ""
            if device == "squid" or args.opm_overlays is not None:
                record_points = (squid_points if device == "squid" else read_table(
                    args.opm_overlays / f"{case}_opm_mri_candidate.csv"))
                points = coordinates([row for row in record_points if row["case"] == case],
                                     "" if device == "squid" else "peak_") / 1000
                differences = apply_trans(standard, points) - apply_trans(trimmed, points)
                movement = float(np.median(np.linalg.norm(differences, axis=1)) * 1000)
            rows.append(dict(case=case, device=device, digitized_fit_points=stats["points"],
                             median_before_mm=stats["distances"]["fiducials"]["median_mm"],
                             median_after_mm=stats["distances"]["icp"]["median_mm"],
                             omitted_points=stats["omitted_points"],
                             trimmed_median_all_head_shape_mm=stats["trimmed_all_head_shape"]["median_mm"],
                             median_coordinate_change_mm=movement))
            print(case, device, rows[-1], flush=True)
    write_csv(args.output / "per_device.csv", rows)


if __name__ == "__main__":
    main()
