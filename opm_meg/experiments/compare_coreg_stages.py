"""Measure point-coordinate sensitivity to the two candidate MRI alignment stages."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from scipy.spatial.transform import Rotation

from opm_meg.data.audit_squid_handoff import read_squid, write_csv
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates
from opm_meg.evaluation.compare_squid_reference import compare
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.data.prepare_squid_pairs import head_to_mri


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sq = read_table(args.run / "reproduced/squid_dipoles.csv")
    transforms, shifts, agreement = [], [], []
    for case in sorted({r["case"] for r in sq}):
        ref_positions = {}
        for device in ("squid", "opm"):
            folder = args.run / "coreg" / case / device
            meta = json.loads((folder / "coreg_summary.json").read_text(encoding="utf-8"))
            subject = Path(meta["t1"]).parent.parent.name
            raw = (read_squid(Path(meta["raw"])) if device == "squid"
                   else mne.io.read_raw_fif(meta["raw"], verbose="ERROR"))
            fitter = mne.coreg.Coregistration(raw.info, subject, folder, fiducials="estimated")
            fitter.fit_fiducials(verbose="ERROR")
            first = fitter.trans
            last = head_to_mri(folder / "opm-candidate-trans.fif")
            delta = last["trans"] @ np.linalg.inv(first["trans"])
            transforms.append(dict(case=case, device=device,
                                   relative_rotation_deg=float(np.rad2deg(
                                       Rotation.from_matrix(delta[:3, :3]).magnitude())),
                                   relative_translation_at_mri_origin_mm=float(
                                       np.linalg.norm(delta[:3, 3])*1000)))
            inputs = {"reference": {"Xfit": [r for r in sq if r["case"] == case]}}
            if device == "opm":
                inputs = {}
                for geometry, directory in (("sphere", "candidate-overlays-with-simnet"),
                                            ("envelope", "candidate-envelope-overlays")):
                    opm = read_table(args.run / directory / f"{case}_opm_mri_candidate.csv")
                    inputs[geometry] = {method: [r for r in opm if r["method"] == method]
                                        for method in dict.fromkeys(r["method"] for r in opm)}
            for geometry, methods in inputs.items():
                for method, rows in methods.items():
                    xyz = coordinates(rows, "" if device == "squid" else "peak_") / 1000
                    positions = {stage: mne.transforms.apply_trans(transform, xyz)*1000
                                 for stage, transform in (("fiducials", first), ("icp", last))}
                    movement = np.linalg.norm(positions["icp"]-positions["fiducials"], axis=1)
                    shifts.append(dict(case=case, device=device, geometry=geometry, method=method, n=len(xyz),
                                       median_coordinate_shift_mm=float(np.median(movement)),
                                       p90_coordinate_shift_mm=float(np.quantile(movement, .9)),
                                       max_coordinate_shift_mm=float(movement.max())))
                    if device == "squid":
                        ref_positions = positions
                        continue
                    for stage, values in positions.items():
                        agreement.append(dict(case=case, geometry=geometry, method=method,
                                              stage=stage, opm_events=len(values),
                                              **compare(values, np.ones(len(values)), ref_positions[stage])))
    args.output.mkdir(parents=True)
    write_csv(args.output / "transform_changes.csv", transforms)
    write_csv(args.output / "coordinate_shifts.csv", shifts)
    write_csv(args.output / "patient_agreement.csv", agreement)


if __name__ == "__main__":
    main()
