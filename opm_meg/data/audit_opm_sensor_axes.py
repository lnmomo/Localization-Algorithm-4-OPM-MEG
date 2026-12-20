"""Quantify how the three FIF sensor axes align with the candidate MRI head geometry."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from scipy.spatial import cKDTree

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.data.prepare_squid_pairs import head_to_mri


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_summary", type=Path)
    parser.add_argument("coreg", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = json.loads(args.audit_summary.read_text(encoding="utf-8"))
    details, summary = [], []
    for record in records:
        case = record["case"]
        raw = mne.io.read_raw_fif(record["opm_fif"], verbose="ERROR")
        info = raw.info
        pose = np.array([ch["loc"] for ch in info["chs"]])
        basis = pose[:, 3:12].reshape(-1, 3, 3)
        if len(pose) != 64 or info["dev_head_t"] is None or not np.isfinite(pose).all():
            raise ValueError(f"{case}: expected 64 valid sensor poses and a device-to-head transform")
        if not np.allclose(basis @ basis.transpose(0, 2, 1), np.eye(3), atol=1e-4):
            raise ValueError(f"{case}: sensor axes are not orthonormal")
        path = args.coreg / case / "opm"
        transform = head_to_mri(path / "opm-candidate-trans.fif")
        matrix = transform["trans"] @ info["dev_head_t"]["trans"]
        locations = mne.transforms.apply_trans(matrix, pose[:, :3]) * 1000
        axes = basis @ matrix[:3, :3].T
        model = mne.make_sphere_model(r0="auto", head_radius="auto", info=info, verbose="ERROR")
        center = mne.transforms.apply_trans(transform, model["r0"]) * 1000
        radial = locations - center
        radial /= np.linalg.norm(radial, axis=1, keepdims=True)
        alignment = np.einsum("nki,ni->nk", axes, radial)
        angle = np.rad2deg(np.arccos(np.clip(np.abs(alignment), 0, 1)))
        meta = json.loads((path / "coreg_summary.json").read_text(encoding="utf-8"))
        subject = Path(meta["t1"]).parent.parent.name
        scalp, _ = mne.read_surface(path / subject / "bem/outer_skin.surf", verbose="ERROR")
        tree = cKDTree(scalp)
        clearance = tree.query(locations)[0]
        for i, channel in enumerate(info["ch_names"]):
            details.append(dict(case=case, channel=channel, coil_type=int(info["chs"][i]["coil_type"]),
                                **{f"mri_{axis}_mm": locations[i, j] for j, axis in enumerate("xyz")},
                                **{f"{axis}_radial_angle_deg": angle[i,j] for j, axis in enumerate("xyz")},
                                local_z_points_outward=bool(alignment[i, 2] > 0),
                                distance_from_scalp_vertex_mm=clearance[i]))
        summary.append(dict(case=case, channels=len(pose),
                            **{f"median_{axis}_radial_angle_deg": float(np.median(angle[:,j]))
                               for j, axis in enumerate("xyz")},
                            z_most_radial_channels=int((angle.argmin(axis=1) == 2).sum()),
                            z_outward_channels=int((alignment[:,2] > 0).sum()),
                            median_scalp_vertex_distance_mm=float(np.median(clearance))))
    args.output.mkdir(parents=True)
    write_csv(args.output / "per_sensor.csv", details)
    write_csv(args.output / "per_case.csv", summary)


if __name__ == "__main__":
    main()
