"""Inspect the candidate head-to-MRI fit and the raw sensor metadata."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne._fiff.constants import FIFF
from mne.transforms import apply_trans
from scipy.spatial import cKDTree

from opm_meg.data.prepare_squid_pairs import head_to_mri
from opm_meg.data.audit_squid_handoff import read_squid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=("OPM", "SQUID"), default="OPM")
    parser.add_argument("--output", type=Path, help="Directory for the QC plot and summary")
    args = parser.parse_args()
    run = args.run
    summary = json.loads((run / "coreg_summary.json").read_text(encoding="utf-8"))
    output = args.output or run
    if args.output:
        output.mkdir(parents=True)
    reader = read_squid if args.device == "SQUID" else mne.io.read_raw_fif
    raw = reader(summary["raw"]) if args.device == "SQUID" else reader(
        summary["raw"], verbose="ERROR")
    info = raw.info
    subject_dir = Path(summary["t1"]).parents[1]
    skin, _ = mne.read_surface(run / subject_dir.name / "bem/outer_skin.surf", verbose="ERROR")
    transform = head_to_mri(run / "opm-candidate-trans.fif")
    points = [p for p in info["dig"] if p["kind"] in
              (FIFF.FIFFV_POINT_CARDINAL, FIFF.FIFFV_POINT_EXTRA)]
    if any(p["coord_frame"] != FIFF.FIFFV_COORD_HEAD for p in points):
        raise ValueError("Expected digitized landmarks and head-shape points in head coordinates")
    xyz = apply_trans(transform, np.array([p["r"] for p in points])) * 1000
    distances = cKDTree(skin).query(xyz)[0]
    landmark = np.array([p["kind"] == FIFF.FIFFV_POINT_CARDINAL for p in points])
    if landmark.sum() != 3:
        raise ValueError("Expected three digitized landmarks")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), layout="constrained")
    for ax, (x, y) in zip(axes, ((0, 2), (1, 2), (0, 1))):
        ax.scatter(skin[:, x], skin[:, y], s=.5, color="#dadfe3", rasterized=True)
        samples = ax.scatter(xyz[~landmark, x], xyz[~landmark, y], s=5,
                             c=distances[~landmark], vmin=0, vmax=10, cmap="viridis")
        ax.scatter(xyz[landmark, x], xyz[landmark, y], s=35, marker="x", c="#c34135")
        ax.set(aspect="equal", xlabel=f'{"RAS"[x]} (mm)', ylabel=f'{"RAS"[y]} (mm)')
    fig.colorbar(samples, ax=axes, label="Distance to nearest scalp mesh vertex (mm)", extend="max")
    fig.suptitle(f"Candidate {args.device}–MRI alignment · crosses mark digitized landmarks")
    fig.savefig(output / "alignment_qc.png", dpi=150)
    plt.close(fig)

    coil_types = Counter(str(ch["coil_type"]) for ch in info["chs"])
    extra = distances[~landmark]
    audit = dict(device=args.device, head_shape_points=len(extra), digitized_landmarks=int(landmark.sum()),
                 median_head_shape_mm=float(np.median(extra)),
                 p90_head_shape_mm=float(np.percentile(extra, 90)),
                 head_shape_points_above_10mm=int((extra > 10).sum()),
                 landmark_distances_to_scalp_mm={str(p["ident"]): float(d)
                                                 for p, d, flag in zip(points, distances, landmark)
                                                 if flag},
                 raw_coil_types=dict(coil_types))
    (output / "alignment_qc.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
