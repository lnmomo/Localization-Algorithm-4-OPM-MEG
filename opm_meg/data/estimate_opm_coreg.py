"""Estimate a candidate rigid OPM-to-MRI registration and save its residuals."""

import argparse
import json
import shutil
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
from mne.coreg import Coregistration
from mne.io.constants import FIFF
from scipy import ndimage
from scipy.spatial import cKDTree

from opm_meg.data.audit_squid_handoff import read_squid


def scalp_surface(t1):
    image = nib.load(t1)
    # The project thresholds T1 at 20. Build a 2 mm voxel-face mesh of its outer boundary.
    volume = np.asarray(image.dataobj)[::2, ::2, ::2] > 20
    labels, _ = ndimage.label(volume)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    if not counts.max():
        raise ValueError("T1 contains no foreground at the scalp threshold")
    volume = ndimage.binary_fill_holes(ndimage.binary_closing(labels == counts.argmax()))
    faces = []
    offsets = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    for axis in range(3):
        for sign in (-1, 1):
            exposed = np.argwhere(volume & ~np.roll(volume, -sign, axis=axis))
            corners = np.repeat((2 * exposed)[:, None, :], 4, axis=1)
            corners[:, :, axis] += sign
            other = [(axis + 1) % 3, (axis + 2) % 3]
            corners[:, :, other] += offsets
            faces.append(corners if sign == 1 else corners[:, ::-1])
    vertices, indices = np.unique(np.concatenate(faces).reshape(-1, 3), axis=0,
                                  return_inverse=True)
    quads = indices.reshape(-1, 4)
    triangles = np.concatenate((quads[:, [0,1,2]], quads[:, [0,2,3]]))
    return nib.affines.apply_affine(image.header.get_vox2ras_tkr(), vertices), triangles


def register(raw, mri_subject, output, *, device="opm", omit_mm=None):
    out = output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    subject = mri_subject.resolve(strict=True)
    local = out / subject.name
    transform_rel = Path("mri/transforms/talairach.xfm")
    (local / transform_rel.parent).mkdir(parents=True)
    shutil.copy2(subject / transform_rel, local / transform_rel)
    t1_rel = Path("mri/T1.mgz")
    shutil.copy2(subject / t1_rel, local / t1_rel)
    (local / "bem").mkdir()
    vertices, triangles = scalp_surface(local / t1_rel)
    mne.write_surface(local / "bem/outer_skin.surf", vertices, triangles, verbose="ERROR")
    recording = read_squid(raw) if device == "squid" else mne.io.read_raw_fif(raw, verbose="ERROR")
    info = recording.info
    fit = Coregistration(info, subject.name, out, fiducials="estimated")
    fit.fit_fiducials(verbose="ERROR")
    before = fit.compute_dig_mri_distances() * 1000
    mne.write_trans(out / "fiducials-trans.fif", fit.trans, verbose="ERROR")
    fit.fit_icp(n_iterations=30, nasion_weight=2, verbose="ERROR")
    after = fit.compute_dig_mri_distances() * 1000
    mne.write_trans(out / "opm-candidate-trans.fif", fit.trans, verbose="ERROR")
    if omit_mm is not None:
        fit.omit_head_shape_points(omit_mm / 1000)
        retained = fit.compute_dig_mri_distances()
        if len(retained) < len(after) / 2:
            raise ValueError("Outlier threshold retained less than half of the digitized points")
        fit.fit_icp(n_iterations=30, nasion_weight=2, verbose="ERROR")
        mne.write_trans(out / "trimmed-candidate-trans.fif", fit.trans, verbose="ERROR")
        points = np.array([point["r"] for point in info["dig"]
                           if point["kind"] == FIFF.FIFFV_POINT_EXTRA
                           and point["coord_frame"] == FIFF.FIFFV_COORD_HEAD])
        distances = cKDTree(vertices).query(mne.transforms.apply_trans(fit.trans, points) * 1000)[0]
    np.savetxt(out / "scalp_residuals_mm.csv", np.column_stack((before, after)),
               delimiter=",", header="fiducials_fit_mm,icp_fit_mm", comments="")
    stats = {stage: {"rms_mm": float(np.sqrt(np.mean(values**2))),
                     "median_mm": float(np.median(values)),
                     "p90_mm": float(np.percentile(values, 90))}
             for stage, values in (("fiducials", before), ("icp", after))}
    summary = dict(status="candidate", points=len(after), distances=stats,
                   raw=str(raw.resolve()), t1=str(subject / "mri/T1.mgz"),
                   device=device, mri_fiducials="template_estimated",
                   scalp="T1 threshold 20, largest component, 2 mm voxel-face mesh")
    if omit_mm is not None:
        summary.update(trimmed_threshold_mm=omit_mm, omitted_points=int(len(after)-len(retained)),
                       trimmed_all_head_shape=dict(median_mm=float(np.median(distances)),
                                                   p90_mm=float(np.quantile(distances, .9))))
    (out / "coreg_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("mri_subject", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("opm", "squid"), default="opm")
    parser.add_argument("--omit-mm", type=float, help="Save a second ICP fit after removing outliers")
    args = parser.parse_args()
    if args.omit_mm is not None and args.omit_mm <= 0:
        parser.error("--omit-mm must be positive")
    print(json.dumps(register(args.raw, args.mri_subject, args.output,
                              device=args.device, omit_mm=args.omit_mm), indent=2))


if __name__ == "__main__":
    main()
