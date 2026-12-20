"""Generate patient-specific SimNet assets and labels from candidate OPM forwards."""

import argparse
import hashlib
import json
from pathlib import Path

import mne
import numpy as np
from nibabel.freesurfer.io import read_annot, read_geometry
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from opm_meg.evaluation.benchmark_sources import generate


def mesh_labels(subject, src):
    areas, labels = [], []
    for hemi, space, offset in zip(("lh", "rh"), src, (0, 1000)):
        vertices, triangles = read_geometry(subject / "surf" / f"{hemi}.white")
        vertno = space["vertno"]
        corners = vertices[triangles]
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0],
                                       corners[:, 2] - corners[:, 0]), axis=1) / 200
        vertex_area = np.bincount(triangles.ravel(), weights=np.repeat(area / 3, 3),
                                  minlength=len(vertices))
        _, nearest = cKDTree(vertices[vertno]).query(vertices)
        areas.extend(np.bincount(nearest, weights=vertex_area, minlength=len(vertno)))
        annotation, _, _ = read_annot(subject / "label" / f"{hemi}.aparc.annot")
        labels.extend(annotation[vertno] + 1 + offset)
    return np.array(areas), np.array(labels)


def prepare(path, coreg, out, samples):
    case = path.parent.name
    report = json.loads((coreg / case / "opm/coreg_summary.json").read_text(encoding="utf-8"))
    subject = Path(report["t1"]).parent.parent
    forward = mne.read_forward_solution(path, verbose="ERROR")
    fixed = mne.convert_forward_solution(forward, surf_ori=True, force_fixed=True,
                                         use_cps=False, verbose="ERROR")
    xyz = fixed["source_rr"] * 1000
    share, labels = mesh_labels(subject, fixed["src"])
    lead = fixed["sol"]["data"]
    if lead.shape != (64, len(xyz)) or len(share) != len(xyz) or (share <= 0).any():
        raise ValueError(f"{case}: inconsistent training grid, area or channel count")
    out.mkdir()
    np.savez_compressed(out / "assets.npz", xyz_mm=xyz, share_cm2=share, parcel_label=labels,
                        channel_names=fixed["sol"]["row_names"], coordinate_space="head_mm")
    unique_labels = np.unique(labels)
    parcel_xyz = [np.average(xyz[labels == label], weights=share[labels == label], axis=0)
                  for label in unique_labels]
    np.save(out / "parcel_dist_mm.npy", cdist(parcel_xyz, parcel_xyz))
    (out / "parcels.json").write_text(json.dumps({"labels": unique_labels.tolist()}), encoding="utf-8")
    for split, n, seed in (("train", samples, 20261212), ("independent_test", 200, 20261216)):
        x, p, snr, _, w = map(np.asarray, zip(*generate(xyz, share, lead, n, seed)))
        area = p @ share
        center = (p * share) @ xyz / area[:, None]
        np.savez_compressed(out / f"{split}.npz", X=x, P=p.astype(np.float32), W=w,
                            centroid=center.astype(np.float32), area_cm2=area.astype(np.float32),
                            latency_s=(np.abs(w).argmax(axis=1) / 200 - .2).astype(np.float32),
                            snr_db=snr.astype(np.float32))
    (out / "provenance.json").write_text(json.dumps(dict(
        case=case, status="exploratory", forward=str(path.resolve()),
        forward_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_orientation="cortical normal", area="white-surface triangles assigned to nearest retained vertex",
        training_simulation="project single-patch generator with independent Gaussian sensor noise",
        training_seed=20261212, independent_test_seed=20261216, channels=64,
        sources=len(xyz), samples=samples), indent=2), encoding="utf-8")
    print(case, len(xyz), "sources", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("forward", "coreg", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--conductor", choices=("sphere", "envelope-bem"), default="sphere")
    args = parser.parse_args()
    if args.samples < 3:
        parser.error("expected at least three simulated samples")
    paths = sorted(args.forward.glob(f"*/opm-point-{args.conductor}-fwd.fif"))
    if not paths:
        parser.error("no forward files found for the requested conductor")
    args.output.mkdir(parents=True)
    for path in paths:
        prepare(path, args.coreg, args.output / path.parent.name, args.samples)


if __name__ == "__main__":
    main()
