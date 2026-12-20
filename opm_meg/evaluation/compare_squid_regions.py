"""Score a confirmed SQUID region already sampled on an OPM patient-MRI grid."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from opm_meg.evaluation.compare_squid_points import write_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    spec = json.loads(manifest.read_text(encoding="utf-8-sig"))
    case, match, mri_id = (spec[k].strip() for k in ("case", "match", "mri_id"))
    if not all((case, match, mri_id)):
        parser.error("Provide a confirmed case, match, and patient MRI ID")
    files = {name: (manifest.parent / spec[name]["file"]).resolve(strict=True)
             for name in ("opm", "squid")}
    for name in files:
        if (spec[name]["mri_id"] != mri_id or spec[name]["space"] != "patient_mri_mm"
                or not spec[name]["source"].strip()):
            parser.error("Both inputs must document the same patient MRI surface RAS space and source")
    methods = spec["opm"]["methods"]
    if (not isinstance(methods, list) or not methods or len(set(methods)) != len(methods)
            or any(not isinstance(name, str) or not name.strip() for name in methods)
            or {"xyz_mm", "share_cm2"} & set(methods)):
        parser.error("Expected unique nonempty source map keys")
    with np.load(files["opm"]) as opm, np.load(files["squid"]) as squid:
        xyz = opm["xyz_mm"]
        share = opm["share_cm2"]
        mask = squid["mask"]
        if not np.array_equal(xyz, squid["xyz_mm"]):
            parser.error("SQUID and OPM must use identical ordered grid coordinates")
        if (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all()
                or share.shape != (len(xyz),) or not np.isfinite(share).all()
                or not (share > 0).all() or mask.shape != share.shape
                or not np.isin(mask, [0, 1]).all() or not mask.any()):
            parser.error("Expected finite 3D points, positive areas, and a nonempty binary SQUID mask")
        ref = mask.astype(bool)
        reference_area = float(share[ref].sum(dtype=float))
        active_by_method = {}
        rows = []
        for name in methods:
            score = opm[name]
            if (score.shape != share.shape or not np.isfinite(score).all()
                    or (score < 0).any() or score.max() <= 0):
                parser.error(f"Expected one finite nonnegative region map for {name}")
            active = score >= .5*score.max()
            area = float(share[active].sum(dtype=float))
            overlap = float(share[active & ref].sum(dtype=float))
            rows.append(dict(case=case, match=match, method=name, mri_id=mri_id,
                             estimated_area_cm2=area, squid_area_cm2=reference_area,
                             intersection_cm2=overlap, area_error_cm2=abs(area-reference_area),
                             dice=2*overlap/(area+reference_area),
                             precision=overlap/area, recall=overlap/reference_area))
            active_by_method[name] = active
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / "region_metrics.csv", rows)
    provenance = {name: dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                             source=spec[name]["source"]) for name, p in files.items()}
    (args.output / "summary.json").write_text(json.dumps(
        dict(case=case, match=match, mri_id=mri_id, inputs=provenance, threshold_fraction=.5),
        indent=2, ensure_ascii=False), encoding="utf-8")
    fig, axes = plt.subplots(len(methods), 2, figsize=(9, 3.5*len(methods)), squeeze=False,
                             layout="constrained")
    for (ax_xy, ax_xz), (method, active) in zip(axes, active_by_method.items()):
        for ax, y in ((ax_xy, 1), (ax_xz, 2)):
            ax.scatter(xyz[:, 0], xyz[:, y], c="#e0e3e6", s=2)
            for region, color, label in ((active & ~ref, "#268692", "OPM only"),
                                         (ref & ~active, "#ae563f", "SQUID only"),
                                         (active & ref, "#4c3a7e", "Overlap")):
                ax.scatter(xyz[region, 0], xyz[region, y], c=color, s=13, label=label)
            ax.set(title=method, xlabel="X (mm)", ylabel=f"{'XYZ'[y]} (mm)", aspect="equal")
    axes[0, 1].legend(fontsize=8)
    fig.suptitle(f"{case} / {match} · Patient MRI region comparison")
    fig.savefig(args.output / "regions.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
