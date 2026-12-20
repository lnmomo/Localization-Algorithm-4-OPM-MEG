"""Export local MRI slices at each recorded preauricular landmark for review."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import nibabel as nib
import numpy as np
from mne.io.constants import FIFF
from scipy.spatial import cKDTree

from opm_meg.data.audit_squid_handoff import read_squid, write_csv
from opm_meg.data.prepare_squid_pairs import head_to_mri


def render(case, device, image, positions, nearest, output):
    volume = np.asarray(image.dataobj)
    # Convert FreeSurfer surface RAS to this image's voxel coordinates.
    vox = np.linalg.inv(image.header.get_vox2ras_tkr())
    positions, nearest = (nib.affines.apply_affine(vox, xyz) for xyz in (positions, nearest))
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), layout="constrained")
    window = 30
    gray = np.quantile(volume[volume > 0], .97)
    for side, row, center, surface in zip(("LPA", "RPA"), axes, positions, nearest, strict=True):
        if np.any(center < 0) or np.any(center >= np.array(volume.shape)):
            raise ValueError(f"{case}/{device}: landmark outside T1 volume")
        for dim, ax in enumerate(row):
            x, y = [i for i in range(3) if i != dim]
            index = int(np.clip(np.rint(center[dim]), 0, volume.shape[dim]-1))
            ax.imshow(np.take(volume, index, axis=dim).T, origin="lower", cmap="gray",
                      vmin=0, vmax=gray, interpolation="nearest")
            ax.scatter(center[x], center[y], marker="+", c="#ffba26", s=85, label="Recorded landmark")
            ax.scatter(surface[x], surface[y], marker="o", facecolors="none", edgecolors="#54daed",
                       s=65, label="Nearest mesh vertex (projected)")
            ax.set(xlim=(center[x]-window, center[x]+window), ylim=(center[y]-window, center[y]+window),
                   title=f"{side} · voxel axis {dim}, slice {index}", xticks=[], yticks=[])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    fig.suptitle(f"{case} · {device.upper()} · preauricular landmarks on T1")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coreg", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rows = []
    for case in sorted(args.coreg.glob("EPNC-*")):
        for device in ("opm", "squid"):
            folder = case / device
            meta = json.loads((folder / "coreg_summary.json").read_text(encoding="utf-8"))
            subject = Path(meta["t1"]).parent.parent.name
            local = folder / subject
            if device == "squid":
                info = read_squid(Path(meta["raw"])).info
            else:
                info = mne.io.read_raw_fif(meta["raw"], preload=False, verbose="ERROR").info
            dig = {p["ident"]: p for p in info["dig"] if p["kind"] == FIFF.FIFFV_POINT_CARDINAL}
            selected = [dig[side] for side in (FIFF.FIFFV_POINT_LPA, FIFF.FIFFV_POINT_RPA)]
            if any(p["coord_frame"] != FIFF.FIFFV_COORD_HEAD for p in selected):
                raise ValueError(f"{case.name}/{device}: expected head-coordinate landmarks")
            positions = mne.transforms.apply_trans(head_to_mri(folder / "opm-candidate-trans.fif"),
                                                   np.array([p["r"] for p in selected])) * 1000
            scalp, _ = mne.read_surface(local / "bem/outer_skin.surf", verbose="ERROR")
            distance, which = cKDTree(scalp).query(positions)
            for side, xyz, target, d in zip(("LPA", "RPA"), positions, scalp[which], distance, strict=True):
                rows.append(dict(case=case.name, device=device, landmark=side, distance_to_mesh_mm=d,
                                 **{f"landmark_{axis}_mm": value for axis, value in zip("xyz", xyz)},
                                 **{f"nearest_vertex_{axis}_mm": value for axis, value in zip("xyz", target)}))
            render(case.name, device, nib.load(local / "mri/T1.mgz"), positions, scalp[which],
                   args.output / f"{case.name}_{device}_ears.png")
    write_csv(args.output / "ear_landmarks.csv", rows)


if __name__ == "__main__":
    main()
