"""Convert explicitly matched dipole/peak locations to patient MRI surface RAS mm."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import mne
import numpy as np
from mne.transforms import apply_trans, invert_transform

HEAD = mne.transforms.Transform("head", "mri")["from"]
MRI = mne.transforms.Transform("head", "mri")["to"]


@lru_cache(maxsize=32)
def head_to_mri(path):
    transform = mne.read_trans(path, verbose="ERROR")
    direction = transform["from"], transform["to"]
    matrix = transform["trans"]
    rotation = matrix[:3, :3]
    if (not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
        raise ValueError(f"{path}: expected a finite rigid head/MRI transform")
    if direction == (HEAD, MRI):
        return transform
    if direction == (MRI, HEAD):
        return invert_transform(transform)
    raise ValueError(f"{path}: expected a head/MRI transform")


@lru_cache(maxsize=32)
def read_dipoles(path):
    dipoles = mne.read_dipole(path, verbose="ERROR")
    if not isinstance(dipoles, mne.Dipole):
        raise ValueError(f"{path}: expected sequential dipole fits")
    return dipoles


@lru_cache(maxsize=32)
def read_opm_table(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read_opm_point(spec, base, case, method):
    path = (base / spec["points_file"]).resolve(strict=True)
    index, event = spec["epoch_row"], spec["event"]
    if type(index) is not int or index < 0 or not event.strip():
        raise ValueError("Specify a nonnegative epoch_row and its OPM event label")
    selected = [row for row in read_opm_table(path)
                if (row["case"], row["event"], row["epoch_row"], row["method"])
                == (case, event, str(index), method)]
    if len(selected) != 1:
        raise ValueError(f"{path}: expected exactly one OPM result for {case}/{event}/{index}/{method}")
    row = selected[0]
    if row["coordinate_space"] != spec["space"]:
        raise ValueError(f"{path}: OPM coordinate space differs from the manifest")
    point = spec.get("point", "peak")
    if point not in ("peak", "centroid"):
        raise ValueError("OPM point must be peak or centroid")
    xyz = np.array([float(row[f"{point}_{axis}_mm"]) for axis in "xyz"])
    return xyz, f"{path} (event {event}, epoch row {index}, method {method}, {point})"


def read_point(spec, base, mri_id, *, opm_key=None):
    if spec["mri_id"] != mri_id:
        raise ValueError("Both device points must refer to the declared patient MRI")
    if "points_file" in spec:
        if (opm_key is None or {"xyz", "dipole_file"} & spec.keys()
                or spec["space"] not in {"head_mm", "patient_mri_mm"}):
            raise ValueError("An OPM points table supplies one point in millimeters")
        xyz, source = read_opm_point(spec, base, *opm_key)
        time_ms = ""
    elif "dipole_file" in spec:
        if "xyz" in spec or spec["space"] != "head_m":
            raise ValueError("A dipole file supplies head_m coordinates")
        path = (base / spec["dipole_file"]).resolve(strict=True)
        fits = read_dipoles(path)
        index = spec["dipole_index"]
        if type(index) is not int or not 0 <= index < len(fits):
            raise ValueError(f"{path}: dipole_index must explicitly select a zero-based fit row")
        xyz = fits.pos[index]
        source = f"{path} (fit row {index})"
        time_ms = float(fits.times[index] * 1000)
        if not np.isfinite(time_ms):
            raise ValueError(f"{path}: non-finite dipole fit time")
    else:
        xyz = np.asarray(spec["xyz"], dtype=float)
        source = spec["source"]
        time_ms = ""
    if xyz.shape != (3,) or not np.isfinite(xyz).all() or not source:
        raise ValueError("Each point needs three finite coordinates and an identifiable source")
    space = spec["space"]
    if space == "patient_mri_mm":
        if "trans" in spec:
            raise ValueError("Points already in patient MRI surface RAS do not need a transform")
        return xyz, source, "", time_ms
    if space not in {"head_m", "head_mm"}:
        raise ValueError("Use head_m, head_mm, or patient_mri_mm (surface RAS)")
    path = (base / spec["trans"]).resolve(strict=True)
    head_m = xyz / 1000 if space == "head_mm" else xyz
    return apply_trans(head_to_mri(path), head_m) * 1000, source, str(path), time_ms


def prepare(manifest):
    pairs = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Manifest must contain a list of confirmed matches")
    rows = []
    seen = set()
    references = {}
    case_mris = {}
    for pair in pairs:
        case, match, method, mri_id = (
            pair[key].strip() for key in ("case", "match", "method", "mri_id")
        )
        key = case, match, method
        if not all((case, match, method, mri_id)) or key in seen:
            raise ValueError("Require unique case/match/method and a patient MRI ID")
        if case_mris.setdefault(case, mri_id) != mri_id:
            raise ValueError(f"{case}: use one MRI reference across matches")
        seen.add(key)
        row = dict(case=case, match=match, method=method, mri_id=mri_id, space="patient_mri_mm")
        row.update(registration_status=pair.get("registration_status", "direct_manifest"),
                   registration_evidence=pair.get("registration_evidence", ""),
                   review_evidence=pair.get("review", {}).get("evidence", ""),
                   reviewer=pair.get("review", {}).get("reviewer", ""))
        for device in ("opm", "squid"):
            opm_key = (case, method) if device == "opm" else None
            xyz, source, transform, time_ms = read_point(
                pair[device], manifest.parent, mri_id, opm_key=opm_key)
            row.update({f"{device}_{axis}_mm": float(value) for axis, value in zip("xyz", xyz)})
            row[f"{device}_source"] = source
            row[f"{device}_transform"] = transform
            row[f"{device}_fit_time_ms"] = time_ms
        reference = tuple(value for name, value in row.items() if name.startswith("squid_"))
        if references.setdefault((case, match), reference) != reference:
            raise ValueError(f"{case}/{match}: all methods must use the same SQUID fit")
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        rows = prepare(args.manifest.resolve())
        with args.output.open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
