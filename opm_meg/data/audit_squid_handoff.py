"""Inventory SQUID markers and exported dipoles alongside each OPM recording."""

import argparse
import csv
import importlib
import json
import re
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import mne
import numpy as np
from mne._fiff.open import FIFF, dir_tree_find
from opm_meg.data.prepare_squid_pairs import head_to_mri


def read_squid(path):
    """Handle empty FIFF reference blocks in the supplied MaxFilter files."""
    module = importlib.import_module("mne.io.fiff.raw")
    lookup = module._get_next_fname

    def skip_empty_refs(fid, fname, tree):
        for node in dir_tree_find(tree, FIFF.FIFFB_REF):
            if node["directory"] is None:
                node["directory"] = []
        return lookup(fid, fname, tree)

    with patch.object(module, "_get_next_fname", skip_empty_refs):
        return mne.io.read_raw_fif(path, verbose="ERROR")


def read_markers(path, raw_path):
    content = path.read_text(encoding="utf-8-sig")
    source = re.search(r':source-file\s+"([^"]+)"', content)
    if source is None or Path(source[1]).name != raw_path.name:
        raise ValueError(f"{path}: source-file does not match the SQUID FIF")
    markers = re.findall(r'\(:time\s+([^\s)]+)\)\s*\(:class\s+"([^"]+)"\)', content)
    if not markers or len(markers) != len(re.findall(r'\(:time\b', content)):
        raise ValueError(f"{path}: unsupported or empty marker list")
    times = np.array([float(time) for time, _ in markers])
    if not np.isfinite(times).all():
        raise ValueError(f"{path}: expected finite marker times")
    return times, [label for _, label in markers]


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_candidate_mri(rows, coreg, output):
    import matplotlib.pyplot as plt

    patient_ids = sorted({row["case"] for row in rows})
    figure, axes = plt.subplots(len(patient_ids), 3, squeeze=False, figsize=(10, 9),
                                layout="constrained")
    registered = []
    for case, panels in zip(patient_ids, axes):
        fits = [row for row in rows if row["case"] == case]
        path = coreg / case / "squid/opm-candidate-trans.fif"
        transform = head_to_mri(path)
        points = np.array([[row[key] for key in ("x_mm", "y_mm", "z_mm")] for row in fits])
        mri_mm = mne.transforms.apply_trans(transform, points / 1000) * 1000
        for row, (x, y, z) in zip(fits, mri_mm):
            registered.append(dict(row, candidate_mri_x_mm=x, candidate_mri_y_mm=y,
                                   candidate_mri_z_mm=z))
        for ax, (i, j) in zip(panels, ((0, 1), (0, 2), (1, 2))):
            ax.scatter(mri_mm[:, i], mri_mm[:, j], s=13, alpha=.65, color="#216869")
            ax.set(xlabel=f"{'XYZ'[i]} (mm)", ylabel=f"{'XYZ'[j]} (mm)",
                   title=f"{case} | {'XYZ'[i]}{'XYZ'[j]}", aspect="equal")
            ax.grid(alpha=.25)
    figure.suptitle("Exported SQUID dipoles in candidate patient MRI coordinates")
    figure.savefig(output / "squid_dipoles_mri_candidate.png", dpi=160)
    plt.close(figure)
    write_csv(output / "squid_dipoles_mri_candidate.csv", registered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Handoff directory containing megin and opmtxt")
    parser.add_argument("extracted", type=Path, help="Directory with extracted 012 and 025 files")
    parser.add_argument("output", type=Path)
    parser.add_argument("--coreg", type=Path, help="Directory with per-case candidate transforms")
    args = parser.parse_args()
    marker_rows, dipole_rows, summary = [], [], []
    for number, folder in (("009", args.root / "megin/EPNC-009"),
                           ("012", args.extracted / "EPNC-012"), ("025", args.extracted / "EPNC-025")):
        case = f"EPNC-{number}"
        squid_path, = folder.glob("*.fif")
        opm_path, = (args.root / "opmtxt").glob(f"{case}-*.fif")
        opm_labels, = (args.root / "opmtxt").glob(f"{case}-*.txt")
        evl, bdip = folder / "01.evl", folder / "01.bdip"
        raw = read_squid(squid_path)
        opm = mne.io.read_raw_fif(opm_path, verbose="ERROR")
        times, labels = read_markers(evl, squid_path)
        opm_times = np.loadtxt(opm_labels, ndmin=1)
        if (opm_times.ndim != 1 or not np.isfinite(opm_times).all()
                or np.any((opm_times < 0) | (opm_times > opm.times[-1]))):
            raise ValueError(f"{case}: OPM labels outside recording")
        dipoles = mne.read_dipole(bdip, verbose="ERROR")
        if not isinstance(dipoles, mne.Dipole):
            raise ValueError(f"{case}: expected a sequential BDIP export")
        # EVL and the existing Xfit export share the file-time axis.
        samples = np.rint(times * raw.info["sfreq"]).astype(int)
        indices = samples - raw.first_samp
        if np.any((indices < 0) | (indices >= raw.n_times)):
            raise ValueError(f"{case}: markers outside the FIF sample range")
        # Read the actual recorded data at each candidate sample, even with preload off.
        for index in np.unique(indices):
            window = raw.get_data(picks="meg", start=index, stop=index + 1)
            if not np.isfinite(window).all() or window.shape[1] != 1:
                raise ValueError(f"{case}: unreadable SQUID sample {index}")
        distances = np.abs(times[:, None] - dipoles.times)
        # Retain only mutual nearest neighbors within 30 ms, as candidate links.
        nearest_fit = distances.argmin(axis=1)
        nearest_marker = distances.argmin(axis=0)
        matched = 0
        for i, (time, label, sample, j) in enumerate(zip(times, labels, samples, nearest_fit)):
            linked = (nearest_marker[j] == i and distances[i, j] <= .030
                      and np.count_nonzero(distances[:, j] == distances[i, j]) == 1
                      and np.count_nonzero(distances[i] == distances[i, j]) == 1)
            matched += linked
            marker_rows.append(dict(case=case, marker_row=i, label=label, evl_seconds=time,
                                    sample=int(sample), tentative_bdip_row=int(j) if linked else "",
                                    fit_minus_marker_ms=(dipoles.times[j]-time)*1000 if linked else ""))
        for j, (time, xyz, gof, amplitude) in enumerate(zip(
                dipoles.times, dipoles.pos, dipoles.gof, dipoles.amplitude)):
            dipole_rows.append(dict(case=case, bdip_row=j, time_s=float(time), space="head_mm",
                                    x_mm=xyz[0]*1000, y_mm=xyz[1]*1000, z_mm=xyz[2]*1000,
                                    gof_pct=float(gof), amplitude_nAm=float(amplitude)*1e9))
        summary.append(dict(case=case, squid_meg_channels=len(mne.pick_types(raw.info, meg=True, exclude=[])),
                            squid_sfreq_hz=raw.info["sfreq"], squid_first_sample=int(raw.first_samp),
                            squid_last_sample=int(raw.last_samp), evl_events=len(times),
                            event_classes=dict(Counter(labels)), bdip_dipoles=len(dipoles),
                            repeated_marker_samples=int(len(samples) - len(np.unique(samples))),
                            candidate_evl_bdip_links=int(matched),
                            opm_channels=len(opm.ch_names), opm_events=len(opm_times),
                            squid_fif=str(squid_path.resolve()), opm_fif=str(opm_path.resolve()),
                            evl_file=str(evl.resolve()), bdip_file=str(bdip.resolve()),
                            opm_event_file=str(opm_labels.resolve())))
    report = json.dumps(summary, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "squid_markers.csv", marker_rows)
    write_csv(args.output / "squid_dipoles.csv", dipole_rows)
    (args.output / "summary.json").write_text(report, encoding="utf-8")
    if args.coreg:
        export_candidate_mri(dipole_rows, args.coreg, args.output)


if __name__ == "__main__":
    main()
