"""Independently fit one exploratory SQUID dipole at every EVL marker."""

import argparse
import csv
import json
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

from opm_meg.data.audit_squid_handoff import read_squid, write_csv
from opm_meg.data.prepare_squid_pairs import head_to_mri


def fit_case(record, markers, exports, coreg, sample_at_xfit):
    case = record["case"]
    raw = read_squid(Path(record["squid_fif"])).pick("meg", exclude="bads")
    sfreq = raw.info["sfreq"]
    samples = np.array([int(marker["sample"]) for marker in markers])
    offsets = samples - raw.first_samp
    padding = round(sfreq)
    baseline_start = round(.250 * sfreq)
    baseline_end = round(.050 * sfreq)
    filter_sos = butter(4, (3, 70), btype="bandpass", fs=sfreq, output="sos")
    topographies, baselines = [], []
    baseline_intervals = set()
    for marker, offset in zip(markers, offsets):
        fit_offset = offset
        if sample_at_xfit and marker["tentative_bdip_row"]:
            fit_time = float(exports[marker["tentative_bdip_row"]]["time_s"])
            fit_offset = round(fit_time * sfreq) - raw.first_samp
        start = max(offset - padding, 0)
        stop = min(offset + padding + 1, raw.n_times)
        if offset < baseline_start or not start <= fit_offset < stop:
            raise ValueError(f"{case}: marker without a complete baseline or fit sample")
        values = sosfiltfilt(filter_sos, raw.get_data(start=start, stop=stop), axis=1)
        local = offset - start
        baseline = values[:, local - baseline_start:local - baseline_end]
        topographies.append(values[:, fit_offset - start] - baseline.mean(axis=1))
        # Exclude other marked spikes and avoid reusing overlapping noise windows.
        lo, hi = offset - baseline_start, offset - baseline_end
        other_spike = np.any((offsets >= lo - baseline_end) & (offsets < hi + baseline_end))
        overlap = any(lo < previous_hi and hi > previous_lo
                      for previous_lo, previous_hi in baseline_intervals)
        if not other_spike and not overlap:
            baseline_intervals.add((lo, hi))
            baselines.append(baseline - baseline.mean(axis=1, keepdims=True))
    if not baselines:
        raise ValueError(f"{case}: no usable pre-event windows for noise covariance")
    noise = np.concatenate(baselines, axis=1)
    dof = noise.shape[1] - len(baselines)
    covariance = mne.Covariance(noise @ noise.T / dof, raw.ch_names, [],
                                raw.info["projs"], nfree=dof)
    sphere = mne.make_sphere_model(r0="auto", head_radius="auto", info=raw.info,
                                   verbose="ERROR")
    # Each column is an independent topography. EVL times are restored in the output.
    evoked = mne.EvokedArray(np.stack(topographies, axis=1), raw.info, verbose="ERROR")
    dipoles, _ = mne.fit_dipole(evoked, covariance, sphere, rank=None, verbose="ERROR")
    if len(dipoles) != len(markers) or not np.isfinite(dipoles.pos).all():
        raise RuntimeError(f"{case}: incomplete SQUID fits")
    transform = head_to_mri(coreg / case / "squid/opm-candidate-trans.fif")
    mri = mne.transforms.apply_trans(transform, dipoles.pos) * 1000
    rows = []
    for marker, xyz, mri_xyz, gof, amplitude in zip(
            markers, dipoles.pos * 1000, mri, dipoles.gof, dipoles.amplitude):
        match = marker["tentative_bdip_row"]
        distance = ""
        if match:
            export = exports[match]
            old = np.array([float(export[key]) for key in ("x_mm", "y_mm", "z_mm")])
            distance = float(np.linalg.norm(xyz - old))
        sample = int(marker["sample"])
        if sample_at_xfit and match:
            sample = round(float(exports[match]["time_s"]) * sfreq)
        rows.append(dict(case=case, marker_row=marker["marker_row"], label=marker["label"],
                         evl_seconds=marker["evl_seconds"], sample=marker["sample"],
                         fit_sample=sample,
                         x_head_mm=xyz[0], y_head_mm=xyz[1], z_head_mm=xyz[2],
                         candidate_mri_x_mm=mri_xyz[0], candidate_mri_y_mm=mri_xyz[1],
                         candidate_mri_z_mm=mri_xyz[2], gof_pct=gof,
                         amplitude_nAm=amplitude * 1e9, tentative_bdip_row=match,
                         xfit_distance_mm=distance))
    distances = [row["xfit_distance_mm"] for row in rows if row["tentative_bdip_row"]]
    summary = dict(case=case, fits=len(rows), channels=len(raw.ch_names),
                   fit_timing="xfit_with_evl_fallback" if sample_at_xfit else "evl",
                   covariance_windows=len(baselines), covariance_samples=noise.shape[1],
                   sphere_center_head_m=sphere["r0"].tolist(),
                   sphere_outer_radius_m=float(sphere.radius),
                   median_gof_pct=float(np.median(dipoles.gof)),
                   xfit_candidate_links=len(distances),
                   median_xfit_distance_mm=float(np.median(distances)) if distances else None)
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("coreg", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", action="append", help="Restrict the run to specific case IDs")
    parser.add_argument("--sample-at-xfit", action="store_true",
                        help="Use existing Xfit times for linked markers as a diagnostic")
    args = parser.parse_args()
    recordings = json.loads((args.audit / "summary.json").read_text(encoding="utf-8"))
    with (args.audit / "squid_markers.csv").open(encoding="utf-8", newline="") as file:
        markers = list(csv.DictReader(file))
    with (args.audit / "squid_dipoles.csv").open(encoding="utf-8", newline="") as file:
        exports = list(csv.DictReader(file))
    selected = {record["case"] for record in recordings} if args.case is None else set(args.case)
    if not selected <= {record["case"] for record in recordings}:
        parser.error("unknown case ID")
    args.output.mkdir(parents=True, exist_ok=False)
    for record in recordings:
        case = record["case"]
        if case not in selected:
            continue
        rows, summary = fit_case(record, [row for row in markers if row["case"] == case],
                                 {row["bdip_row"]: row for row in exports if row["case"] == case},
                                 args.coreg, args.sample_at_xfit)
        write_csv(args.output / f"{case}_refits.csv", rows)
        (args.output / f"{case}_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
