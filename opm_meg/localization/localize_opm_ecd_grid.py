"""Fit one freely oriented grid dipole at each marked OPM spike time."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.data.check_opm_inputs import audit, noise_review_channels
from opm_meg.evaluation.compare_squid_reference import compare
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.localization.localize_real import prepare_waveforms
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.data.prepare_squid_pairs import HEAD, head_to_mri


def fit_grid(lead, signals):
    basis, singular, rotation = np.linalg.svd(lead, full_matrices=False)
    # Keep the two strongest detectable components at each grid location.
    if np.any(singular[:, 1] <= singular[:, 0] * 1e-10):
        raise ValueError("Expected at least two detectable dipole directions")
    # Accept a time series or a single marked topography per event.
    projected = np.einsum("ncr,ect->enrt", basis[:, :, :2], signals, optimize=True)
    energy = np.sum(projected**2, axis=(2, 3))
    winners = energy.argmax(axis=1)
    rows = np.arange(len(signals))
    total = np.sum(signals**2, axis=(1, 2))
    if np.any(total <= 0) or not np.isfinite(energy).all():
        raise ValueError("Expected finite nonzero spike topographies")
    gof = np.clip(energy[rows, winners] / total, 0, 1)
    coefficients = projected[rows, winners] / singular[winners, :2, None]
    moments = np.einsum("ert,erj->etj", coefficients, rotation[winners, :2])
    peak = np.linalg.norm(moments, axis=2).argmax(axis=1)
    moment = moments[rows, peak]
    return winners, gof, moment


def sensor_peak_samples(signals):
    """Select maximum sensor field power from -50 through +120 ms."""
    start, stop = 30, 65
    if signals.ndim != 3 or signals.shape[-1] != 100:
        raise ValueError("Expected -200 through +295 ms waveforms sampled at 200 Hz")
    return start + np.sum(signals[:, :, start:stop]**2, axis=1).argmax(axis=1)


def analyze_case(run, output, case, squid, fit_time_ms=0, whole_window=False, sensor_peak=False,
                 sensor_offset_mm=0, omit_review_channels=False):
    inputs = {
        "epochs": run / "opm-input" / case / "opm-spike-epo.fif",
        "covariance": run / "opm-input" / case / "noise-qc/opm-baseline-cov.fif",
        "forward": run / f"origin-fwd-{sensor_offset_mm}" / case / "opm-point-sphere-fwd.fif",
        "opm_transform": run / "coreg-python-batch" / case / "opm/opm-candidate-trans.fif",
        "squid_transform": run / "coreg-python-batch" / case / "squid/opm-candidate-trans.fif",
    }
    epochs = mne.read_epochs(inputs["epochs"], verbose="ERROR")
    covariance = mne.read_cov(inputs["covariance"], verbose="ERROR")
    forward = mne.read_forward_solution(inputs["forward"], verbose="ERROR")
    checks = audit(epochs, covariance, forward)
    if checks["columns_per_source"] != 3 or forward["coord_frame"] != HEAD or forward["surf_ori"]:
        raise ValueError("Expected free Cartesian dipoles in head coordinates")
    wave, events = prepare_waveforms(epochs)
    gain = forward["sol"]["data"][checks["forward_row_indices"]]
    names = epochs.ch_names
    excluded = []
    if omit_review_channels:
        inputs["noise_review"] = run / "opm-input" / case / "noise-qc/noise_summary.json"
        excluded = noise_review_channels(inputs["noise_review"], names)
    picks = [i for i, name in enumerate(names) if name not in excluded]
    names = [names[i] for i in picks]
    info = mne.pick_info(epochs.info, picks)
    selected_cov = mne.pick_channels_cov(covariance, include=names, ordered=True)
    whitener, whitened_names = mne.cov.compute_whitener(selected_cov, info, rank="full", verbose="ERROR")
    if whitened_names != names:
        raise ValueError("Whitening channel order differs")
    signal = whitener @ wave[:, picks, :]
    selected = None
    if sensor_peak:
        selected = sensor_peak_samples(signal)
        signal = np.take_along_axis(signal, selected[:, None, None], axis=2)
    elif not whole_window:
        index = (fit_time_ms + 200) // 5
        selected = np.full(len(events), index)
        signal = signal[:, :, index:index + 1]
    lead = (whitener @ gain[picks]).reshape(len(names), -1, 3).transpose(1, 0, 2)
    winner, gof, moment = fit_grid(lead, signal)
    xyz = forward["source_rr"][winner]
    positions = mne.transforms.apply_trans(head_to_mri(inputs["opm_transform"]), xyz) * 1000
    reference = mne.transforms.apply_trans(head_to_mri(inputs["squid_transform"]),
                                          coordinates(squid, "") / 1000) * 1000
    rows = []
    method = ("ECD-grid-sensor-peak" if sensor_peak else
              "ECD-grid-window" if whole_window else "ECD-grid")
    for i, (event, head, mri, dipole) in enumerate(zip(events, xyz * 1000, positions, moment * 1e9,
                                                       strict=True)):
        rows.append(dict(case=case, event=event, epoch_row=i, method=method,
                         coordinate_space="head_mm", source_row=int(winner[i]),
                         selected_time_from_marker_ms=int((selected[i]-40)*5) if selected is not None else "",
                         gof_pct=float(100*gof[i]),
                         **{f"peak_{axis}_mm": value for axis, value in zip("xyz", head)},
                         **{f"candidate_mri_peak_{axis}_mm": value for axis, value in zip("xyz", mri)},
                         **{f"moment_{axis}_nAm": value for axis, value in zip("xyz", dipole)}))
    folder = output / case
    folder.mkdir()
    write_csv(folder / "opm_points.csv", rows)
    summary = dict(case=case, method=method, geometry="candidate_sphere",
                   sensor_offset_mm=sensor_offset_mm,
                   channels=len(names), excluded_channels=" ".join(excluded),
                   opm_events=len(events), median_whitened_gof_pct=float(100*np.median(gof)),
                   **compare(positions, np.ones(len(events)), reference))
    metadata = dict(inputs={key: {"path": str(path.resolve()), "sha256": digest(path)}
                            for key, path in inputs.items()},
                    fit_time_ms=None if whole_window or sensor_peak else fit_time_ms,
                    fit_window_ms=[-200, 295] if whole_window else None,
                    sensor_peak_search_ms=[-50, 120] if sensor_peak else None,
                    exported_moment="maximum-amplitude fitted moment",
                    baseline_ms=[-200, -105], fitted_components=2,
                    excluded_channels=excluded,
                    mne_version=mne.__version__)
    (folder / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    figure, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, (a, b) in zip(axes, ((0, 1), (0, 2), (1, 2)), strict=True):
        ax.scatter(positions[:, a], positions[:, b], s=15, alpha=.5, label=f"OPM ({len(positions)})")
        ax.scatter(reference[:, a], reference[:, b], s=16, marker="x", label=f"SQUID ({len(reference)})")
        ax.set(xlabel=f"MRI {'XYZ'[a]} (mm)", ylabel=f"MRI {'XYZ'[b]} (mm)", aspect="equal")
    axes[-1].legend()
    figure.suptitle(f"{case} | {method} and SQUID references | Candidate geometry")
    figure.savefig(folder / "opm_squid_dipoles.png", dpi=155)
    plt.close(figure)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sensor-offset-mm", type=int, choices=(-6, 0, 6), default=0)
    parser.add_argument("--omit-review-channels", action="store_true",
                        help="Exclude channels already flagged by pre-spike noise QC")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--fit-time-ms", type=int, default=0)
    timing.add_argument("--whole-window", action="store_true")
    timing.add_argument("--sensor-peak", action="store_true")
    args = parser.parse_args()
    if args.fit_time_ms % 5 or not -200 <= args.fit_time_ms <= 295:
        parser.error("Fit time must be a 5 ms sample from -200 through 295 ms")
    squid = read_table(args.run / "reproduced/squid_dipoles.csv")
    args.output.mkdir(parents=True)
    summary = [analyze_case(args.run, args.output, case, [r for r in squid if r["case"] == case],
                            args.fit_time_ms, args.whole_window, args.sensor_peak,
                            args.sensor_offset_mm, args.omit_review_channels)
               for case in sorted({r["case"] for r in squid})]
    write_csv(args.output / "per_case.csv", summary)


if __name__ == "__main__":
    main()
