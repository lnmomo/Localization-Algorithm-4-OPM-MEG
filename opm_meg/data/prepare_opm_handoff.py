"""Prepare OPM epochs and independent pre-spike noise windows from a SQUID audit."""

import argparse
import json
from collections import Counter
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos, resample_poly

from opm_meg.data.audit_squid_handoff import write_csv


def prepare_case(record, output):
    raw = mne.io.read_raw_fif(record["opm_fif"], verbose="ERROR")
    rate = raw.info["sfreq"]
    if rate != 1000 or raw.get_channel_types() != ["mag"] * 64:
        raise ValueError("Expected 64 magnetometers recorded at 1000 Hz")
    if raw.info["bads"] or raw.info["projs"]:
        raise ValueError("Review bad channels and projection settings before preparing epochs")
    case = record["case"]
    times = np.loadtxt(record["opm_event_file"], ndmin=1)
    if times.ndim != 1 or len(times) != record["opm_events"] or not np.isfinite(times).all():
        raise ValueError(f"{case}: event list no longer matches audit")
    centers = np.rint(times * rate).astype(int)
    counts = Counter(centers)
    notch = tf2sos(*iirnotch(50, 30, fs=rate))
    band = butter(4, (1, 80), fs=rate, btype="bandpass", output="sos")
    rows, epochs, events, noise_indices, noise_windows = [], [], [], [], []
    for index in np.argsort(centers, kind="stable"):
        center = centers[index]
        name = f"spike_{1 + index:04d}"
        row = dict(case=case, event=name, label_row=int(index), recorded_seconds=times[index],
                   sample=int(center + raw.first_samp), epoch_row="", status="kept",
                   noise_baseline=False, noise_status="")
        rows.append(row)
        if center < 500 or center + 300 >= raw.n_times:
            row["status"] = "incomplete_window"
            continue
        # Keep unique event rows even when multiple labels mark the same sample.
        start = max(0, center - 2500)
        start += (center - start) % 5
        stop = min(raw.n_times, center + 2301)
        data = raw.get_data(start=start, stop=stop)
        filtered = sosfiltfilt(band, sosfiltfilt(notch, data, axis=1), axis=1)
        filtered = resample_poly(filtered, 1, 5, axis=1)
        local = (center - start) // 5
        epoch = filtered[:, local - 100:local + 61]
        if epoch.shape != (64, 161) or not np.isfinite(epoch).all():
            raise ValueError(f"{case}: invalid waveform at {name}")
        row["epoch_row"] = len(epochs)
        epochs.append(epoch)
        events.append((len(epochs), 0, index + 1, name))
        lo, hi = center - 500, center - 205
        near_spike = np.any((centers >= lo - 100) & (centers <= hi + 100))
        overlap = any(lo <= end and hi >= begin for begin, end in noise_windows)
        row["noise_status"] = "near_other_marker" if near_spike else "overlap" if overlap else "kept"
        if not near_spike and not overlap:
            row["noise_baseline"] = True
            noise_windows.append((lo, hi))
            noise_indices.append(row["epoch_row"])
    if not noise_indices:
        raise ValueError(f"{case}: no isolated pre-spike noise windows")
    info = raw.info.copy()
    # Resample a single tiny data object to preserve sensor geometry and update info.
    info = mne.io.RawArray(np.zeros((64, 100)), info, verbose="ERROR").resample(
        200, verbose="ERROR").info
    with info._unlock():
        info["highpass"], info["lowpass"] = 1., 80.
    data = mne.EpochsArray(np.stack(epochs), info, events=np.array([row[:3] for row in events]),
                           tmin=-.5, event_id={row[3]: row[2] for row in events}, verbose="ERROR")
    folder = output / case
    folder.mkdir()
    data.save(folder / "opm-spike-epo.fif", fmt="double", verbose="ERROR")
    data[noise_indices].save(folder / "opm-noise-input-epo.fif", fmt="double", verbose="ERROR")
    write_csv(folder / "events.csv", rows)
    coil_types = dict(Counter(int(ch["coil_type"]) for ch in raw.info["chs"]))
    locs = np.array([ch["loc"][:12] for ch in raw.info["chs"]])
    axes = locs[:, 3:].reshape(-1, 3, 3)
    rotations = np.isclose(axes @ axes.transpose(0, 2, 1), np.eye(3), atol=1e-4).all(axis=(1, 2))
    proper = rotations & np.isclose(np.linalg.det(axes), 1, atol=1e-4)
    summary = dict(case=case, input_labels=len(times), saved_epochs=len(epochs),
                   noise_epochs=len(noise_indices), duplicate_sample_labels=len(times)-len(counts),
                   first_sample=int(raw.first_samp), source_sfreq_hz=rate,
                   input_highpass_hz=raw.info["highpass"], input_lowpass_hz=raw.info["lowpass"],
                   sample_rate_hz=200, bandpass_hz=[1, 80], notch_hz=50, notch_q=30,
                   coil_types=coil_types, channels_with_finite_sensor_positions=int(
                       np.isfinite(locs[:, :3]).all(axis=1).sum()),
                   channels_with_proper_rotation=int(proper.sum()), channel_names=raw.ch_names,
                   dev_head_transform_present=raw.info["dev_head_t"] is not None)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.audit_summary.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True)
    summaries = []
    for case in cases:
        summary = prepare_case(case, args.output)
        summaries.append(summary)
        print(summary["case"], summary["saved_epochs"], summary["noise_epochs"], flush=True)
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False),
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
