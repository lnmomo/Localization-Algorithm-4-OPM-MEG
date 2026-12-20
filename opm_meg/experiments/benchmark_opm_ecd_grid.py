"""Add marked-time and whole-window ECD scans to the archived OPM simulations."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import figures, measure
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.localization.localize_opm_ecd_grid import fit_grid, sensor_peak_samples
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def benchmark(run, baseline, output, timing_diagnostics=False):
    case = baseline.name
    assets = run / "origin-simnet-assets-0" / case
    test = assets / "independent_test.npz"
    forward = run / "origin-fwd-0" / case / "opm-point-sphere-fwd.fif"
    provenance = json.loads((baseline / "provenance.json").read_text(encoding="utf-8"))
    if provenance["test_sha256"] != digest(test) or provenance["forward_sha256"] != digest(forward):
        raise ValueError(f"{case}: original simulation input mismatch")
    fwd = mne.read_forward_solution(forward, verbose="ERROR")
    with np.load(assets / "assets.npz") as data:
        xyz, area = data["xyz_mm"], data["share_cm2"]
        channels = data["channel_names"].tolist()
    if channels != fwd["sol"]["row_names"] or not np.array_equal(xyz, fwd["source_rr"] * 1000):
        raise ValueError(f"{case}: channel or grid mismatch")
    with np.load(test) as data:
        signals, masks, snr = data["X"], data["P"].astype(bool), data["snr_db"]
        source_peaks = np.abs(data["W"]).argmax(axis=1)
    signals -= signals[:, :, :20].mean(axis=-1, keepdims=True)
    lead = fwd["sol"]["data"].reshape(len(channels), -1, 3).transpose(1, 0, 2)
    with np.load(baseline / "predictions.npz") as data:
        maps = {method: data[method] for method in data.files}
    rows = read_table(baseline / "per_sample.csv")
    if len(rows) != len(maps) * len(masks) or any(x.shape != masks.shape for x in maps.values()):
        raise ValueError(f"{case}: original method/sample coverage mismatch")
    summaries = []
    inputs = [("ECD-grid-0ms", signals[:, :, 40:41]), ("ECD-grid-window", signals)]
    if timing_diagnostics:
        # Use a fixed search interval around the simulated spike.
        # Sensor peaks use the observation only, with equal variance across sensors.
        sensor_peaks = sensor_peak_samples(signals)
        for method, indices in (("ECD-grid-sensor-peak", sensor_peaks),
                                ("ECD-grid-known-source-peak", source_peaks)):
            waveform = np.take_along_axis(signals, indices[:, None, None], axis=2)
            inputs.append((method, waveform))
        write_csv(output / f"{case}_timing.csv", [
            dict(case=case, sample=i, sensor_peak_ms=int((a-40)*5), source_peak_ms=int((b-40)*5))
            for i, (a, b) in enumerate(zip(sensor_peaks, source_peaks, strict=True))])
    for method, waveform in inputs:
        fits = [fit_grid(lead, batch) for batch in np.array_split(waveform, 10)]
        indices = np.concatenate([item[0] for item in fits])
        gof = np.concatenate([item[1] for item in fits])
        predicted = np.zeros(masks.shape, dtype=np.float32)
        predicted[np.arange(len(indices)), indices] = 1
        maps[method] = predicted
        metrics = [measure(estimate, mask, xyz, area, point_only=True)
                   for estimate, mask in zip(predicted, masks, strict=True)]
        rows.extend(dict(case=case, sample=i, method=method, snr_db=snr[i], **score)
                    for i, score in enumerate(metrics))
        summaries.append(dict(case=case, method=method, n=len(metrics),
                              peak_error_median_mm=float(np.median([row["peak_mm"] for row in metrics])),
                              peak_to_patch_median_mm=float(np.median(
                                  [row["peak_to_patch_mm"] for row in metrics])),
                              fit_gof_median_pct=float(100*np.median(gof))))
    folder = output / case
    folder.mkdir()
    write_csv(folder / "per_sample.csv", rows)
    np.savez_compressed(folder / "predictions.npz", **maps)
    plot_rows = [dict(row, peak_mm=float(row["peak_mm"])) for row in rows]
    figures(folder, plot_rows, {name: values[0] for name, values in maps.items()}, xyz, masks[0], 0)
    (folder / "provenance.json").write_text(json.dumps(dict(
        reference_benchmark=str(baseline.resolve()), test_sha256=digest(test),
        forward_sha256=digest(forward), new_methods=[method for method, _ in inputs],
        sensor_peak_search_ms=[-50, 120] if timing_diagnostics else None,
        known_source_peak_role="diagnostic using simulation truth" if timing_diagnostics else None,
        sensor_noise="equal channel variance in the simulation", fitted_components=2), indent=2),
        encoding="utf-8")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timing-diagnostics", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    summary = [row for case in sorted((args.run / "origin-common-0").glob("EPNC-*"))
               for row in benchmark(args.run, case, args.output, args.timing_diagnostics)]
    write_csv(args.output / "ecd_summary.csv", summary)


if __name__ == "__main__":
    main()
