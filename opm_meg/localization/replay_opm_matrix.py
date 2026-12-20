"""Exploratory OPM replay with the retained fixed-direction matrix."""

import argparse
import hashlib
import json
from pathlib import Path

import mne
import numpy as np

from opm_meg.evaluation.benchmark_sources import ASSETS, min_norm, scores, solve
from opm_meg.data.check_opm_inputs import audit
from opm_meg.evaluation.compare_squid_points import write_table
from opm_meg.localization.localize_opm_baselines import point_row, project_maps
from opm_meg.localization.localize_real import prepare_waveforms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", type=Path)
    parser.add_argument("covariance", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assume-historical-channel-order", action="store_true", required=True)
    args = parser.parse_args()
    epochs = mne.read_epochs(args.epochs, verbose="ERROR")
    cov = mne.read_cov(args.covariance, verbose="ERROR")
    checks = audit(epochs, cov)
    cov = mne.pick_channels_cov(cov, include=epochs.ch_names, ordered=True)
    wave, events = prepare_waveforms(epochs)
    with np.load(ASSETS) as assets:
        lead = assets["L"].astype(float)
        xyz = assets["xyz_mm"].astype(float)
    whiten, names = mne.cov.compute_whitener(cov, epochs.info, rank="full", verbose="ERROR")
    if names != epochs.ch_names:
        raise ValueError("Whitener and epoch channel order differ")
    g = whiten @ lead
    g /= np.median(np.linalg.norm(g, axis=0))
    kernels = min_norm(g)
    maps = {method: [] for method in (*kernels, "LCMV", "ECD-grid")}
    eye = np.eye(len(g))
    unit_lead = g / np.linalg.norm(g, axis=0)
    for waveform in wave:
        signal = whiten @ waveform
        for method, kernel in kernels.items():
            maps[method].append(scores(kernel @ signal))
        c = signal @ signal.T / signal.shape[1]
        filters = solve(c + .05 * c.trace() / len(g) * eye, g)
        maps["LCMV"].append(scores((filters / np.linalg.norm(filters, axis=0)).T @ signal))
        peak = np.sum((unit_lead.T @ signal)**2, axis=1).argmax()
        maps["ECD-grid"].append((np.arange(len(xyz)) == peak).astype(float))
    maps.update(project_maps(wave, epochs.info, {"sol": {"data": lead}}, cov, xyz, fixed=True))
    rows = [point_row("EPNC-003", i, events[i], method, "head_mm", xyz, values)
            for method, estimates in maps.items() for i, values in enumerate(estimates)]
    for row in rows:
        row["status"] = "exploratory_unverified_forward_row_names"
        if row["method"] == "ECD-grid":
            for axis in "xyz":
                row[f"centroid_{axis}_mm"] = ""
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / "exploratory_points.csv", rows)
    np.savez_compressed(args.output / "source_maps.npz", xyz_mm=xyz, events=events, **maps)
    inputs = {name: dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
              for name, path in (("epochs", args.epochs), ("covariance", args.covariance),
                                 ("assets", ASSETS))}
    summary = dict(case="EPNC-003", inputs=inputs, checks=checks, events=events,
                   forward_row_order="historical_assumption_unverified",
                   references_available=0, methods=list(maps), coordinate_space="head_mm")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
