"""Export 64-channel OPM baseline covariance for patient inverse solvers."""

import argparse
import hashlib
import json
from pathlib import Path

import mne
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    epochs = mne.read_epochs(args.epochs, verbose="ERROR").pick("mag")
    if len(epochs.ch_names) != 64 or epochs.info["bads"] or epochs.info["projs"]:
        raise ValueError("Expected 64 magnetometer channels without bad channels or projections")
    start, end = -.5, -.205
    if epochs.times[0] > start or epochs.times[-1] < end:
        raise ValueError("Epochs must cover the full -500 to -205 ms window")
    epochs.crop(tmin=start, tmax=end)
    epochs.resample(200, verbose="ERROR")
    baseline = epochs.get_data()
    if not np.isfinite(baseline).all() or baseline.shape[-1] < 2:
        raise ValueError("Expected finite baseline data")
    baseline -= baseline.mean(axis=-1, keepdims=True)
    n_epochs, n_channels, n_times = baseline.shape
    samples = baseline.transpose(1, 0, 2).reshape(n_channels, -1)
    nfree = n_epochs * (n_times - 1)
    empirical = samples @ samples.T / nfree
    shrinkage = .2
    matrix = (1-shrinkage) * empirical + shrinkage * np.diag(empirical.diagonal())
    eigenvalues = np.linalg.eigvalsh(matrix)
    if eigenvalues.min() <= 0:
        raise ValueError("Expected a positive definite covariance after shrinkage")

    # Fit on all but one epoch and inspect whitened power on the held-out epoch.
    held_out_power = []
    if n_epochs > 1:
        for window in baseline:
            holdout = window @ window.T
            other = (empirical*nfree - holdout) / (nfree - (n_times - 1))
            shrunk = (1-shrinkage)*other + shrinkage*np.diag(other.diagonal())
            power = np.trace(np.linalg.solve(shrunk, holdout / (n_times - 1))) / n_channels
            held_out_power.append(float(power))
    sigma = np.sqrt(matrix.diagonal())
    channel_median = np.median(sigma)
    power_ratio = sigma / channel_median
    # Diagnostic only: changing the channel set requires the corresponding forward
    # and a compatible SimNet input, so leave all original channels in the output.
    noise_review_ratio = 10
    channel_noise = [
        dict(index=i, channel=name, noise_sd_ft=float(sigma[i] * 1e15),
             ratio_to_channel_median=float(power_ratio[i]),
             review=bool(power_ratio[i] > noise_review_ratio))
        for i, name in enumerate(epochs.ch_names)
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    covariance = mne.Covariance(matrix, epochs.ch_names, [], [], nfree)
    mne.write_cov(args.output / "opm-baseline-cov.fif", covariance, verbose="ERROR")
    result = dict(epochs=str(args.epochs.resolve()),
                  epochs_sha256=hashlib.sha256(args.epochs.read_bytes()).hexdigest(),
                  channels=n_channels, baseline_window_ms=[-500, -205], sample_rate_hz=200,
                  epoch_count=n_epochs, samples_per_epoch=n_times, nfree=nfree,
                  diagonal_shrinkage=shrinkage, median_noise_sd_ft=float(np.median(sigma)*1e15),
                  condition_number=float(eigenvalues[-1]/eigenvalues[0]),
                  correlation_condition_number=float(np.linalg.cond(matrix / np.outer(sigma, sigma))),
                  channel_noise_review_ratio=noise_review_ratio, channel_noise=channel_noise,
                  held_out_whitened_mean_power_by_epoch=held_out_power)
    (args.output / "noise_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False),
                                                   encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
