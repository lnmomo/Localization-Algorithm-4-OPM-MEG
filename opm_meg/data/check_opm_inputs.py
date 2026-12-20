"""Check channel compatibility before running a patient's classical inverse solvers."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np


def channel_order(target, actual, label):
    if len(set(actual)) != len(actual):
        raise ValueError(f"{label}: duplicate channel names")
    missing = sorted(set(target) - set(actual))
    extra = sorted(set(actual) - set(target))
    if missing or extra:
        raise ValueError(f"{label}: missing channels {missing}; extra channels {extra}")
    index = {name: i for i, name in enumerate(actual)}
    return [index[name] for name in target]


def noise_review_channels(path, names):
    rows = json.loads(path.read_text(encoding="utf-8"))["channel_noise"]
    if [row["channel"] for row in rows] != names:
        raise ValueError(f"{path}: noise review channel order differs")
    return [row["channel"] for row in rows if row["review"]]


def audit(epochs, covariance, forward=None):
    names = epochs.ch_names
    if (len(names) != 64 or len(set(names)) != 64
            or set(epochs.get_channel_types()) != {"mag"} or epochs.info["bads"]):
        raise ValueError("Expected 64 unique good magnetometer channels in the epochs")
    if covariance["bads"] or epochs.info["projs"] or covariance["projs"]:
        raise ValueError("This check expects inputs without bad channels or projectors")
    cov_order = channel_order(names, covariance.ch_names, "covariance")
    matrix = covariance.data
    if matrix.ndim == 1:
        matrix = np.diag(matrix)
    if (matrix.shape != (64, 64) or not np.isfinite(matrix).all()
            or not np.array_equal(matrix, matrix.T)):
        raise ValueError("Expected a finite symmetric 64 × 64 noise covariance")
    if np.linalg.eigvalsh(matrix)[0] <= 0:
        raise ValueError("Expected a positive definite noise covariance")
    report = dict(channels=names, covariance_row_indices=cov_order,
                  covariance_condition_number=float(np.linalg.cond(matrix)),
                  forward_status="missing")
    if forward is not None:
        solution = forward["sol"]
        order = channel_order(names, solution["row_names"], "forward")
        gain = solution["data"]
        n_sources = int(forward["nsource"])
        if (n_sources < 1 or gain.ndim != 2 or gain.shape[0] != 64
                or gain.shape[1] not in (n_sources, 3*n_sources)
                or not np.isfinite(gain).all() or np.any(np.linalg.norm(gain, axis=1) == 0)):
            raise ValueError("Expected a finite 64-channel forward matrix with one or three columns per source")
        report.update(forward_status="channel_and_matrix_checks_passed",
                      forward_row_indices=order, sources=n_sources,
                      columns_per_source=gain.shape[1]//n_sources)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", type=Path)
    parser.add_argument("covariance", type=Path)
    parser.add_argument("--forward", type=Path)
    args = parser.parse_args()
    epochs = mne.read_epochs(args.epochs, verbose="ERROR")
    covariance = mne.read_cov(args.covariance, verbose="ERROR")
    forward = mne.read_forward_solution(args.forward, verbose="ERROR") if args.forward else None
    try:
        report = audit(epochs, covariance, forward)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
