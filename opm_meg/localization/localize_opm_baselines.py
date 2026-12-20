"""Run native and project source localization baselines on common OPM event windows."""

import argparse
import hashlib
import json
from pathlib import Path

import mne
import numpy as np

from opm_meg.data.check_opm_inputs import audit, noise_review_channels
from opm_meg.evaluation.compare_squid_points import write_table
from opm_meg.localization.localize_real import prepare_waveforms
from opm_meg.data.prepare_squid_pairs import HEAD, MRI


def project_maps(wave, info, forward, covariance, xyz, fixed):
    from opm_meg.evaluation.benchmark_sources import flex_setup, sbl
    from opm_meg.localization.champagne_nl import two_stage

    whitener, channels = mne.cov.compute_whitener(covariance, info, rank="full", verbose="ERROR")
    if channels != info["ch_names"]:
        raise ValueError("Whitener and waveform channel order differ")
    lead = whitener @ forward["sol"]["data"]
    if not fixed:
        columns = lead.reshape(len(channels), len(xyz), 3).transpose(1, 0, 2)
        _, _, directions = np.linalg.svd(columns, full_matrices=False)
        dominant = directions[:, 0, :]
        # Fix the arbitrary SVD sign using the largest Cartesian component.
        main_axis = np.argmax(np.abs(dominant), axis=1)
        sign = np.sign(dominant[np.arange(len(xyz)), main_axis])
        lead = np.einsum("ncd,nd->cn", columns, dominant * sign[:, None])
    norms = np.linalg.norm(lead, axis=0)
    if (norms <= 0).any():
        raise ValueError("Project baselines require nonzero lead-field columns")
    lead /= np.median(norms)
    smoothing, levels, dictionary, neighbors, _ = flex_setup(lead, xyz)
    maps = {method: [] for method in ("SBL", "FLEX-AP approx", "Champagne-NL",
                                     "TS-Champagne-NL adaptation")}
    for signal in wave:
        y = whitener @ signal
        # Matched baseline covariance becomes identity after whitening.
        maps["SBL"].append(sbl(lead, y, y @ y.T / y.shape[1], 1.03))
        candidate = np.sum((dictionary.T @ y)**2, axis=1).argmax()
        level, point = divmod(candidate, len(xyz))
        patch = np.zeros(len(xyz))
        patch[point] = 1
        for _ in range(levels[level]):
            patch = smoothing @ patch
        maps["FLEX-AP approx"].append(patch)
        first, second = two_stage(lead, y, neighbors)
        maps["Champagne-NL"].append(first)
        maps["TS-Champagne-NL adaptation"].append(second)
    return maps


def point_row(case, i, event, method, space, xyz, values):
    if not np.isfinite(values).all() or values.max() <= 0:
        raise ValueError(f"Invalid source estimate for {method}, epoch {i}")
    peak = xyz[values.argmax()]
    centroid = np.average(xyz, axis=0, weights=values)
    row = dict(case=case, event=event, epoch_row=i, method=method, coordinate_space=space)
    row.update({f"peak_{axis}_mm": value for axis, value in zip("xyz", peak)})
    row.update({f"centroid_{axis}_mm": value for axis, value in zip("xyz", centroid)})
    return row


def localize(epochs, covariance, forward, case, include_project=False, noise_review=None):
    checks = audit(epochs, covariance, forward)
    fixed = checks["columns_per_source"] == 1
    frame = forward["coord_frame"]
    if frame not in (HEAD, MRI) or any(src["coord_frame"] != frame for src in forward["src"]):
        raise ValueError("Expected source spaces in the forward model's head or MRI frame")
    space = "head_mm" if frame == HEAD else "patient_mri_mm"
    wave, events = prepare_waveforms(epochs)
    if not np.isfinite(wave).all() or not events:
        raise ValueError("Expected nonempty finite OPM event windows")
    excluded = noise_review_channels(noise_review, epochs.ch_names) if noise_review else []
    picks = [i for i, name in enumerate(epochs.ch_names) if name not in excluded]
    if len(picks) < 2:
        raise ValueError("Too few channels remain after noise review")
    info = mne.pick_info(epochs.info, picks)
    wave = wave[:, picks, :]
    checks.update(retained_channels=info["ch_names"], excluded_channels=excluded)
    forward = mne.pick_channels_forward(forward, include=info["ch_names"], ordered=True,
                                        verbose="ERROR")
    covariance = mne.pick_channels_cov(covariance, include=info["ch_names"], ordered=True)
    covariance["data"] = covariance.data.astype(np.float64, copy=False)
    data = mne.EpochsArray(wave, info, tmin=-.2, baseline=None, verbose="ERROR")
    inverse = mne.minimum_norm.make_inverse_operator(
        data.info, forward, covariance, loose=0. if fixed else 1.,
        depth=None if fixed else .8, rank="full", verbose="ERROR")
    estimates = {
        method: mne.minimum_norm.apply_inverse_epochs(
            data, inverse, lambda2=1/9, method=method, return_generator=True, verbose="ERROR")
        for method in ("MNE", "dSPM", "sLORETA", "eLORETA")
    }

    def lcmv():
        for signal in wave:
            data_cov = mne.Covariance(np.cov(signal), data.ch_names, [], [], signal.shape[1]-1)
            filters = mne.beamformer.make_lcmv(
                data.info, forward, data_cov, noise_cov=covariance, rank="full", reg=.05,
                pick_ori=None if fixed else "max-power", reduce_rank=not fixed,
                weight_norm="unit-noise-gain",
                verbose="ERROR")
            evoked = mne.EvokedArray(signal, data.info, tmin=-.2, verbose="ERROR")
            yield mne.beamformer.apply_lcmv(evoked, filters, verbose="ERROR")

    estimates["LCMV"] = lcmv()
    rows, maps, grid = [], {}, None
    for method, stream in estimates.items():
        maps[method] = []
        for i, stc in enumerate(stream):
            xyz = np.concatenate([src["rr"][indices]
                                  for src, indices in zip(forward["src"], stc.vertices)]) * 1000
            if grid is None:
                grid = xyz
            if not np.array_equal(grid, xyz):
                raise ValueError(f"Source grid differs for {method}")
            values = np.abs(stc.data).sum(axis=1)
            rows.append(point_row(case, i, events[i], method, space, xyz, values))
            maps[method].append(values)
        if len(maps[method]) != len(events):
            raise ValueError(f"Incomplete epoch results for {method}")
    if include_project:
        forward_xyz = np.concatenate([src["rr"][src["vertno"]] for src in forward["src"]]) * 1000
        if not np.array_equal(grid, forward_xyz):
            raise ValueError("Forward columns and native estimates must follow the same source grid")
        adapted = project_maps(wave, data.info, forward, covariance, grid, fixed)
        maps.update(adapted)
        for method, values in adapted.items():
            rows.extend(point_row(case, i, events[i], method, space, grid, estimate)
                        for i, estimate in enumerate(values))
    return rows, maps, grid, events, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("epochs", "forward", "covariance", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--case", required=True)
    parser.add_argument("--include-project", action="store_true")
    parser.add_argument("--noise-review", type=Path, help="Omit channels flagged by the baseline noise QC")
    args = parser.parse_args()
    epochs = mne.read_epochs(args.epochs, verbose="ERROR")
    forward = mne.read_forward_solution(args.forward, verbose="ERROR")
    covariance = mne.read_cov(args.covariance, verbose="ERROR")
    rows, maps, xyz, events, checks = localize(
        epochs, covariance, forward, args.case, include_project=args.include_project,
        noise_review=args.noise_review)
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / "opm_points.csv", rows)
    np.savez_compressed(args.output / "source_maps.npz", xyz_mm=xyz, events=events, **maps)
    inputs = {}
    input_names = ["epochs", "forward", "covariance"]
    if args.noise_review:
        input_names.append("noise_review")
    for name in input_names:
        path = getattr(args, name)
        with path.open("rb") as file:
            inputs[name] = dict(path=str(path.resolve()), sha256=hashlib.file_digest(file, "sha256").hexdigest())
    summary = dict(case=args.case, mne_version=mne.__version__, inputs=inputs, checks=checks,
                   event_count=len(events), window_ms=[-200, 300], baseline_samples=20,
                   sample_rate_hz=200, coordinate_space=rows[0]["coordinate_space"],
                   inverse_lambda2=1/9, lcmv_reg=.05, project_methods=args.include_project,
                   lcmv_reduce_rank=checks["columns_per_source"] == 3)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
