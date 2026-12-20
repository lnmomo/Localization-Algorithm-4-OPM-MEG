"""Stress-test all methods with each patient's measured OPM noise covariance."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import torch
from scipy.linalg import cholesky, solve_triangular

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_candidate_simnet import classical_maps, plot_gain_changes
from opm_meg.evaluation.benchmark_sources import measure
from opm_meg.data.check_opm_inputs import channel_order
from opm_meg.models.evaluate_candidate_simnet import digest, predict
from opm_meg.localization.localize_real import load_model


def colored_test(waves, masks, timecourses, lead, covariance):
    clean = np.stack([1.0957e-7 * np.outer(lead[:, mask].sum(axis=1), wave)
                      for mask, wave in zip(masks, timecourses, strict=True)])
    noise = waves.astype(float) - clean
    factor = cholesky(covariance, lower=True)
    colored = factor @ noise
    colored *= (np.linalg.norm(noise, axis=(1, 2))
                / np.linalg.norm(colored, axis=(1, 2)))[:, None, None]
    test = (clean + colored).astype(np.float32)
    normalized = factor / np.median(np.sqrt(np.diag(covariance)))
    transform = solve_triangular(normalized, np.eye(len(factor)), lower=True)
    if not np.allclose(transform @ normalized, np.eye(len(factor)), rtol=0, atol=1e-10):
        raise ValueError("Invalid whitening transform")
    return test, transform


def case_benchmark(run, assets, weights, output):
    case = assets.name
    nominal = run / "origin-common-0" / case
    meta = json.loads((nominal / "provenance.json").read_text(encoding="utf-8"))
    paths = dict(test=assets / "independent_test.npz", assets=assets / "assets.npz",
                 forward=run / "origin-fwd-0" / case / "opm-point-sphere-fwd.fif",
                 covariance=run / "opm-input" / case / "noise-qc/opm-baseline-cov.fif",
                 control_predictions=nominal / "predictions.npz",
                 control_provenance=nominal / "provenance.json",
                 simnet_provenance=run / "origin-simnet-results-0" / case / "summary.json")
    hashes = {name: digest(path) for name, path in paths.items()}
    simnet_meta = json.loads(paths["simnet_provenance"].read_text(encoding="utf-8"))
    if (hashes["forward"] != meta["forward_sha256"] or hashes["test"] != meta["test_sha256"]
            or hashes["assets"] != simnet_meta["assets_sha256"]):
        raise ValueError(f"{case}: archived inputs differ")
    with np.load(paths["assets"]) as data, np.load(paths["test"]) as test:
        xyz, share, channels = data["xyz_mm"], data["share_cm2"], data["channel_names"].tolist()
        waves, masks, timecourses = test["X"], test["P"].astype(bool), test["W"]
        snr = test["snr_db"]
    forward = mne.read_forward_solution(paths["forward"], verbose="ERROR")
    fixed = mne.convert_forward_solution(forward, surf_ori=True, force_fixed=True,
                                         use_cps=False, verbose="ERROR")
    if channels != fixed["sol"]["row_names"] or not np.array_equal(xyz, fixed["source_rr"] * 1000):
        raise ValueError(f"{case}: channel order or grid mismatch")
    cov = mne.read_cov(paths["covariance"], verbose="ERROR")
    order = channel_order(channels, cov.ch_names, "noise covariance")
    covariance = cov.data[np.ix_(order, order)].astype(float)
    lead = fixed["sol"]["data"]
    stress, whitener = colored_test(waves, masks, timecourses, lead, covariance)
    stress -= stress[:, :, :20].mean(axis=-1, keepdims=True)
    maps = classical_maps(whitener @ stress, whitener @ lead, xyz)
    unwhitened = classical_maps(stress, lead, xyz)
    for arm, label in enumerate(("off", "on")):
        name = f"SimNet-{label}"
        checkpoint = weights / f"origin-simnet-0-{case}-emd{arm}/best.pt"
        hashes[name] = digest(checkpoint)
        if hashes[name] != meta["checkpoints"][name]:
            raise ValueError(f"{case}/{name}: checkpoint differs")
        maps[name] = predict(load_model(checkpoint), stress)
    rows, summary = [], []
    with np.load(paths["control_predictions"]) as control:
        if set(control.files) != maps.keys():
            raise ValueError(f"{case}: control and stress method inventories differ")
        for method, estimates in maps.items():
            delta, before, after = [], [], []
            for i, (a, b, mask) in enumerate(zip(control[method], estimates, masks, strict=True)):
                x, y = (measure(values, mask, xyz, share) for values in (a, b))
                change = {key: y[key] - x[key] for key in y}
                rows.append(dict(case=case, sample=i, method=method, snr_db=snr[i], **y,
                                 **{f"delta_{key}": value for key, value in change.items()}))
                delta.append(change)
                before.append(x)
                after.append(y)
            summary.append(dict(case=case, method=method, n=len(after),
                                **{f"{prefix}{key}": float(np.median([r[key] for r in data]))
                                   for prefix, data in (("", after), ("nominal_", before),
                                                        ("paired_delta_", delta))
                                   for key in after[0]}))
    output.mkdir()
    write_csv(output / "per_sample.csv", rows)
    np.savez_compressed(output / "predictions.npz", **maps)
    whitening = []
    for method, estimates in unwhitened.items():
        for i, (a, b, mask) in enumerate(zip(estimates, maps[method], masks, strict=True)):
            before, after = (measure(values, mask, xyz, share) for values in (a, b))
            whitening.append(dict(case=case, sample=i, method=method, snr_db=snr[i],
                                  **{f"raw_{key}": value for key, value in before.items()},
                                  **{f"delta_{key}": after[key] - value for key, value in before.items()}))
    write_csv(output / "whitening_per_sample.csv", whitening)
    (output / "provenance.json").write_text(json.dumps(dict(
        inputs=hashes, covariance_condition=float(np.linalg.cond(covariance)),
        whitening="classical methods only; transform waveforms and lead field with normalized inverse Cholesky",
        noise="recolor archived residual by baseline covariance, preserve residual Frobenius norm per sample",
        script_sha256=digest(Path(__file__))), indent=2), encoding="utf-8")
    print(case, len(rows), flush=True)
    return summary, whitening


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "weights", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True)
    result, whitening = [], []
    for assets in sorted((args.run / "origin-simnet-assets-0").glob("EPNC-*")):
        summary, paired = case_benchmark(args.run, assets, args.weights, args.output / assets.name)
        result.extend(summary)
        for item in summary:
            method = item["method"]
            group = [row for row in paired if row["method"] == method]
            if group:
                whitening.append(dict(case=assets.name, method=method, n=len(group),
                                      **{field: float(np.median([row[field] for row in group]))
                                         for field in group[0] if field.startswith(("raw_", "delta_"))}))
    write_csv(args.output / "per_case.csv", result)
    write_csv(args.output / "whitening_per_case.csv", whitening)
    plot_gain_changes(result, args.output, title="Matched simulations with patient OPM covariance",
                      reference_label="IID noise", comparison_label="Patient covariance",
                      figure_name="patient_noise_comparison.png")


if __name__ == "__main__":
    main()
