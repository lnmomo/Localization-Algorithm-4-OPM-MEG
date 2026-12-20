"""Compare all patient-specific candidate methods on the archived simulated test sets."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import torch

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import figures, flex_setup, measure, min_norm, plt, sbl, scores, solve
from opm_meg.localization.champagne_nl import two_stage
from opm_meg.experiments.compare_benchmark_gain import load as load_scores
from opm_meg.models.evaluate_candidate_simnet import digest, predict
from opm_meg.localization.localize_real import load_model


def classical_maps(waves, lead, xyz, historical_eloreta=False):
    g = lead / np.median(np.linalg.norm(lead, axis=0))
    kernels = min_norm(g, historical_eloreta=historical_eloreta)
    smoothing, levels, dictionary, neighbors, _ = flex_setup(g, xyz)
    eye = np.eye(len(g))
    results = {}
    for signal in waves:
        y = signal.astype(float) / 1e-12
        covariance = y @ y.T / y.shape[1]
        maps = {name: scores(kernel @ y) for name, kernel in kernels.items()}
        weights = solve(covariance + .05 * np.trace(covariance) / len(g) * eye, g)
        maps["LCMV"] = scores((weights / np.linalg.norm(weights, axis=0)).T @ y)
        noise_var = np.var(y[:, :20], axis=1, ddof=1).mean() * 1.03
        maps["SBL"] = sbl(g, y, covariance, noise_var)
        level, point = divmod(np.sum((dictionary.T @ y) ** 2, axis=1).argmax(), len(xyz))
        patch = np.zeros(len(xyz))
        patch[point] = 1
        for _ in range(levels[level]):
            patch = smoothing @ patch
        maps["FLEX-AP approx"] = patch
        maps["Champagne-NL"], maps["TS-Champagne-NL adaptation"] = two_stage(g, y, neighbors)
        for name, values in maps.items():
            results.setdefault(name, []).append(values)
    return results


def benchmark(assets, forward_path, weights, output, nominal=None, historical_eloreta=False,
              prefix="candidate-simnet", generation_forward=None):
    case = assets.name
    test = assets / "independent_test.npz"
    provenance = json.loads((assets / "provenance.json").read_text(encoding="utf-8"))
    if provenance["forward_sha256"] != digest(generation_forward or forward_path):
        raise ValueError(f"{case}: forward differs from simulation provenance")
    with np.load(assets / "assets.npz") as data:
        xyz, share = data["xyz_mm"], data["share_cm2"]
        channels = data["channel_names"].tolist()
    with np.load(test) as data:
        waves, masks, snr = data["X"], data["P"].astype(bool), data["snr_db"]
        timecourses = data["W"]
    forward = mne.read_forward_solution(forward_path, verbose="ERROR")
    fixed = mne.convert_forward_solution(forward, surf_ori=True, force_fixed=True,
                                         use_cps=False, verbose="ERROR")
    if channels != fixed["sol"]["row_names"] or not np.array_equal(xyz, fixed["source_rr"] * 1000):
        raise ValueError(f"{case}: channel order or grid differs from simulation assets")
    gains = np.ones(len(channels))
    if nominal is not None:
        gains = np.random.default_rng(20261214).permutation(np.repeat([.9, 1.1], 32))
        # Recreate the exact clean component from each archived mask and timecourse.
        clean = np.stack([1.0957e-7 * np.outer(fixed["sol"]["data"][:, mask].sum(axis=1), wave)
                          for mask, wave in zip(masks, timecourses, strict=True)])
        waves = (waves + clean * (gains[None, :, None] - 1)).astype(np.float32)
    waves -= waves[:, :, :20].mean(axis=-1, keepdims=True)
    maps = classical_maps(waves, fixed["sol"]["data"], xyz, historical_eloreta)
    checkpoints = {}
    for emd, mode in enumerate(("off", "on")):
        method = f"SimNet-{mode}"
        checkpoint = weights / f"{prefix}-{case}-emd{emd}/best.pt"
        maps[method] = predict(load_model(checkpoint), waves)
        checkpoints[method] = digest(checkpoint)
    rows, summary = [], []
    for name, values in maps.items():
        scores_by_sample = [measure(source_map, mask, xyz, share)
                            for source_map, mask in zip(values, masks, strict=True)]
        rows.extend(dict(case=case, sample=i, method=name, snr_db=snr[i], **score)
                    for i, score in enumerate(scores_by_sample))
        summary.append(dict(case=case, method=name, n=len(scores_by_sample),
                            **{key: float(np.median([item[key] for item in scores_by_sample]))
                               for key in scores_by_sample[0]}))
    output.mkdir()
    write_csv(output / "per_sample.csv", rows)
    np.savez_compressed(output / "predictions.npz", **maps)
    figures(output, rows, {name: values[0] for name, values in maps.items()}, xyz, masks[0], 0)
    metadata = dict(case=case, test_sha256=digest(test), checkpoints=checkpoints,
                    forward_sha256=digest(forward_path), simulated_events=len(masks),
                    generation_forward_sha256=provenance["forward_sha256"],
                    status="simulation_on_candidate_patient_geometry",
                    signal_channel_gains=gains.tolist(),
                    historical_eloreta=historical_eloreta,
                    sbl_noise="sample variance from first 20 points, times 1.03")
    if nominal is not None:
        previous = json.loads((nominal / "provenance.json").read_text(encoding="utf-8"))
        keys = ("test_sha256", "checkpoints", "forward_sha256", "simulated_events")
        if any(previous[key] != metadata[key] for key in keys):
            raise ValueError(f"{case}: unpaired nominal inputs")
        if previous.get("historical_eloreta", True) != historical_eloreta:
            raise ValueError(f"{case}: nominal and perturbed eLORETA versions differ")
        if not np.allclose(previous.get("signal_channel_gains", 1), 1):
            raise ValueError(f"{case}: expected an unperturbed nominal run")
        left, right = load_scores(nominal), load_scores(output)
        if left.keys() != right.keys():
            raise ValueError(f"{case}: unpaired result rows")
        metrics = ("peak_mm", "centroid_mm", "dice", "area_error_cm2")
        for row in summary:
            for metric in metrics:
                pairs = [(float(left[key][metric]), float(right[key][metric])) for key in left
                         if key[0] == row["method"]]
                control, stress = np.array(pairs).T
                row[f"nominal_{metric}"] = float(np.median(control))
                row[f"paired_delta_{metric}"] = float(np.median(stress - control))
    (output / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(case, len(masks), len(maps), flush=True)
    return summary


def plot_gain_changes(summary, output, *, title="Paired simulations with fixed ±10% signal-channel gains",
                      reference_label="Nominal", comparison_label="Gain stress",
                      figure_name="gain_peak_comparison.png"):
    cases = list(dict.fromkeys(row["case"] for row in summary))
    methods = [row["method"] for row in summary if row["case"] == cases[0]]
    figure, axes = plt.subplots(1, len(cases), figsize=(12, 5), sharey=True, squeeze=False,
                                layout="constrained")
    for ax, case in zip(axes.flat, cases):
        rows = {row["method"]: row for row in summary if row["case"] == case}
        for i, method in enumerate(methods):
            row = rows[method]
            before, after = row["nominal_peak_mm"], row["peak_mm"]
            ax.plot([before, after], [i, i], color="#919aa1", zorder=1)
            ax.scatter(before, i, color="#457394", label=reference_label if i == 0 else None)
            ax.scatter(after, i, marker="x", color="#ad4a35", label=comparison_label if i == 0 else None)
        ax.set(title=case, yticks=range(len(methods)), yticklabels=methods)
        ax.grid(axis="x", alpha=.23)
    axes[0, 0].invert_yaxis()
    axes[0, -1].legend(loc="lower right")
    figure.supxlabel("Median peak error (mm)")
    figure.suptitle(title)
    figure.savefig(output / figure_name, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "forwards", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--gain-stress-against", type=Path,
                        help="Apply fixed ±10%% gain errors and pair with this nominal run")
    parser.add_argument("--historical-eloreta", action="store_true")
    parser.add_argument("--conductor", choices=("sphere", "envelope-bem"), default="sphere")
    parser.add_argument("--prefix", default="candidate-simnet", help="Training run name prefix")
    parser.add_argument("--generation-forwards", type=Path,
                        help="Verify a separate set of forwards used to generate the test waveforms")
    args = parser.parse_args()
    if args.generation_forwards and args.gain_stress_against:
        parser.error("Run the forward mismatch and gain stress experiments separately")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True)
    summary = []
    for assets in sorted(args.assets.glob("EPNC-*")):
        forward = args.forwards / assets.name / f"opm-point-{args.conductor}-fwd.fif"
        generation = (args.generation_forwards / assets.name / forward.name
                      if args.generation_forwards else None)
        nominal = args.gain_stress_against / assets.name if args.gain_stress_against else None
        summary.extend(benchmark(assets, forward, args.weights, args.output / assets.name,
                                 nominal, args.historical_eloreta, args.prefix, generation))
    write_csv(args.output / "per_case.csv", summary)
    if args.gain_stress_against:
        plot_gain_changes(summary, args.output)


if __name__ == "__main__":
    main()
