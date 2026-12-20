"""Compare patient agreement after replacing registration in the forward model."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from mne.transforms import apply_trans

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.compare_squid_reference import compare
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.data.prepare_squid_pairs import head_to_mri
from opm_meg.experiments.report_origin_benchmark import inventory


def case_results(run, case, reference, previous, archive, files, include_simnet):
    coreg = run / "coreg-python-batch" / case
    base = coreg / "opm/opm-candidate-trans.fif"
    alternate = run / "opm-lpa-sensitivity-v2" / case / "lpa-10-trans.fif"
    squid_path = coreg / "squid/opm-candidate-trans.fif"
    files.update((base, alternate, squid_path))
    trans = [head_to_mri(path) for path in (base, alternate, squid_path)]
    ref = apply_trans(trans[2], coordinates(reference, "") / 1000) * 1000
    forward_paths = [run / folder / case / "opm-point-sphere-fwd.fif"
                     for folder in ("origin-fwd-0", "opm-lpa-forward")]
    files.update(forward_paths)
    forwards = [mne.read_forward_solution(path, verbose="ERROR") for path in forward_paths]
    original, new = forwards
    if (original["sol"]["row_names"] != new["sol"]["row_names"]
            or any(not np.array_equal(a["vertno"], b["vertno"])
                   for a, b in zip(original["src"], new["src"], strict=True))):
        raise ValueError(f"{case}: forward vertices or channel order changed")
    if any(not np.allclose(mne.transforms.invert_transform(fwd["mri_head_t"])["trans"],
                           transform["trans"], rtol=0, atol=1e-7)
           for fwd, transform in zip(forwards, trans[:2], strict=True)):
        raise ValueError(f"{case}: embedded forward registration differs")
    gains = [fwd["sol"]["data"] for fwd in forwards]
    # Transform the original basis from original head axes to the new head axes.
    rotation = trans[1]["trans"][:3, :3].T @ trans[0]["trans"][:3, :3]
    before = gains[0].reshape(len(gains[0]), -1, 3) @ rotation.T
    after = gains[1].reshape(before.shape)
    relative = float(np.linalg.norm(after-before) / np.linalg.norm(before))
    dirs = [run / folder / case for folder in ("origin-baselines-0", "opm-lpa-baselines")]
    groups, metadata = [], []
    for folder, forward_path in zip(dirs, forward_paths, strict=True):
        summary = folder / "summary.json"
        points = folder / "opm_points.csv"
        files.update((summary, points))
        record = json.loads(summary.read_text(encoding="utf-8"))
        if record["inputs"]["forward"]["sha256"] != digest(forward_path):
            raise ValueError(f"{folder}: forward provenance differs")
        metadata.append(record)
        groups.append(group_events(read_table(points), case))
    for key, path in (("epochs", run / "opm-input" / case / "opm-spike-epo.fif"),
                      ("covariance", run / "opm-input" / case / "noise-qc/opm-baseline-cov.fif")):
        files.add(path)
        if {record["inputs"][key]["sha256"] for record in metadata} != {digest(path)}:
            raise ValueError(f"{case}: {key} fingerprint differs")
    if len(groups[0]) != 9 or groups[0].keys() != groups[1].keys():
        raise ValueError(f"{case}: expected nine matched inverse solvers")
    if include_simnet:
        extend_simnet(run, case, forward_paths, groups, files)
    scores, shifts = [], []
    for method, events in groups[0].items():
        keys = sorted(events)
        if events.keys() != groups[1][method].keys():
            raise ValueError(f"{case}/{method}: event inventory differs")
        xyz = [coordinates([group[method][event] for event in keys], "peak_") / 1000 for group in groups]
        clouds = [apply_trans(transform, points) * 1000
                  for transform, points in ((trans[0], xyz[0]), (trans[1], xyz[0]), (trans[1], xyz[1]))]
        key = dict(case=case, method=method, opm_points=len(keys))
        distances = [compare(cloud, np.ones(len(cloud)), ref)["wasserstein_mm"] for cloud in clouds]
        if not np.allclose(distances[:2], [float(archive[case, 0, method]["wasserstein_mm"]),
                                          float(previous[case, 10, method]["wasserstein_mm"])],
                           atol=1e-4, rtol=0):
            raise ValueError(f"{case}/{method}: fixed-solution control differs from archive")
        delta = np.linalg.norm(clouds[2] - clouds[0], axis=1)
        scores.append(dict(key, squid_points=len(ref), nominal_wasserstein_mm=distances[0],
                           transform_only_wasserstein_mm=distances[1], new_forward_wasserstein_mm=distances[2],
                           new_forward_delta_mm=distances[2]-distances[0],
                           median_peak_shift_mm=float(np.median(delta)),
                           p90_peak_shift_mm=float(np.quantile(delta, .9))))
        shifts.extend(dict(case=case, method=method, event=event, peak_shift_mm=float(shift))
                      for event, shift in zip(keys, delta, strict=True))
    return scores, shifts, dict(case=case, matched_vertices=before.shape[1],
                                relative_forward_change_in_common_orientation=relative)


def extend_simnet(run, case, forwards, groups, files):
    configs = (
        ("origin-simnet-assets-0", "origin-simnet-results-0", "origin-common-0", "origin-simnet-0"),
        ("opm-lpa-simnet-assets", "opm-lpa-simnet-results", "opm-lpa-common", "lpa10-simnet"),
    )
    baseline_splits = None
    for (assets, exported, common, prefix), forward, group in zip(configs, forwards, groups, strict=True):
        test = run / assets / case / "independent_test.npz"
        provenance = run / common / case / "provenance.json"
        sim_meta = json.loads(provenance.read_text(encoding="utf-8"))
        if (sim_meta["test_sha256"] != digest(test) or sim_meta["forward_sha256"] != digest(forward)
                or sim_meta["simulated_events"] != 200):
            raise ValueError(f"{case}/{prefix}: simulation provenance differs")
        output = run / exported / case
        epoch = run / "opm-input" / case / "opm-spike-epo.fif"
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        if summary["test_sha256"] != sim_meta["test_sha256"] or summary["epochs_sha256"] != digest(epoch):
            raise ValueError(f"{case}/{prefix}: real or simulated data differs")
        splits = []
        for i, mode in enumerate(("off", "on")):
            weight_dir = run.parent / f"{prefix}-{case}-emd{i}"
            checkpoint, split = weight_dir / "best.pt", weight_dir / "split.json"
            files.update((checkpoint, split))
            splits.append(digest(split))
            sha = digest(checkpoint)
            if (sha != sim_meta["checkpoints"][f"SimNet-{mode}"]
                    or sha != summary["methods"][f"SimNet EMD-{mode}"]["checkpoint_sha256"]):
                raise ValueError(f"{case}/{prefix}: simulation and real weights differ")
        if baseline_splits is None:
            baseline_splits = splits
        if len(set(splits + baseline_splits)) != 1:
            raise ValueError(f"{case}: training split differs")
        points = output / "opm_points.csv"
        methods = group_events(read_table(points), case)
        if (methods.keys() != {"SimNet EMD-on", "SimNet EMD-off"}
                or any(events.keys() != group["MNE"].keys() for events in methods.values())):
            raise ValueError(f"{case}/{prefix}: SimNet event inventory differs")
        group.update(methods)
        files.update((test, provenance, points, output / "summary.json"))
    # A rigid registration changes head-space coordinates while retaining the simulated labels.
    for dataset in ("train.npz", "independent_test.npz"):
        paths = [run / config[0] / case / dataset for config in configs]
        files.update(paths)
        with np.load(paths[0]) as a, np.load(paths[1]) as b:
            for field in ("P", "W", "latency_s", "snr_db"):
                if not np.array_equal(a[field], b[field]):
                    raise ValueError(f"{case}: unpaired {field} in {dataset}")


def simulation_simnet(run, case, files):
    metrics = ("peak_mm", "centroid_mm", "dice", "area_error_cm2")
    output = []
    for label, folder, separate in (
        ("nominal", "origin-common-0", "origin-simnet-results-0"),
        ("lpa10", "opm-lpa-common", "opm-lpa-simnet-results"),
    ):
        common_path = run / folder / case / "per_sample.csv"
        simnet_path = run / separate / case / "independent_simulation.csv"
        files.update((common_path, simnet_path))
        all_rows = read_table(common_path)
        methods = {row["method"] for row in all_rows}
        if len(all_rows) != 2200 or len(methods) != 11 or len(
                {(row["method"], row["sample"]) for row in all_rows}) != 2200:
            raise ValueError(f"{case}/{label}: incomplete benchmark inventory")
        rows = {(row["method"], int(row["sample"])): row for row in all_rows}
        separate_rows = read_table(simnet_path)
        check = {(row["method"], int(row["sample"])): row for row in separate_rows}
        if len(separate_rows) != 400 or len(check) != 400:
            raise ValueError(f"{case}/{label}: incomplete independent SimNet inventory")
        for metric in metrics:
            values = []
            for mode in ("off", "on"):
                score = np.array([float(rows[f"SimNet-{mode}", i][metric]) for i in range(200)])
                independent = [float(check[f"SimNet EMD-{mode}", i][metric]) for i in range(200)]
                if not np.array_equal(score, independent):
                    raise ValueError(f"{case}/{label}: independent SimNet {metric} differs")
                values.append(score)
            off, on = values
            output.append(dict(case=case, geometry=label, metric=metric, samples=len(off),
                               off_median=float(np.median(off)), on_median=float(np.median(on)),
                               paired_median_delta=float(np.median(on-off))))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-simnet", action="store_true")
    args = parser.parse_args()
    reference = args.run / "reproduced/squid_dipoles.csv"
    previous = args.run / "opm-lpa-sensitivity-v2/squid_agreement.csv"
    anchor = args.run / "origin-agreement-all/per_case.csv"
    files = {reference, previous, anchor, Path(__file__)}
    archive = inventory(anchor, "offset_local_z_mm", {})
    sensitivity = {(row["case"], int(float(row["lpa_weight"])), row["method"]): row
                   for row in read_table(previous)}
    refs = read_table(reference)
    cases = sorted({row["case"] for row in refs})
    results, paired, forwards = [], [], []
    for case in cases:
        scores, shifts, forward = case_results(args.run, case, [r for r in refs if r["case"] == case],
                                               sensitivity, archive, files, args.include_simnet)
        results.extend(scores)
        paired.extend(shifts)
        forwards.append(forward)
    args.output.mkdir(parents=True)
    write_csv(args.output / "per_case.csv", results)
    write_csv(args.output / "per_event.csv", paired)
    write_csv(args.output / "forward_change.csv", forwards)
    if args.include_simnet:
        simulation = [row for case in cases for row in simulation_simnet(args.run, case, files)]
        write_csv(args.output / "simnet_simulation.csv", simulation)
    fig, axes = plt.subplots(1, len(cases), figsize=(13, 4.6), layout="constrained", sharex=True, sharey=True)
    for ax, case in zip(axes, cases, strict=True):
        items = [r for r in results if r["case"] == case]
        for i, row in enumerate(items):
            values = [row[field] - row["nominal_wasserstein_mm"] for field in
                      ("transform_only_wasserstein_mm", "new_forward_wasserstein_mm")]
            ax.plot(values, [i, i], color="#96a2a9")
            ax.scatter(values[0], i, color="#236d77", label="Transform only" if i == 0 else None)
            ax.scatter(values[1], i, color="#af543a", marker="x", label="Recomputed forward" if i == 0 else None)
        ax.axvline(0, color="#9d9d9d", lw=.7)
        ax.set(title=case, yticks=range(len(items)), yticklabels=[r["method"] for r in items])
    axes[0].invert_yaxis()
    axes[-1].legend(fontsize=8)
    fig.supxlabel("Change in distance to SQUID (mm)")
    fig.suptitle("OPM sensitivity to a higher left preauricular landmark weight")
    fig.savefig(args.output / "forward_agreement.png", dpi=155)
    plt.close(fig)
    (args.output / "provenance.json").write_text(json.dumps(
        {str(path): digest(path) for path in sorted(files)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
