"""Compare native and matrix minimum-norm solvers on candidate simulations."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import measure, plt
from opm_meg.models.evaluate_candidate_simnet import digest


def check_case(assets, forward_path, nominal, output):
    case = assets.name
    path = assets / "independent_test.npz"
    provenance = json.loads((nominal / "provenance.json").read_text(encoding="utf-8"))
    if digest(path) != provenance["test_sha256"] or digest(forward_path) != provenance["forward_sha256"]:
        raise ValueError(f"{case}: archived matrix inputs differ")
    with np.load(assets / "assets.npz") as data:
        xyz, share = data["xyz_mm"], data["share_cm2"]
        names = data["channel_names"].tolist()
    with np.load(path) as data:
        waves, masks = data["X"], data["P"].astype(bool)
    waves -= waves[:, :, :20].mean(axis=-1, keepdims=True)
    forward = mne.read_forward_solution(forward_path, verbose="ERROR")
    fixed = mne.convert_forward_solution(forward, surf_ori=True, force_fixed=True,
                                         use_cps=False, verbose="ERROR")
    if names != fixed["sol"]["row_names"] or not np.array_equal(xyz, fixed["source_rr"] * 1000):
        raise ValueError(f"{case}: grid or channel order mismatch")
    info = mne.create_info(names, 200, "mag")
    epochs = mne.EpochsArray(waves, info, tmin=-.2, verbose="ERROR")
    cov = mne.Covariance(np.full(len(names), 1e-24), names, [], [], nfree=1000)
    inverse = mne.minimum_norm.make_inverse_operator(
        info, fixed, cov, depth=None, loose=0., rank="full", use_cps=False, verbose="ERROR")
    results, summary, point_summary, maps = [], [], [], {}
    points = mne.EvokedArray(fixed["sol"]["data"], info, verbose="ERROR")
    with np.load(nominal / "predictions.npz") as archive:
        for method in ("MNE", "dSPM", "sLORETA", "eLORETA"):
            matrix = archive[method]
            with mne.use_log_level("ERROR"):
                estimates = mne.minimum_norm.apply_inverse_epochs(
                    epochs, inverse, lambda2=1/9, method=method, use_cps=False,
                    return_generator=True)
                native = np.stack([np.abs(stc.data).sum(axis=1) for stc in estimates])
                impulse = mne.minimum_norm.apply_inverse(
                    points, inverse, lambda2=1/9, method=method, use_cps=False)
            points_xyz = np.concatenate([src["rr"][idx] for src, idx in
                                         zip(fixed["src"], impulse.vertices)]) * 1000
            if not np.array_equal(points_xyz, xyz) or native.shape != matrix.shape:
                raise ValueError(f"{case}: source order or sample mismatch for {method}")
            point_peaks = np.abs(impulse.data).argmax(axis=0)
            point_dist = np.linalg.norm(xyz[point_peaks] - xyz, axis=1)
            point_summary.append(dict(case=case, method=method, n=len(xyz),
                                      native_exact=int(np.count_nonzero(point_peaks == np.arange(len(xyz)))),
                                      native_median_mm=float(np.median(point_dist))))
            maps[method] = native
            group = []
            for i, (old, new, mask) in enumerate(zip(matrix, native, masks, strict=True)):
                left, right = measure(old, mask, xyz, share), measure(new, mask, xyz, share)
                row = dict(case=case, method=method, sample=i,
                           exact_agreement=bool(old.argmax() == new.argmax()))
                for key in left:
                    row[f"matrix_{key}"], row[f"native_{key}"] = left[key], right[key]
                group.append(row)
            summary.append(dict(case=case, method=method, n=len(group),
                                exact_agreement=sum(row["exact_agreement"] for row in group),
                                **{key: float(np.median([row[key] for row in group]))
                                   for key in group[0] if key.startswith(("matrix_", "native_"))}))
            results.extend(group)
    output.mkdir()
    write_csv(output / "per_sample.csv", results)
    np.savez_compressed(output / "native_predictions.npz", **maps)
    return summary, point_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "forwards", "nominal", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    summary, points = [], []
    for assets in sorted(args.assets.glob("EPNC-*")):
        case = assets.name
        current, impulse = check_case(assets, args.forwards / case / "opm-point-sphere-fwd.fif",
                                      args.nominal / case, args.output / case)
        summary.extend(current)
        points.extend(impulse)
        print(case, [(r["method"], round(r["matrix_peak_mm"], 2), round(r["native_peak_mm"], 2))
                     for r in current], flush=True)
    write_csv(args.output / "per_case.csv", summary)
    write_csv(args.output / "noiseless_point_summary.csv", points)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for i, row in enumerate(summary):
        old, new = row["matrix_peak_mm"], row["native_peak_mm"]
        ax.plot((old, new), (i, i), color="#89969c")
        ax.scatter(old, i, color="#457394", label="Project matrix" if i == 0 else None)
        ax.scatter(new, i, color="#ad4a35", marker="x", label="MNE-Python" if i == 0 else None)
    ax.set(yticks=range(len(summary)), yticklabels=[f"{r['case']} / {r['method']}" for r in summary],
           xlabel="Median simulated peak error (mm)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.25)
    ax.legend()
    fig.savefig(args.output / "native_vs_matrix.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
