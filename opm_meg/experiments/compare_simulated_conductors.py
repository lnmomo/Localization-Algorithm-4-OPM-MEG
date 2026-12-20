"""Compare accuracy on the same simulated sources under two candidate conductors."""

import argparse
import json
from pathlib import Path

import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_candidate_simnet import plot_gain_changes
from opm_meg.experiments.compare_benchmark_gain import load
from opm_meg.models.evaluate_candidate_simnet import digest


def compare(case, before, after, assets_before, assets_after):
    tests = [assets / case / "independent_test.npz" for assets in (assets_before, assets_after)]
    results = [root / case for root in (before, after)]
    for test, result in zip(tests, results, strict=True):
        provenance = json.loads((result / "provenance.json").read_text(encoding="utf-8"))
        if digest(test) != provenance["test_sha256"]:
            raise ValueError(f"{case}: results do not match the requested simulated waveforms")
    with np.load(tests[0]) as left, np.load(tests[1]) as right:
        if set(left.files) != set(right.files) or any(
                not np.array_equal(left[key], right[key]) for key in left.files if key != "X"):
            raise ValueError(f"{case}: source truth differs between conductors")
        if np.array_equal(left["X"], right["X"]):
            raise ValueError(f"{case}: expected different waveforms")
    left, right = map(load, results)
    if left.keys() != right.keys():
        raise ValueError(f"{case}: method or sample coverage differs")
    rows = []
    for method in dict.fromkeys(key[0] for key in left):
        keys = [key for key in left if key[0] == method]
        row = dict(case=case, method=method, n=len(keys))
        for metric in ("peak_mm", "centroid_mm", "area_error_cm2", "dice"):
            spherical = np.array([float(left[key][metric]) for key in keys])
            envelope = np.array([float(right[key][metric]) for key in keys])
            row.update({f"nominal_{metric}": float(np.median(spherical)),
                        metric: float(np.median(envelope)),
                        f"paired_delta_{metric}": float(np.median(envelope - spherical))})
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sphere", "envelope", "sphere_assets", "envelope_assets", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cases = sorted(path.name for path in args.envelope.glob("EPNC-*"))
    if not cases or cases != sorted(path.name for path in args.sphere.glob("EPNC-*")):
        parser.error("Expected matching case inventories")
    rows = []
    for case in cases:
        rows.extend(compare(case, args.sphere, args.envelope, args.sphere_assets,
                            args.envelope_assets))
    args.output.mkdir(parents=True)
    write_csv(args.output / "conductor_comparison.csv", rows)
    plot_gain_changes(rows, args.output, title="Matched simulations on two candidate head models",
                      reference_label="Sphere", comparison_label="Cortical envelope",
                      figure_name="conductor_comparison.png")


if __name__ == "__main__":
    main()
