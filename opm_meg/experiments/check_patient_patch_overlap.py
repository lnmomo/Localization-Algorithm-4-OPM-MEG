"""Audit independent simulation waveforms and overlap with model-development source patches."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.evaluation.plot_candidate_opm_squid import read_table

CASES = ("EPNC-009", "EPNC-012", "EPNC-025")
METRICS = ("peak_mm", "centroid_mm", "dice", "area_error_cm2")


def fingerprint_rows(waves):
    return [hashlib.sha256(row.tobytes()).digest() for row in waves]


def audit_case(run, case):
    asset = run / "origin-simnet-assets-0" / case
    common = run / "origin-common-0" / case
    pool, test = (asset / name for name in ("train.npz", "independent_test.npz"))
    scores = common / "per_sample.csv"
    provenance = common / "provenance.json"
    splits = [run.parent / f"origin-simnet-0-{case}-emd{i}/split.json" for i in (0, 1)]
    inputs = {str(path): digest(path) for path in (pool, test, scores, provenance, *splits)}
    meta = json.loads(provenance.read_text(encoding="utf-8"))
    if inputs[str(test)] != meta["test_sha256"] or inputs[str(splits[0])] != inputs[str(splits[1])]:
        raise ValueError(f"{case}: test or EMD-arm split mismatch")
    split = json.loads(splits[0].read_text(encoding="utf-8"))
    development = np.asarray(split["train"] + split["validation"])
    if (len(development) != 575 or len(split["test"]) != 25
            or sorted([*development, *split["test"]]) != list(range(600))):
        raise ValueError(f"{case}: invalid training-pool split")
    with np.load(pool) as a, np.load(test) as b:
        p, q = a["P"].astype(np.int32), b["P"].astype(np.int32)
        if p.shape[0] != 600 or q.shape[0] != 200 or not p.any(axis=1).all() or not q.any(axis=1).all():
            raise ValueError(f"{case}: invalid mask inventory")
        observed = set(fingerprint_rows(a["X"]))
        test_hashes = fingerprint_rows(b["X"])
    intersection = q @ p.T
    overlap = intersection / (q.sum(axis=1)[:, None] + p.sum(axis=1) - intersection)
    closest = overlap[:, development].max(axis=1)
    pool_overlap = overlap.max(axis=1)
    details = [dict(case=case, sample=i, exact_waveform_match=sha in observed,
                    max_development_jaccard=float(closest[i]), max_pool_jaccard=float(pool_overlap[i]))
               for i, sha in enumerate(test_hashes)]
    records = read_table(scores)
    keyed = {(r["method"], int(r["sample"])): r for r in records}
    methods = list(dict.fromkeys(r["method"] for r in records))
    if len(records) != 2200 or len(methods) != 11 or keyed.keys() != {
            (name, i) for name in methods for i in range(200)}:
        raise ValueError(f"{case}: missing or duplicate benchmark scores")
    groups = {"all": np.ones(len(closest), dtype=bool), "no_exact_pool_patch": pool_overlap < 1,
              "development_overlap_below_half": closest < .5}
    results, ablation = [], []
    for subset, include in groups.items():
        ids = np.flatnonzero(include)
        values = {name: {metric: np.array([float(keyed[name, i][metric]) for i in ids])
                         for metric in METRICS} for name in methods}
        for name, metrics in values.items():
            results.append(dict(case=case, subset=subset, method=name, n=len(ids),
                                **{metric: float(np.median(x)) for metric, x in metrics.items()}))
        ablation.append(dict(case=case, subset=subset, n=len(ids),
                             **{metric: float(np.median(values["SimNet-on"][metric]
                                                       - values["SimNet-off"][metric]))
                                for metric in METRICS}))
    return details, results, ablation, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    details, results, ablation = [], [], []
    inputs = {str(Path(__file__)): digest(Path(__file__))}
    for case in CASES:
        d, r, a, f = audit_case(args.run, case)
        details.extend(d)
        results.extend(r)
        ablation.extend(a)
        inputs.update(f)
    args.output.mkdir(parents=True)
    write_csv(args.output / "test_overlap.csv", details)
    write_csv(args.output / "subset_scores.csv", results)
    write_csv(args.output / "emd_ablation.csv", ablation)
    (args.output / "provenance.json").write_text(json.dumps(inputs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
