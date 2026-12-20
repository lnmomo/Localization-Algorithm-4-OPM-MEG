"""Summarize case-wise ranking stability across candidate geometries."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def recalculated_geometry(run):
    origin = run / "origin-agreement-all/per_case.csv"
    lpa = run / "opm-lpa-forward-report-all/per_case.csv"
    rows = []
    nominal = {}
    for row in read_table(origin):
        offset = int(row["offset_local_z_mm"])
        if offset == 0:
            nominal[row["case"], row["method"]] = row
        rows.append(dict(row, geometry=f"{offset:+d} mm", stage="Sensor origin"))
    for row in read_table(lpa):
        baseline = nominal[row["case"], row["method"]]
        if (any(baseline[k] != row[k] for k in ("opm_points", "squid_points"))
                or not np.isclose(float(baseline["wasserstein_mm"]),
                                  float(row["nominal_wasserstein_mm"]), atol=1e-7, rtol=0)):
            raise ValueError("Registration and sensor-origin analyses disagree on the control")
        rows.append(dict(row, geometry="0 mm", stage="Higher LPA weight",
                         wasserstein_mm=row["new_forward_wasserstein_mm"]))
    conditions = [(f"{offset:+d} mm", "Sensor origin") for offset in (-6, 0, 6)]
    conditions.append(("0 mm", "Higher LPA weight"))
    if len(rows) != 132:
        raise ValueError("Expected three cases, eleven methods and four conditions")
    return rows, conditions, {str(path): digest(path) for path in (origin, lpa, Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recalculated-forwards", action="store_true",
                        help="Read sensor-origin and left preauricular perturbations from a run directory")
    args = parser.parse_args()
    if args.recalculated_forwards:
        rows, conditions, inputs = recalculated_geometry(args.input)
    else:
        rows = read_table(args.input)
        conditions = [(geometry, stage) for geometry in ("sphere", "envelope")
                      for stage in ("fiducials", "icp")]
        inputs = {str(args.input): digest(args.input)}
    cases = sorted({r["case"] for r in rows})
    methods = list(dict.fromkeys(r["method"] for r in rows))
    by_key = {(r["case"], r["geometry"], r["stage"], r["method"]): r for r in rows}
    if len(by_key) != len(rows) or len(rows) != len(cases)*len(methods)*len(conditions):
        raise ValueError("Expected a complete and unique case/geometry/stage/method table")
    args.output.mkdir(parents=True)
    records, condition_ranks = [], []
    fig, axes = plt.subplots(1, len(cases), figsize=(13, 5), squeeze=False, sharey=True,
                             layout="constrained")
    for case, ax in zip(cases, axes.flat, strict=True):
        matrix = np.array([[float(by_key[case, geometry, stage, method]["wasserstein_mm"])
                            for geometry, stage in conditions] for method in methods])
        ranks = rankdata(matrix, axis=0, method="min")
        for method, distance, rank in zip(methods, matrix, ranks, strict=True):
            records.append(dict(case=case, method=method, candidate_conditions=len(conditions),
                                best_rank=int(rank.min()), worst_rank=int(rank.max()),
                                top_three_count=int(np.count_nonzero(rank <= 3)),
                                min_distance_mm=float(distance.min()), max_distance_mm=float(distance.max()),
                                distance_range_mm=float(np.ptp(distance))))
            for (geometry, stage), value, order in zip(conditions, distance, rank, strict=True):
                condition_ranks.append(dict(case=case, method=method, geometry=geometry, stage=stage,
                                            rank=int(order), wasserstein_mm=float(value)))
        im = ax.imshow(ranks, vmin=1, vmax=len(methods), cmap="viridis_r", aspect="auto")
        for i, j in np.ndindex(ranks.shape):
            ax.text(j, i, str(int(ranks[i, j])), ha="center", va="center",
                    color="white" if ranks[i, j] > len(methods) / 2 else "#162a37", fontsize=8)
        ax.set(title=case, yticks=range(len(methods)), yticklabels=methods,
               xticks=range(len(conditions)),
               xticklabels=[f"{g}\n{s}" for g, s in conditions])
    fig.colorbar(im, ax=axes, label="Rank by Wasserstein distance")
    fig.suptitle("OPM peak agreement with SQUID across four candidate geometry conditions")
    fig.savefig(args.output / "rank_stability.png", dpi=160)
    plt.close(fig)
    write_csv(args.output / "per_case_method.csv", records)
    write_csv(args.output / "per_condition.csv", condition_ranks)
    (args.output / "provenance.json").write_text(json.dumps(inputs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
