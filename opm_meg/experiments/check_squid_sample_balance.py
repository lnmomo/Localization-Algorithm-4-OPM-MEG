"""Check how equal-count subsampling changes patient-level OPM–SQUID comparisons."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def distances(opm, squid, opm_indices, squid_indices):
    cross, within_opm, within_squid = cdist(opm, squid), cdist(opm, opm), cdist(squid, squid)
    values = []
    for left, right in zip(opm_indices, squid_indices, strict=True):
        values.append(max(0., 2*cross[np.ix_(left, right)].mean()
                          - within_opm[np.ix_(left, left)].mean()
                          - within_squid[np.ix_(right, right)].mean()))
    return np.array(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=300)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least two")
    rng = np.random.default_rng(20261216)
    ref = read_table(args.run / "reproduced/squid_dipoles_mri_candidate.csv")
    anchor = {(r["case"], r["conductor"], r["method"]): r for r in
              read_table(args.run / "patient-level-comparison/per_case.csv")}
    cases = sorted({row["case"] for row in ref})
    summary = []
    fig, axes = plt.subplots(2, len(cases), figsize=(13, 8), sharey=True, squeeze=False,
                             layout="constrained")
    for j, case in enumerate(cases):
        squid = coordinates([r for r in ref if r["case"] == case], "candidate_mri_")
        input_folders = ("candidate-overlays-with-simnet", "candidate-envelope-overlays")
        indices = None
        for i, (geometry, folder) in enumerate(zip(("sphere", "cortical_envelope"), input_folders)):
            methods = group_events(read_table(
                args.run / folder / f"{case}_opm_mri_candidate.csv"), case)
            names = sorted(methods)
            events = sorted(methods[names[0]])
            if any(set(events) != methods[name].keys() for name in names):
                raise ValueError(f"{case}: method event inventories differ")
            if indices is None:
                original_events = events
                count = min(len(events), len(squid))
                indices = tuple(np.stack([rng.choice(size, count, replace=False)
                                          for _ in range(args.repeats)])
                                for size in (len(events), len(squid)))
            elif events != original_events:
                raise ValueError(f"{case}: different events under the two geometries")
            draws = np.stack([distances(
                coordinates([methods[name][event] for event in events], "candidate_mri_peak_"),
                squid, *indices) for name in names])
            ranks = rankdata(draws, axis=0, method="min")
            lo, med, hi = np.quantile(draws, [.05, .5, .95], axis=1)
            ax = axes[i, j]
            for k, name in enumerate(names):
                observed = anchor[case, geometry, name]
                if int(observed["opm_events"]) != len(events) or int(observed["squid_fits"]) != len(squid):
                    raise ValueError(f"{case}/{name}: baseline count mismatch")
                full = float(observed["energy_statistic_mm"])
                ax.plot([lo[k], hi[k]], [k, k], c="#82959e")
                ax.scatter(med[k], k, c="#157b85", label="Matched-count median" if k == 0 else None)
                ax.scatter(full, k, marker="x", c="#ad4a35", label="All points" if k == 0 else None)
                summary.append(dict(case=case, geometry=geometry, method=name, opm_points=len(events),
                                    squid_points=len(squid), points_per_device_per_draw=count,
                                    repetitions=args.repeats, full_energy_statistic_mm=full,
                                    sampled_median_mm=med[k], sampled_p05_mm=lo[k], sampled_p95_mm=hi[k],
                                    fraction_draws_first=float(np.mean(ranks[k] == 1))))
            ax.set(title=f"{case} | {geometry.replace('_', ' ')}",
                   yticks=range(len(names)), yticklabels=names)
            ax.grid(axis="x", alpha=.2)
    axes[0, 0].invert_yaxis()
    axes[0, -1].legend(fontsize=7)
    fig.supxlabel("Empirical energy statistic (mm)")
    fig.suptitle("Equal-count resampling | five to ninety-five percent of draws")
    args.output.mkdir(parents=True)
    fig.savefig(args.output / "sample_balance.png", dpi=160)
    plt.close(fig)
    write_csv(args.output / "sample_balance.csv", summary)


if __name__ == "__main__":
    main()
