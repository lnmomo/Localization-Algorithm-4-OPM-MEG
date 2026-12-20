"""Measure within-event movement after changing only the OPM conductor model."""

import argparse
import json
from pathlib import Path

import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def compare(before, after, simnet=False, *, channel_subset=False):
    metadata = [json.loads((path / "summary.json").read_text(encoding="utf-8"))
                for path in (before, after)]
    if simnet:
        if metadata[0]["epochs_sha256"] != metadata[1]["epochs_sha256"]:
            raise ValueError(f"{before.name}: SimNet epoch inputs differ")
        map_file = "opm_source_maps.npz"
    else:
        for key in ("epochs", "covariance"):
            if metadata[0]["inputs"][key]["sha256"] != metadata[1]["inputs"][key]["sha256"]:
                raise ValueError(f"{before.name}: input mismatch for {key}")
        same_forward = (metadata[0]["inputs"]["forward"]["sha256"]
                        == metadata[1]["inputs"]["forward"]["sha256"])
        if same_forward != channel_subset:
            raise ValueError(f"{before.name}: forward fingerprint does not match the comparison")
        if channel_subset:
            original, candidate = [record["checks"] for record in metadata]
            excluded = candidate["excluded_channels"]
            retained = [name for name in original["channels"] if name not in excluded]
            if ("noise_review" not in metadata[1]["inputs"]
                    or original.get("excluded_channels") or original["channels"] != candidate["channels"]
                    or retained != candidate["retained_channels"]):
                raise ValueError(f"{before.name}: inconsistent reviewed channel selection")
        map_file = "source_maps.npz"
    with np.load(before / map_file) as left, np.load(after / map_file) as right:
        for field in ("xyz_mm", "events"):
            if not np.array_equal(left[field], right[field]):
                raise ValueError(f"{before.name}: source grid or event order changed")
    records = []
    for path in (before, after):
        rows = read_table(path / "opm_points.csv")
        keyed = {(r["case"], r["event"], r["method"]): r for r in rows}
        if len(rows) != len(keyed) or {r["coordinate_space"] for r in rows} != {"head_mm"}:
            raise ValueError(f"{path}: expected unique points in head mm")
        records.append(keyed)
    old, new = records
    if old.keys() != new.keys():
        raise ValueError(f"{before.name}: event/method pairing mismatch")
    output = []
    for (case, event, method), data in old.items():
        row = dict(case=case, event=event, method=method)
        for point in ("peak", "centroid"):
            keys = [f"{point}_{axis}_mm" for axis in "xyz"]
            offset = [float(data[key]) - float(new[case, event, method][key]) for key in keys]
            row[f"{point}_shift_mm"] = float(np.linalg.norm(offset))
        output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sphere", "envelope", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--simnet", action="store_true", help="Read paired SimNet inference outputs")
    parser.add_argument("--channel-subset", action="store_true", help="Compare baseline noise review exclusions")
    parser.add_argument("--title", help="Override the plot title for other forward-model comparisons")
    args = parser.parse_args()
    if args.simnet and args.channel_subset:
        parser.error("Channel subsets are supported for the classical baselines")
    rows, summary = [], []
    for directory in sorted(args.envelope.glob("EPNC-*")):
        case_rows = compare(args.sphere / directory.name, directory, args.simnet,
                            channel_subset=args.channel_subset)
        rows.extend(case_rows)
        for method in dict.fromkeys(row["method"] for row in case_rows):
            group = [row for row in case_rows if row["method"] == method]
            peaks = np.array([row["peak_shift_mm"] for row in group])
            summary.append(dict(case=directory.name, method=method, n=len(group),
                                median_peak_shift_mm=float(np.median(peaks)),
                                p90_peak_shift_mm=float(np.quantile(peaks, .9)),
                                unchanged_peak_count=int(np.count_nonzero(peaks == 0)),
                                median_centroid_shift_mm=float(np.median(
                                    [row["centroid_shift_mm"] for row in group]))))
    args.output.mkdir(parents=True)
    write_csv(args.output / "per_event.csv", rows)
    write_csv(args.output / "per_case.csv", summary)
    cases = list(dict.fromkeys(row["case"] for row in rows))
    figure, axes = plt.subplots(1, len(cases), figsize=(12, 5), squeeze=False, sharex=True,
                                sharey=True, layout="constrained")
    for ax, case in zip(axes.flat, cases):
        items = [row for row in summary if row["case"] == case]
        lower = [row["median_peak_shift_mm"] for row in items]
        upper = [row["p90_peak_shift_mm"] for row in items]
        x = range(len(items))
        ax.hlines(x, lower, upper, color="#8b9ea6")
        ax.scatter(lower, x, c="#147c85", label="Median")
        ax.scatter(upper, x, marker="|", c="#ad4a35", label="90th percentile")
        ax.set(title=case, yticks=x, yticklabels=[row["method"] for row in items])
        ax.grid(axis="x", alpha=.22)
    axes[0, 0].invert_yaxis()
    axes[0, -1].legend()
    figure.supxlabel("Within-event peak movement (mm)")
    title = ("SimNet trained under two candidate conductors" if args.simnet else
             "Same OPM waveforms and cortical vertices, two candidate conductors")
    figure.suptitle(args.title or title)
    figure.savefig(args.output / "peak_shifts.png", dpi=155)
    plt.close(figure)


if __name__ == "__main__":
    main()
