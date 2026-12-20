"""Compare explicitly matched OPM and SQUID points in the same patient MRI space."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_table(path, rows, *, fields=None):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields if fields is not None else list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(pairs, expected, methods):
    distances = defaultdict(dict)
    for row in pairs:
        key = row["case"], row["match"]
        distances[key][row["method"]] = row["opm_to_squid_mm"]
    matches = sorted(expected | distances.keys())
    common = [match for match in matches if set(distances[match]) >= methods]
    coverage = []
    per_case = []
    for case, match in matches:
        for method in sorted(methods):
            found = distances[case, match].get(method)
            coverage.append(dict(case=case, match=match, method=method,
                                 paired=found is not None, opm_to_squid_mm=found))
    for case in sorted({case for case, _ in matches}):
        case_matches = [key for key in matches if key[0] == case]
        for method in sorted(methods):
            values = [distances[key][method] for key in case_matches if method in distances[key]]
            per_case.append(dict(case=case, method=method, expected_matches=len(case_matches),
                                 paired_matches=len(values), missing_matches=len(case_matches)-len(values),
                                 median_mm=np.median(values) if values else None))
    summaries = []
    for method in sorted(methods):
        available = [key for key in matches if method in distances[key]]
        summaries.append(dict(method=method, expected_cases=len({case for case, _ in matches}),
                              available_cases=len({case for case, _ in available}),
                              available_matches=len(available),
                              common_cases=len({case for case, _ in common}),
                              common_matches=len(common),
                              common_median_mm=np.median([distances[key][method] for key in common])
                              if common else None))
    return coverage, per_case, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected-matches", type=Path,
                        help="Optional CSV of case and match IDs, including unavailable pairs")
    parser.add_argument("--method", action="append", help="Expected method, repeat for each method")
    parser.add_argument("--allow-candidate", action="store_true",
                        help="Label results as exploratory when using candidate registration")
    args = parser.parse_args()
    with args.pairs.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        pairs = list(reader)
        fields = reader.fieldnames or []
    required = {"case", "match", "method", "space"}
    required.update(f"{device}_{axis}_mm" for device in ("opm", "squid") for axis in "xyz")
    if not required <= set(fields):
        parser.error("Expected the matched-points CSV header")
    seen = set()
    references = {}
    groups = {}
    for row in pairs:
        if row.get("registration_status") == "candidate" and not args.allow_candidate:
            parser.error("Candidate registration requires --allow-candidate")
        case, match, method = (row[k].strip() for k in ("case", "match", "method"))
        if (not all((case, match, method)) or row["space"] != "patient_mri_mm"
                or (case, match, method) in seen):
            parser.error("Require unique case/match/method and patient_mri_mm coordinates")
        seen.add((case, match, method))
        row.update(case=case, match=match, method=method)
        opm, squid = [np.array([float(row[f"{source}_{axis}_mm"]) for axis in "xyz"])
                      for source in ("opm", "squid")]
        if not np.isfinite([opm, squid]).all():
            parser.error("Coordinates must be finite")
        group = case, match
        if group in references and not np.array_equal(references[group], squid):
            parser.error("All methods in one match must use the same SQUID reference")
        references[group] = squid
        groups.setdefault(group, []).append((method, opm))
        row["opm_to_squid_mm"] = float(np.linalg.norm(opm - squid))

    observed_methods = {row["method"] for row in pairs}
    methods = {name.strip() for name in (args.method or observed_methods)}
    if not pairs and not (args.expected_matches and methods):
        parser.error("For zero confirmed pairs, supply expected matches and at least one method")
    if "" in methods or not observed_methods <= methods:
        parser.error("Expected methods must include every method in the input")
    expected = set()
    if args.expected_matches:
        with args.expected_matches.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                key = row["case"].strip(), row["match"].strip()
                if not all(key) or key in expected:
                    parser.error("Require unique expected case/match IDs")
                expected.add(key)
        if not groups.keys() <= expected:
            parser.error("Expected matches must include every confirmed match in the input")
        if not expected:
            parser.error("Expected matches must list at least one case and event")
    coverage, per_case, summaries = summarize(pairs, expected, methods)
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / "distances.csv", pairs,
                fields=[*fields, "opm_to_squid_mm"] if "opm_to_squid_mm" not in fields else fields)
    write_table(args.output / "coverage.csv", coverage)
    write_table(args.output / "per_case.csv", per_case)
    write_table(args.output / "common_matches.csv", summaries)
    for i, ((case, match), methods) in enumerate(groups.items(), 1):
        squid = references[case, match]
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
        for ax, vertical in zip(axes, (1, 2)):
            ax.scatter(squid[0], squid[vertical], marker="X", s=90, c="black", label="SQUID")
            for method, opm in methods:
                point = ax.scatter(opm[0], opm[vertical], label=method)
                ax.plot([squid[0], opm[0]], [squid[vertical], opm[vertical]],
                        color=point.get_facecolor()[0], alpha=.45)
            ax.set(xlabel="X (mm)", ylabel=f"{'XYZ'[vertical]} (mm)", aspect="equal")
            ax.grid(alpha=.2)
        axes[1].legend(fontsize=8)
        label = " — exploratory geometry" if args.allow_candidate else ""
        fig.suptitle(f"{case} / {match}: patient MRI coordinate projections{label}")
        fig.savefig(args.output / f"match-{i:03d}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
