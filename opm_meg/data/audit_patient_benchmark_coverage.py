"""Trace the processed OPM events and SQUID fits included in the case-level tables."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def index(rows, field):
    values = {int(row[field]): row for row in rows}
    if len(values) != len(rows):
        raise ValueError(f"Duplicate {field}")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archive = args.run
    delivery = args.delivery
    hashes = {}

    def source(path):
        hashes[str(path)] = digest(path)
        return path

    summary = json.loads(source(archive / "reproduced/summary.json").read_text(encoding="utf-8"))
    markers = read_table(source(archive / "reproduced/squid_markers.csv"))
    dipoles = read_table(source(archive / "reproduced/squid_dipoles.csv"))
    scores = read_table(source(delivery / "squid_peak_agreement.csv"))
    coverage = []
    for case_info in summary:
        case = case_info["case"]
        annotation = np.loadtxt(source(Path(case_info["opm_event_file"])), ndmin=1)
        ledger = index(read_table(source(archive / "opm-input" / case / "events.csv")), "label_row")
        if sorted(ledger) != list(range(len(annotation))) or not np.allclose(
                [float(ledger[i]["recorded_seconds"]) for i in range(len(annotation))],
                annotation, atol=1e-9, rtol=0):
            raise ValueError(f"{case}: OPM label times differ")
        included = {(r["event"], r["epoch_row"]) for r in ledger.values() if r["status"] == "kept"}
        points = read_table(source(delivery / case / f"{case}_opm_mri_candidate.csv"))
        methods = {r["method"] for r in points}
        if any(r["case"] != case for r in points) or len(methods) != 11:
            raise ValueError(f"{case}: missing methods or mismatched case")
        for method in methods:
            group = [r for r in points if r["method"] == method]
            if len(group) != len(included) or {(r["event"], r["epoch_row"]) for r in group} != included:
                raise ValueError(f"{case}/{method}: OPM event coverage differs")
        sq = index([r for r in dipoles if r["case"] == case], "bdip_row")
        included_sq = index(read_table(source(delivery / case / "squid_reference_mri.csv")), "bdip_row")
        if sq.keys() != included_sq.keys() or any(any(r[k] != included_sq[i][k] for k in r)
                                                  for i, r in sq.items()):
            raise ValueError(f"{case}: SQUID reference rows differ")
        sq_markers = [r for r in markers if r["case"] == case]
        linked = [int(r["tentative_bdip_row"]) for r in sq_markers if r["tentative_bdip_row"]]
        if (len(sq_markers), len(sq), len(linked)) != tuple(case_info[k] for k in
                ("evl_events", "bdip_dipoles", "candidate_evl_bdip_links")) or (
                len(linked) != len(set(linked)) or not set(linked) <= sq.keys()):
            raise ValueError(f"{case}: invalid within-SQUID marker-to-fit linkage")
        comparisons = [r for r in scores if r["case"] == case]
        if (len(comparisons) != len(methods) or {r["method"] for r in comparisons} != methods
                or any((int(r["opm_points"]), int(r["squid_points"])) != (len(included), len(sq))
                       for r in comparisons)):
            raise ValueError(f"{case}: results do not cover the verified cohorts")
        noise = Counter(r["noise_status"] for r in ledger.values())
        coverage.append(dict(case=case, raw_opm_annotations=len(annotation),
                             opm_events_in_each_method=len(included),
                             opm_excluded_from_localization=len(ledger)-len(included),
                             opm_baseline_windows_kept=noise["kept"],
                             opm_baseline_windows_excluded=len(included)-noise["kept"],
                             squid_evl_markers=len(sq_markers), squid_bdip_fits_in_main_table=len(sq),
                             squid_evl_to_bdip_tentative_links=len(linked),
                             squid_fits_without_tentative_evl_link=len(sq)-len(linked),
                             cross_device_matching_level="case", cross_device_event_pairs=0))
    args.output.mkdir(parents=True)
    write_csv(args.output / "coverage.csv", coverage)
    (args.output / "provenance.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
