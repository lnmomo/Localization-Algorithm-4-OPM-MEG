"""Check real ECD origin sensitivity and add it to the patient-level score table."""

import argparse
import json
from pathlib import Path

import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run, output = args.run, args.output
    nominal = run / "opm-ecd-grid"
    table = read_table(run / "origin-agreement-all/per_case.csv")
    base_rows = {(r["case"], r["offset_local_z_mm"], r["method"]): r for r in table}
    details = []
    for offset in (-6, 0, 6):
        path = run / f"opm-ecd-origin-{offset}" if offset else nominal
        for row in read_table(path / "per_case.csv"):
            case = row["case"]
            before, after = [p / case for p in (nominal, path)]
            a, b = [json.loads((p / "provenance.json").read_text(encoding="utf-8"))
                    for p in (before, after)]
            fields = ("epochs", "covariance", "opm_transform", "squid_transform")
            if (any(a["inputs"][k] != b["inputs"][k] for k in fields)
                    or a["fit_time_ms"] != 0 or b["fit_time_ms"] != 0):
                raise ValueError(f"{case}/{offset}: unexpected fit input differences")
            left, right = [read_table(p / "opm_points.csv") for p in (before, after)]
            if [r["event"] for r in left] != [r["event"] for r in right] or len(right) != int(row["opm_events"]):
                raise ValueError(f"{case}/{offset}: event inventory differs")
            move = np.linalg.norm(coordinates(left, "peak_") - coordinates(right, "peak_"), axis=1)
            candidates = [r for (patient, shift, _), r in base_rows.items()
                          if patient == case and int(shift) == offset]
            if len(candidates) != 11 or any(int(r["opm_points"]) != len(right)
                    or r["squid_points"] != row["squid_points"] for r in candidates):
                raise ValueError(f"{case}/{offset}: eleven-method coverage differs")
            score = float(row["wasserstein_mm"])
            rank = 1 + sum(float(r["wasserstein_mm"]) < score for r in candidates)
            details.append(dict(case=case, offset_mm=offset, opm_points=len(right),
                                squid_points=int(row["squid_points"]), ecd_wasserstein_mm=score,
                                ecd_rank_of_12=rank, median_gof_pct=float(row["median_whitened_gof_pct"]),
                                median_peak_movement_mm=float(np.median(move)),
                                fraction_peaks_changed=float(np.mean(move > 0))))
    if len(details) != 9:
        raise ValueError("Expected three patients per offset")
    output.mkdir(parents=True)
    write_csv(output / "per_case.csv", details)


if __name__ == "__main__":
    main()
