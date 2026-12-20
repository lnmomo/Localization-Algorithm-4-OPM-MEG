"""Score independently reviewed same-type OPM and SQUID event groups."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mne
import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events, spatial_statistics
from opm_meg.experiments.prepare_reviewed_squid_matches import read_rows, relative_file
from opm_meg.data.prepare_squid_pairs import head_to_mri, read_dipoles, read_opm_table


def reviewed_types(review):
    groups = defaultdict(lambda: {"OPM": {}, "SQUID": {}})
    seen = set()
    for row in read_rows(review):
        confirmation = row["confirmed"].lower()
        if confirmation in {"", "no", "false", "0"}:
            continue
        case, spike_type, device, event = (row[key] for key in
                                          ("case", "shared_spike_type", "device", "event"))
        if (confirmation not in {"yes", "true", "1"} or device not in {"OPM", "SQUID"}
                or not all((case, spike_type, event, row["reviewer"], row["evidence"]))):
            raise ValueError("Confirmed memberships require case, type, device, event and evidence")
        key = case, device, event
        if key in seen:
            raise ValueError(f"{case}/{device}/{event}: multiple confirmed memberships")
        seen.add(key)
        groups[case, spike_type][device][event] = row
    return groups


def evaluate(review, audit, geometry, allow_candidate):
    groups = reviewed_types(review)
    settings = json.loads(geometry.read_text(encoding="utf-8-sig"))
    recordings = {r["case"]: r for r in
                  json.loads((audit / "summary.json").read_text(encoding="utf-8"))}
    markers = {(r["case"], r["marker_row"]): r for r in read_rows(audit / "squid_markers.csv")}
    summaries, points = [], []
    for (case, label), membership in sorted(groups.items()):
        entry = settings[case]
        status = entry["status"]
        if status != "verified" and not (allow_candidate and status == "candidate"):
            raise ValueError(f"{case}: geometry has not been verified")
        if not entry["mri_id"].strip() or not entry["evidence"].strip():
            raise ValueError(f"{case}: missing geometry evidence")
        opm_ids, squid_ids = membership["OPM"], membership["SQUID"]
        opm_transform = head_to_mri(relative_file(geometry.parent, entry["opm_trans"]))
        squid_transform = head_to_mri(relative_file(geometry.parent, entry["squid_trans"]))
        dipoles = read_dipoles(Path(recordings[case]["bdip_file"]).resolve(strict=True))
        fits = []
        for event, row in squid_ids.items():
            fit = row["xfit_row"]
            if not fit or markers[case, event]["tentative_bdip_row"] != fit:
                raise ValueError(f"{case}/{event}: EVL and Xfit association differs from the audit")
            fits.append(int(fit))
        if len(fits) != len(set(fits)) or any(index < 0 or index >= len(dipoles) for index in fits):
            raise ValueError(f"{case}: expected distinct and valid Xfit rows")
        squid = mne.transforms.apply_trans(squid_transform, dipoles.pos[fits]) * 1000
        methods = group_events([r for r in read_opm_table(
            relative_file(geometry.parent, entry["opm_points"])) if r["case"] == case], case)
        for method in entry["methods"]:
            available = methods[method]
            if not opm_ids.keys() <= available.keys():
                raise ValueError(f"{case}/{method}: confirmed OPM event has no result")
            row = dict(case=case, shared_spike_type=label, method=method, geometry_status=status,
                       mri_id=entry["mri_id"], opm_events=len(opm_ids), squid_fits=len(squid_ids),
                       median_center_distance_mm="", energy_statistic_mm="")
            if opm_ids and squid_ids:
                positions = coordinates([available[event] for event in opm_ids], "peak_")
                opm = mne.transforms.apply_trans(opm_transform, positions / 1000) * 1000
                stats = spatial_statistics(opm, squid)
                for metric in ("median_center_distance_mm", "energy_statistic_mm"):
                    row[metric] = stats[metric]
                points.append((row, opm, squid))
            summaries.append(row)
    return summaries, points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "audit", "geometry", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--allow-candidate", action="store_true")
    args = parser.parse_args()
    rows, points = evaluate(args.review, args.audit, args.geometry, args.allow_candidate)
    args.output.mkdir(parents=True)
    if rows:
        write_csv(args.output / "per_type_method.csv", rows)
    (args.output / "coverage.json").write_text(json.dumps(dict(
        reviewed_groups=len({(r["case"], r["shared_spike_type"]) for r in rows}),
        scorable_groups=len({(r["case"], r["shared_spike_type"]) for r, _, _ in points}),
        method_rows=len(rows)), indent=2), encoding="utf-8")
    for i, (row, opm, squid) in enumerate(points, 1):
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for ax, vertical in zip(axes, (1, 2), strict=True):
            ax.scatter(opm[:, 0], opm[:, vertical], alpha=.6, label=f"OPM ({len(opm)})")
            ax.scatter(squid[:, 0], squid[:, vertical], marker="x", label=f"SQUID ({len(squid)})")
            ax.set(xlabel="MRI X (mm)", ylabel=f"MRI {'XYZ'[vertical]} (mm)", aspect="equal")
            ax.grid(alpha=.2)
        axes[1].legend()
        fig.suptitle(f"{row['case']} | {row['shared_spike_type']} | {row['method']}"
                     f"\nIndependent events, {row['geometry_status']} geometry")
        fig.savefig(args.output / f"type-method-{i:03d}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
