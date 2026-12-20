"""Turn explicitly reviewed spike links into the existing SQUID scoring manifest."""

import argparse
import csv
import json
from pathlib import Path

from opm_meg.data.prepare_squid_pairs import head_to_mri, read_dipoles, read_opm_table


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [{key: (value or "").strip() for key, value in row.items()}
                for row in csv.DictReader(file)]


def relative_file(base, value):
    return (base / value).resolve(strict=True)


def prepare(review, audit, opm_input, registration_path, allow_candidate):
    registrations = json.loads(registration_path.read_text(encoding="utf-8-sig"))
    recordings = {row["case"]: row for row in
                  json.loads((audit / "summary.json").read_text(encoding="utf-8"))}
    squid_markers = {(row["case"], row["marker_row"]): row
                     for row in read_rows(audit / "squid_markers.csv")}
    manifests, seen = [], set()
    for review_row in read_rows(review):
        status = review_row["confirmed"].lower()
        if status in {"", "no", "false", "0"}:
            continue
        if status not in {"yes", "true", "1"}:
            raise ValueError("Confirmed must be yes/no, true/false, or 1/0")
        case, spike_type, event, evl, fit = (review_row[key] for key in
                                          ("case", "shared_spike_type", "opm_event",
                                           "squid_evl_row", "squid_xfit_row"))
        if not all((case, spike_type, event, evl, fit, review_row["reviewer"], review_row["evidence"])):
            raise ValueError("Confirmed records require event IDs, reviewer and supporting evidence")
        if (case, event) in seen:
            raise ValueError(f"{case}: OPM event {event} already has a reference")
        seen.add((case, event))
        marker = squid_markers[(case, evl)]
        if marker["tentative_bdip_row"] != fit:
            raise ValueError(f"{case}: SQUID EVL row and audited Xfit association differ")
        opm_events = read_rows(opm_input / case / "events.csv")
        selected, = [row for row in opm_events if row["event"] == event and row["status"] == "kept"]
        entry = registrations[case]
        if entry["status"] != "verified" and not (allow_candidate and entry["status"] == "candidate"):
            raise ValueError(f"{case}: verified registration and OPM forward provenance required")
        mri_id = entry["mri_id"].strip()
        if not mri_id or not entry["evidence"].strip():
            raise ValueError(f"{case}: missing MRI ID or registration/forward evidence")
        points = relative_file(registration_path.parent, entry["opm_points"])
        transforms = {device: relative_file(registration_path.parent, entry[f"{device}_trans"])
                      for device in ("opm", "squid")}
        for transform in transforms.values():
            head_to_mri(transform)
        fits_path = Path(recordings[case]["bdip_file"]).resolve(strict=True)
        if not 0 <= int(fit) < len(read_dipoles(fits_path)):
            raise ValueError(f"{case}: Xfit row outside the fit export")
        point_rows = [row for row in read_opm_table(points) if row["case"] == case
                      and row["event"] == event and row["epoch_row"] == selected["epoch_row"]]
        methods = entry["methods"]
        if (not methods or len(point_rows) != len(methods)
                or {row["method"] for row in point_rows} != set(methods)):
            raise ValueError(f"{case}/{event}: expected one result per registered method")
        for method in methods:
            manifests.append(dict(
                case=case, match=f"{spike_type}/{event}", method=method, mri_id=mri_id,
                review=review_row, registration_status=entry["status"],
                registration_evidence=entry["evidence"],
                opm=dict(space="head_mm", mri_id=mri_id, points_file=str(points),
                         event=event, epoch_row=int(selected["epoch_row"]), point="peak",
                         trans=str(transforms["opm"])),
                squid=dict(space="head_m", mri_id=mri_id, dipole_file=str(fits_path),
                           dipole_index=int(fit), trans=str(transforms["squid"]))))
    return manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "audit", "opm_input", "registration", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--allow-candidate", action="store_true",
                        help="Generate exploratory input with candidate geometry")
    args = parser.parse_args()
    try:
        manifests = prepare(args.review, args.audit, args.opm_input, args.registration,
                            args.allow_candidate)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(manifests, file, indent=2, ensure_ascii=False)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"{len({(row['case'], row['match']) for row in manifests})} confirmed review entries, "
          f"{len(manifests)} method rows")


if __name__ == "__main__":
    main()
