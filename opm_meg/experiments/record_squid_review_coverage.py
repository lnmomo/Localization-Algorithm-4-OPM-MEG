"""Record patient and method coverage from the reviewed SQUID manifest."""

import argparse
import json
from pathlib import Path

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.experiments.prepare_reviewed_squid_matches import read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "opm_input", "review", "manifest", "registration", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    read_json = lambda path: json.loads(path.read_text(encoding="utf-8-sig"))
    cases = read_json(args.audit / "summary.json")
    geometry = read_json(args.registration)
    manifest = read_json(args.manifest)
    entries = read_rows(args.review)
    rows, details = [], []
    for item in cases:
        case = item["case"]
        methods = geometry[case]["methods"]
        input_rows = read_rows(args.opm_input / case / "events.csv")
        events = {row["event"] for row in input_rows if row["status"] == "kept"}
        links = {row["opm_event"] for row in entries if row["case"] == case
                 and row["confirmed"].lower() in {"yes", "true", "1"}}
        if not links <= events:
            raise ValueError(f"{case}: confirmed review references an unavailable event")
        matched = [row for row in manifest if row["case"] == case]
        registered = {row["opm"]["event"] for row in matched}
        if not registered <= links:
            raise ValueError(f"{case}: manifest includes an unconfirmed OPM event")
        verified = {row["opm"]["event"] for row in matched
                    if row["registration_status"] == "verified"}
        rows.append(dict(case=case, opm_events=len(events), squid_evl_events=item["evl_events"],
                         squid_xfit_dipoles=item["bdip_dipoles"],
                         confirmed_event_links=len(links), registered_event_links=len(registered),
                         verified_geometry_links=len(verified),
                         opm_events_without_confirmed_link=len(events - links),
                         geometry_status=geometry[case]["status"]))
        for method in methods:
            method_rows = [row for row in matched if row["method"] == method]
            details.append(dict(case=case, method=method, opm_events=len(events),
                                reviewed_events=len(links), manifest_rows=len(method_rows),
                                verified_geometry_rows=sum(row["registration_status"] == "verified"
                                                           for row in method_rows)))
    args.output.mkdir(parents=True)
    write_csv(args.output / "per_case.csv", rows)
    write_csv(args.output / "per_method.csv", details)


if __name__ == "__main__":
    main()
