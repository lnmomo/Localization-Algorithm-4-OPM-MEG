"""Compare a regenerated primary benchmark with its archived outputs."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def compare_csv(old, new, name, key_columns, metrics):
    def keyed(path):
        rows = read_table(path)
        result = {tuple(row[column] for column in key_columns): row for row in rows}
        if len(result) != len(rows):
            raise ValueError(f"{path}: duplicate score row")
        return result

    a, b = (keyed(folder / name) for folder in (old, new))
    if a.keys() != b.keys():
        raise ValueError(f"{name}: result keys changed")
    rows = []
    for metric in metrics:
        delta = np.array([float(b[key][metric]) - float(a[key][metric]) for key in a])
        if not np.isfinite(delta).all():
            raise ValueError(f"{name}/{metric}: nonfinite difference")
        rows.append(dict(table=name, metric=metric, rows=len(delta),
                         matching_to_1e_7=int(np.count_nonzero(np.abs(delta) <= 1e-7)),
                         max_abs_difference=float(np.abs(delta).max())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    archived = args.archive / "delivery-zero-offset-v2"
    replayed = args.replay / "delivery"
    fixed = args.replay / "archived_checkpoints.json"
    fixed_weights = {}
    if fixed.is_file():
        records = json.loads(fixed.read_text(encoding="utf-8"))
        if len(records) != 6 or any(digest(Path(record["path"])) != record["sha256"] for record in records):
            raise ValueError("Archived checkpoints changed")
        fixed_weights = {(record["case"], record["emd"]): record["sha256"] for record in records}
    for folder in (archived, replayed):
        metadata = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if any(digest(folder / filename) != sha for filename, sha in metadata["outputs"].items()):
            raise ValueError(f"{folder}: output differs from manifest")
    tables = (
        ("simulation_per_sample.csv", ("case", "sample", "method"),
         ("peak_mm", "centroid_mm", "dice", "area_error_cm2")),
        ("squid_peak_agreement.csv", ("case", "method"),
         ("opm_points", "squid_points", "wasserstein_mm", "center_distance_mm")),
        ("squid_centroid_agreement.csv", ("case", "method"), ("wasserstein_mm", "center_distance_mm")),
    )
    differences = [row for name, keys, metrics in tables
                   for row in compare_csv(archived, replayed, name, keys, metrics)]
    for case in sorted(path.name for path in archived.glob("EPNC-*")):
        replay_checkpoint = json.loads((args.replay / "origin-simnet-results-0" / case / "summary.json")
                                       .read_text(encoding="utf-8"))["methods"]
        old, new = [mne.read_forward_solution(root / "origin-fwd-0" / case / "opm-point-sphere-fwd.fif",
                                            verbose="ERROR") for root in (args.archive, args.replay)]
        if (old["sol"]["row_names"] != new["sol"]["row_names"]
                or any(not np.array_equal(a["vertno"], b["vertno"])
                       for a, b in zip(old["src"], new["src"], strict=True))):
            raise ValueError(f"{case}: forward channel or vertex inventory changed")
        gain = np.abs(old["sol"]["data"] - new["sol"]["data"])
        differences.append(dict(table=case, metric="absolute_forward_difference", rows=gain.size,
                                matching_to_1e_7=int(np.count_nonzero(gain <= 1e-7)),
                                max_abs_difference=float(gain.max())))
        for filename in ("assets.npz", "train.npz", "independent_test.npz"):
            a, b = (root / "origin-simnet-assets-0" / case / filename
                    for root in (args.archive, args.replay))
            if digest(a) != digest(b):
                raise ValueError(f"{case}: regenerated {filename} differs")
        for arm in (0, 1):
            if fixed_weights:
                mode = ("off", "on")[arm]
                if replay_checkpoint[f"SimNet EMD-{mode}"]["checkpoint_sha256"] != fixed_weights[case, mode]:
                    raise ValueError(f"{case}: archived EMD-{mode} weight was not used")
                continue
            path = f"{case}-emd{arm}/split.json"
            old_split = args.archive.parent / f"origin-simnet-0-{path}"
            new_split = args.replay.parent / f"{args.replay.name}-{path}"
            if digest(old_split) != digest(new_split):
                raise ValueError(f"{case}: training split changed")
    write_csv(args.replay / "replay_differences.csv", differences)
    if fixed.is_file() and any(row["matching_to_1e_7"] != row["rows"] for row in differences
                              if row["metric"] in ("peak_mm", "wasserstein_mm")
                              and row["table"] != "squid_centroid_agreement.csv"):
        raise ValueError("Fixed checkpoints did not reproduce every primary peak score")


if __name__ == "__main__":
    main()
