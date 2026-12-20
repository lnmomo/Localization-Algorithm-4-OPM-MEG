"""Run the paired CPU demo and report metrics from its shared held-out split."""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from opm_meg.paths import ASSET_DIR, PROJECT_ROOT as ROOT
FILES = ("sim_v5_dev.npz", "assets.npz", "parcels.json", "parcel_dist_mm.npy")
METRICS = (
    "map_centroid_to_label_mm",
    "predicted_map_area_median_cm2",
    "true_area_median_cm2",
    "area_err_cm2",
    "train_val_seconds",
    "emd_loss",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ASSET_DIR)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0,
                        help="Shared data split and initialization seed for both arms")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    asset_dir = args.assets_dir.resolve()
    hashes = {name: hashlib.sha256((asset_dir / name).read_bytes()).hexdigest()
              for name in FILES}
    run_id = datetime.now().strftime("emd-%Y%m%d-%H%M%S-%f")
    pair_dir = ROOT / "runs" / run_id
    pair_dir.mkdir(parents=True, exist_ok=False)
    controls = [
        "--assets-dir", str(asset_dir), "--data", FILES[0],
        "--n_train", "140", "--n_val", "30", "--n_test", "30",
        "--seed", str(args.seed), "--epochs", str(args.epochs), "--bs", "16",
        "--threads", "4", "--multitask", "1", "--lam_emd", "0.1",
    ]
    arms = {}
    splits = []
    settings = []
    for enabled, label in enumerate(("off", "on")):
        # Both runs have separate output directories and start from the same seed.
        arm_name = f"{run_id}-{label}"
        subprocess.run(
            [sys.executable, "-m", "opm_meg.models.step24_train", "--name", arm_name,
             "--emd", str(enabled), *controls], check=True, cwd=ROOT,
        )
        arm_dir = ROOT / "runs" / arm_name
        splits.append(read_json(arm_dir / "split.json"))
        common_args = read_json(arm_dir / "history.json")["args"]
        if common_args.pop("emd") != enabled:
            raise RuntimeError(f"{label}: the saved EMD setting differs from the request.")
        del common_args["name"]
        settings.append(common_args)
        result = read_json(arm_dir / "test_result.json")
        arms[label] = {"run_dir": str(arm_dir.relative_to(ROOT)),
                       **{key: result[key] for key in METRICS}}

    split = splits[0]
    counts = {key: len(values) for key, values in split.items()}
    used = {index for values in split.values() for index in values}
    if (settings[0] != settings[1] or splits[0] != splits[1]
            or counts != {"train": 140, "validation": 30, "test": 30}
            or used != set(range(200))):
        raise RuntimeError("The pair did not use identical controls and disjoint splits.")
    if arms["off"]["emd_loss"] != 0 or arms["on"]["emd_loss"] <= 0:
        raise RuntimeError("The EMD switch did not produce the expected loss terms.")

    report = {
        "python": sys.version.split()[0], "torch": torch.__version__,
        "numpy": np.__version__, "data_sha256": hashes,
        "shared_args": settings[0], "split_counts": counts, "arms": arms,
    }
    output = pair_dir / "comparison.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n{output}")
    for key in METRICS[:-1]:
        print(f"{key:32s} off={arms['off'][key]:8.3f}  on={arms['on'][key]:8.3f}")


if __name__ == "__main__":
    main()
