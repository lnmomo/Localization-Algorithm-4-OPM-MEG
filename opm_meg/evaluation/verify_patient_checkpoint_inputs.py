"""Check that regenerated benchmark assets match the archived SimNet weights."""

import argparse
import json
from pathlib import Path

from opm_meg.models.evaluate_candidate_simnet import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--weights-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    cases = ("EPNC-009", "EPNC-012", "EPNC-025")
    verified = []
    for case in cases:
        archived_assets = args.archive / "origin-simnet-assets-0" / case
        replay_assets = args.replay / "origin-simnet-assets-0" / case
        result = args.archive / "origin-simnet-results-0" / case / "summary.json"
        summary = json.loads(result.read_text(encoding="utf-8"))
        for name, key in (("assets.npz", "assets_sha256"),
                          ("independent_test.npz", "test_sha256"), ("train.npz", None)):
            expected = summary[key] if key else digest(archived_assets / name)
            if digest(replay_assets / name) != expected:
                raise ValueError(f"{case}: regenerated {name} differs from archive")
        for emd, mode in enumerate(("off", "on")):
            weights = args.weights_dir / f"origin-simnet-0-{case}-emd{emd}" / "best.pt"
            sha = digest(weights)
            if sha != summary["methods"][f"SimNet EMD-{mode}"]["checkpoint_sha256"]:
                raise ValueError(f"{case}: archived EMD-{mode} checkpoint differs")
            verified.append(dict(case=case, emd=mode, path=str(weights), sha256=sha))
    (args.replay / "archived_checkpoints.json").write_text(
        json.dumps(verified, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
