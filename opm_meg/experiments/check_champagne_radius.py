"""Measure sensitivity of the TS-Champagne adaptation to its patch radius."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from scipy.spatial import cKDTree

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import measure, plt
from opm_meg.localization.champagne_nl import fit_patches
from opm_meg.models.evaluate_candidate_simnet import digest

RADII = (8, 12, 18)
METRICS = ("peak_mm", "centroid_mm", "dice", "area_error_cm2")


def score_case(run, case):
    archived = run / "origin-common-0" / case
    asset = run / "origin-simnet-assets-0" / case
    forward = run / "origin-fwd-0" / case / "opm-point-sphere-fwd.fif"
    paths = dict(test=asset / "independent_test.npz", assets=asset / "assets.npz", forward=forward,
                 predictions=archived / "predictions.npz", provenance=archived / "provenance.json")
    hashes = {name: digest(path) for name, path in paths.items()}
    record = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    if any(hashes[name] != record[f"{name}_sha256"] for name in ("test", "forward")):
        raise ValueError(f"{case}: forward or test input differs")
    with np.load(paths["assets"]) as data, np.load(paths["test"]) as test:
        xyz, area, channels = data["xyz_mm"], data["share_cm2"], data["channel_names"].tolist()
        waves, masks = test["X"], test["P"].astype(bool)
    fixed = mne.convert_forward_solution(mne.read_forward_solution(forward, verbose="ERROR"),
                                         surf_ori=True, force_fixed=True, use_cps=False, verbose="ERROR")
    lead = fixed["sol"]["data"]
    if channels != fixed["sol"]["row_names"] or not np.array_equal(xyz, fixed["source_rr"]*1000):
        raise ValueError(f"{case}: channel or source ordering differs")
    lead = lead / np.median(np.linalg.norm(lead, axis=0))
    waves -= waves[:, :, :20].mean(axis=-1, keepdims=True)
    with np.load(paths["predictions"]) as maps:
        first, second = maps["Champagne-NL"], maps["TS-Champagne-NL adaptation"]
    tree = cKDTree(xyz)
    neighbors = {radius: [np.array(sorted(tree.query_ball_point(point, radius),
                                          key=lambda j: np.linalg.norm(point-xyz[j]))[:7])
                          for point in xyz] for radius in RADII}
    rows = []
    for i, (wave, mask, initial, control) in enumerate(zip(waves, masks, first, second, strict=True)):
        y = wave.astype(float) / 1e-12
        reference = measure(control, mask, xyz, area)
        for radius in RADII:
            estimate = fit_patches(lead, y, initial, neighbors[radius])
            if radius == 12 and not np.allclose(estimate, control, rtol=1e-9, atol=1e-9):
                raise ValueError(f"{case}/{i}: nominal source map changed")
            score = measure(estimate, mask, xyz, area)
            rows.append(dict(case=case, sample=i, radius_mm=radius,
                             **{name: score[name] for name in METRICS},
                             **{f"delta_{name}": score[name]-reference[name] for name in METRICS}))
    return rows, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cases = ("EPNC-009", "EPNC-012", "EPNC-025")
    rows, summaries, inputs = [], [], {}
    for case in cases:
        result, inputs[case] = score_case(args.run, case)
        rows.extend(result)
        for radius in RADII:
            group = [row for row in result if row["radius_mm"] == radius]
            summaries.append(dict(case=case, radius_mm=radius, samples=len(group),
                                  **{name: float(np.median([row[name] for row in group]))
                                     for name in (*METRICS, *(f"delta_{m}" for m in METRICS))}))
        print(case, len(result), flush=True)
    write_csv(args.output / "per_case.csv", summaries)
    write_csv(args.output / "per_sample.csv", rows)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True, layout="constrained")
    for case, ax in zip(cases, axes, strict=True):
        items = [row for row in summaries if row["case"] == case]
        ax.plot(RADII, [row["dice"] for row in items], marker="o", color="#177983")
        ax.set(title=case, xticks=RADII)
        ax.grid(alpha=.2)
    fig.supxlabel("Second-stage neighborhood radius (mm), at most seven vertices")
    fig.supylabel("Median area-weighted Dice")
    fig.savefig(args.output / "radius_dice.png", dpi=155)
    plt.close(fig)
    (args.output / "provenance.json").write_text(json.dumps(dict(
        case_inputs=inputs, radii_mm=RADII, max_neighbors=7,
        script_sha256=digest(Path(__file__)), solver_sha256=digest(Path(__file__).parents[1] / "localization/champagne_nl.py")),
        indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
