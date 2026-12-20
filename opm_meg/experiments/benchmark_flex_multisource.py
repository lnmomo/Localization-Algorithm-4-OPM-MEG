"""Compare FLEX-AP alternating refinement on two-source 64-channel simulations."""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.linalg import svd
from scipy.spatial.distance import cdist

from opm_meg.evaluation.benchmark_sources import ASSETS, RUNS, flex_setup, generate, load_models, min_norm, scores
from opm_meg.localization.champagne_nl import two_stage
from opm_meg.models.step23_model import X_SCALE


def best_candidate(dictionary, y, selected):
    if selected:
        directions, singular, _ = svd(dictionary[:, selected], full_matrices=False)
        directions = directions[:, singular > singular[0] * 1e-10]
        projected = dictionary - directions @ (directions.T @ dictionary)
        residual = y - directions @ (directions.T @ y)
    else:
        projected, residual = dictionary, y
    power = np.sum((projected.T @ residual)**2, axis=1)
    norm2 = np.sum(projected**2, axis=0)
    objective = np.divide(power, norm2, out=np.full_like(power, -np.inf), where=norm2 > 1e-14)
    if not np.isfinite(objective).any():
        raise ValueError("No lead-field candidate independent of the selected sources")
    return int(objective.argmax())


def flex_map(dictionary, y, smoothing, levels, n_grid, count, max_sweeps=10):
    selected = []
    for _ in range(count):
        selected.append(best_candidate(dictionary, y, selected))
    initial = selected.copy()
    for _ in range(max_sweeps if count > 1 else 0):
        previous = selected.copy()
        for i in range(count):
            selected[i] = best_candidate(dictionary, y, selected[:i] + selected[i+1:])
        if previous == selected:
            break
    patches = np.zeros((n_grid, count))
    for i, candidate in enumerate(selected):
        order, center = divmod(candidate, n_grid)
        patches[center, i] = 1
        for _ in range(levels[order]):
            patches[:, i] = smoothing @ patches[:, i]
    return patches, initial, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with np.load(ASSETS) as asset:
        xyz, share, lead = (asset[key].astype(float) for key in ("xyz_mm", "share_cm2", "L"))
    g = lead / np.median(np.linalg.norm(lead, axis=0))
    smoothing, levels, dictionary, neighbors, _ = flex_setup(g, xyz)
    dspm = min_norm(g)["dSPM"]
    models, hashes, _ = load_models(args.weights_dir)
    rng = np.random.default_rng(20261216)
    pool = iter(generate(xyz, share, lead, 2000, 20261215))
    rows = []
    inputs, masks, examples = [], [], []
    for i in range(200):
        _, first, snr, _, w1 = next(pool)
        center1 = np.average(xyz[first], axis=0, weights=share[first])
        for _, second, _, _, w2 in pool:
            center2 = np.average(xyz[second], axis=0, weights=share[second])
            if not np.any(first & second) and np.linalg.norm(center1 - center2) >= 50:
                break
        else:
            raise RuntimeError("Exhausted candidate patches")
        fields = np.stack([lead[:, mask].sum(axis=1) for mask in (first, second)])
        clean = fields.T @ np.stack((w1, w2)) * 1.0957e-7
        noise = rng.standard_normal(clean.shape)
        sigma = np.linalg.norm(clean) / (np.linalg.norm(noise) * 10**(snr/20))
        signal = (clean + sigma * noise).astype(np.float32)
        signal -= signal[:, :20].mean(axis=-1, keepdims=True)
        y = signal.astype(float) / 1e-12
        predictions = {"dSPM": scores(dspm @ y)}
        predictions["Champagne-NL"], predictions["TS-Champagne-NL adaptation"] = two_stage(
            g, y, neighbors)
        for name, count, sweeps in (("FLEX-AP single", 1, 0), ("FLEX-AP greedy", 2, 0),
                                    ("FLEX-AP alternating", 2, 10)):
            patches, initial, selected = flex_map(
                dictionary, y, smoothing, levels, len(xyz), count, sweeps)
            predictions[name] = scores(patches @ np.linalg.lstsq(g @ patches, y, rcond=None)[0])
            if sweeps:
                changed = initial != selected
        with torch.inference_mode():
            tensor = torch.from_numpy(signal[None] / X_SCALE)
            for name, model in models.items():
                predictions[name] = model(tensor)["dist"][0].abs().sum(-1).numpy()
        truth = first | second
        for name, values in predictions.items():
            active = values >= .5 * values.max()
            area = share[active].sum()
            # A symmetric distance penalizes missing either true source and spurious locations.
            distance = cdist(xyz[active], np.stack((center1, center2)))
            rows.append(dict(sample=i, method=name, snr_db=snr,
                             truth_to_region_mm=distance.min(axis=0).mean(),
                             region_to_truth_mm=np.average(distance.min(axis=1), weights=share[active]),
                             dice=2*share[active & truth].sum()/(area + share[truth].sum()),
                             area_error_cm2=abs(area - share[truth].sum()),
                             refined_candidates_changed=changed if name=="FLEX-AP alternating" else ""))
        inputs.append(signal)
        masks.append((first, second))
        if i == 0:
            examples = {"Truth": truth.astype(float), **predictions}
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/200", flush=True)
    out = RUNS / datetime.now().strftime("flex-multisource-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    with (out / "per_sample.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out / "data.npz", waveforms=inputs, masks=masks, xyz_mm=xyz, share_cm2=share)
    np.savez_compressed(out / "example_maps.npz", **examples)
    medians = {}
    for name in predictions:
        group = [r for r in rows if r["method"] == name]
        medians[name] = {key: float(np.median([r[key] for r in group])) for key in
                         ("truth_to_region_mm", "region_to_truth_mm", "dice", "area_error_cm2")}
    (out / "summary.json").write_text(json.dumps(dict(
        medians=medians, changed=sum(r["refined_candidates_changed"] is True for r in rows),
        checkpoints_sha256=hashes, assets_sha256=hashlib.sha256(ASSETS.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2),
        encoding="utf-8")
    fig, axes = plt.subplots(4, 4, figsize=(14, 11), layout="constrained")
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (name, values) in zip(axes.flat, examples.items()):
        active = values >= .5 * values.max()
        ax.set_axis_on()
        ax.scatter(xyz[:, 0], xyz[:, 2], s=1, c="#c8ced1")
        ax.scatter(xyz[active, 0], xyz[active, 2], s=8, c="#2d7551")
        ax.set(title=name, aspect="equal", xlabel="X (mm)", ylabel="Z (mm)")
    fig.savefig(out / "example.png", dpi=145)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    names = sorted(medians, key=lambda name: medians[name]["truth_to_region_mm"], reverse=True)
    ax.boxplot([[r["truth_to_region_mm"] for r in rows if r["method"] == name] for name in names],
               tick_labels=names, orientation="horizontal")
    ax.set(xlabel="Mean distance from the two true centers to the predicted region (mm)",
           title="Two-source simulation · 200 common inputs")
    ax.grid(axis="x", alpha=.25)
    fig.savefig(out / "truth_to_region.png", dpi=145)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
