"""Score paired patient-specific SimNet models and export real OPM candidate points."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import measure
from opm_meg.localization.localize_real import load_model, read_waveforms
from opm_meg.models.step23_model import X_SCALE


def predict(model, waves):
    output = []
    with torch.inference_mode():
        for start in range(0, len(waves), 32):
            values = torch.from_numpy(waves[start:start + 32]).float() / X_SCALE
            output.extend(model(values)["dist"].abs().sum(dim=-1).numpy())
    maps = np.array(output)
    if not np.isfinite(maps).all() or (maps.max(axis=1) <= 0).any():
        raise ValueError("Invalid SimNet maps")
    return maps


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(assets, epochs, weights, prefix, output):
    case = assets.name
    asset_path = assets / "assets.npz"
    test_path = assets / "independent_test.npz"
    with np.load(asset_path) as asset:
        xyz, share, expected = asset["xyz_mm"], asset["share_cm2"], asset["channel_names"].tolist()
    wave, events, names = read_waveforms(epochs)
    if names != expected:
        raise ValueError(f"{case}: waveform channel order differs from forward and training")
    with np.load(test_path) as test:
        test_wave, masks = test["X"], test["P"].astype(bool)
    test_wave -= test_wave[:, :, :20].mean(axis=-1, keepdims=True)
    output.mkdir()
    results, points, summary, real_maps = [], [], {}, {}
    for emd in (0, 1):
        method = f"SimNet EMD-{'on' if emd else 'off'}"
        checkpoint = weights / f"{prefix}-{case}-emd{emd}/best.pt"
        model = load_model(checkpoint)
        rows = [measure(values, mask, xyz, share)
                for values, mask in zip(predict(model, test_wave), masks, strict=True)]
        results.extend(dict(case=case, sample=i, method=method, **row)
                       for i, row in enumerate(rows))
        summary[method] = dict(n=len(rows), checkpoint_sha256=digest(checkpoint),
                               **{key: float(np.median([row[key] for row in rows]))
                                  for key in rows[0]})
        real_maps[method] = predict(model, wave)
        for i, (event, values) in enumerate(zip(events, real_maps[method], strict=True)):
            peak = xyz[values.argmax()]
            centroid = np.average(xyz, weights=values, axis=0)
            points.append(dict(case=case, event=event, epoch_row=i, method=method,
                               coordinate_space="head_mm", peak_x_mm=peak[0], peak_y_mm=peak[1],
                               peak_z_mm=peak[2], centroid_x_mm=centroid[0],
                               centroid_y_mm=centroid[1], centroid_z_mm=centroid[2]))
    write_csv(output / "independent_simulation.csv", results)
    write_csv(output / "opm_points.csv", points)
    np.savez_compressed(output / "opm_source_maps.npz", xyz_mm=xyz, events=events, **real_maps)
    result = dict(case=case, status="candidate_forward", real_events=len(events),
                  assets_sha256=digest(asset_path), test_sha256=digest(test_path),
                  epochs_sha256=digest(epochs), methods=summary)
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(case, len(events), {k: round(v["peak_mm"], 2) for k, v in summary.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "opm_inputs", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prefix", default="candidate-simnet", help="Training run name prefix")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True)
    for case in sorted(args.assets.glob("EPNC-*")):
        evaluate(case, args.opm_inputs / case.name / "opm-spike-epo.fif",
                 args.weights, args.prefix, args.output / case.name)


if __name__ == "__main__":
    main()
