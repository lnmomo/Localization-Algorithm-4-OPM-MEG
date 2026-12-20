"""Run historical or paired SimNet weights on retained real OPM epochs."""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import mne
import numpy as np
import torch

from opm_meg.models.step23_model import SimNet, X_SCALE, peak_centroid_mm, soft_area_cm2

from opm_meg.paths import ASSET_DIR, PROJECT_ROOT as ROOT
ASSETS = ASSET_DIR


def read_waveforms(path):
    epochs = mne.read_epochs(path, verbose="ERROR")
    wave, events = prepare_waveforms(epochs)
    return wave, events, epochs.ch_names


def prepare_waveforms(epochs):
    if not np.isclose(epochs.info["sfreq"], 200):
        epochs.resample(200, verbose="ERROR")
    first = int(round((-0.2 - epochs.times[0]) * 200))
    wave = epochs.get_data()[:, :, first:first + 100]
    if first < 0 or wave.shape[1:] != (64, 100):
        raise ValueError("Expected 64 channels and a complete −200 to +300 ms window")
    wave = wave - wave[:, :, :20].mean(axis=-1, keepdims=True)
    names = {value: name for name, value in epochs.event_id.items()}
    events = [names[code] for code in epochs.events[:, 2]]
    return wave, events


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    config = ckpt["args"]
    model = SimNet(n_ch=64, n_src=ckpt["n_src"], n_parcel=ckpt["n_parcel"],
                   n_feat=config["n_feat"], n_conv=config["n_conv"],
                   dropout=config.get("dropout", 0))
    model.load_state_dict(ckpt["model"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=ASSETS / "assets.npz")
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--weights", type=Path,
                             default=ASSETS / "runs" / "arm_full" / "best.pt")
    checkpoints.add_argument("--weights-dir", type=Path, help="Six paired benchmark checkpoints")
    parser.add_argument("--case", help="De-identified case ID for the OPM point inventory")
    args = parser.parse_args()
    torch.set_num_threads(4)
    wave, events, channel_names = read_waveforms(args.epochs)
    if args.weights_dir:
        from opm_meg.evaluation.benchmark_sources import load_models
        models, weight_hashes, _ = load_models(args.weights_dir)
    else:
        models = {"SimNet": load_model(args.weights)}
        weight_hashes = {}
    with np.load(args.assets) as assets:
        xyz = torch.from_numpy(assets["xyz_mm"]).float()
        share = torch.from_numpy(assets["share_cm2"]).float()
    predictions = {}
    results = []
    with torch.inference_mode():
        data = torch.from_numpy(wave).float() / X_SCALE
        for method, model in models.items():
            out = model(data)
            peak, centroid, maps = peak_centroid_mm(out["dist"], xyz)
            area = soft_area_cm2(maps, share)
            predictions["maps" if method == "SimNet" else method] = maps.numpy()
            for i, event in enumerate(events):
                row = dict(event=event, peak_mm=peak[i].tolist(),
                           centroid_mm=centroid[i].tolist(),
                           area_head_cm2=out["area"][i, 0].exp().item(),
                           area_map_cm2=area[i].item())
                if args.weights_dir:
                    row.update(method=method, epoch_row=i)
                results.append(row)
    run = ROOT / "runs" / datetime.now().strftime("real-%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True, exist_ok=False)
    inputs = {}
    files = {"epochs": args.epochs, "assets": args.assets}
    if args.weights_dir:
        for method, digest in weight_hashes.items():
            checkpoint_dir = method.removeprefix("SimNet-")
            path = args.weights_dir / checkpoint_dir / "best.pt"
            inputs[method] = {"path": str(path.resolve()), "sha256": digest}
    else:
        files["weights"] = args.weights
    for name, path in files.items():
        with path.open("rb") as file:
            inputs[name] = {"path": str(path.resolve()),
                            "sha256": hashlib.file_digest(file, "sha256").hexdigest()}
    # The bundled asset was generated from x_head_m/y_head_m/z_head_m.
    # Custom assets require separate coordinate-frame confirmation.
    coordinate_space = ("head_mm" if args.assets.resolve() == (ASSETS / "assets.npz").resolve()
                        else "unverified")
    (run / "localization.json").write_text(
        json.dumps({"weights": args.weights.name if not args.weights_dir else list(models),
                    "input_shape": list(wave.shape),
                    "case": args.case, "inputs": inputs, "channel_names": channel_names,
                    "channel_order_check": "asset_has_no_channel_names",
                    "coordinate_space": coordinate_space,
                    "events": results}, indent=2, allow_nan=False), encoding="utf-8")
    np.savez_compressed(run / "source_maps.npz", events=events,
                        xyz_mm=xyz.numpy(), **predictions)
    if args.case:
        with (run / "opm_points.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["case", "event", "epoch_row", "method", "coordinate_space",
                             "peak_x_mm", "peak_y_mm", "peak_z_mm",
                             "centroid_x_mm", "centroid_y_mm", "centroid_z_mm"])
            for i, row in enumerate(results):
                writer.writerow([args.case, row["event"], row.get("epoch_row", i),
                                 row.get("method", "SimNet"), coordinate_space,
                                 *row["peak_mm"], *row["centroid_mm"]])
    print(json.dumps(results, indent=2))
    print(run)


if __name__ == "__main__":
    main()
