"""Localize simulated waveforms and compare predictions with their NPZ labels."""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from opm_meg.models.step23_model import SimNet, peak_centroid_mm, soft_area_cm2
from opm_meg.models.step24_train import make_batch

from opm_meg.paths import ASSET_DIR, PROJECT_ROOT as ROOT
ASSETS = ASSET_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=ASSETS / "assets.npz")
    parser.add_argument("--weights", type=Path,
                        default=ASSETS / "runs" / "arm_full" / "best.pt")
    parser.add_argument("--stream", action="store_true",
                        help="Print each sample result as it becomes available")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Pause this many seconds between sample lines in stream mode")
    args = parser.parse_args()
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be finite and nonnegative")
    if args.delay and not args.stream:
        parser.error("--delay requires --stream")
    torch.set_num_threads(4)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    config = checkpoint["args"]
    n_src = checkpoint["n_src"]
    with np.load(args.assets) as asset:
        xyz = torch.from_numpy(asset["xyz_mm"]).float()
        share = torch.from_numpy(asset["share_cm2"]).float()
    if xyz.shape != (n_src, 3) or share.shape != (n_src,):
        raise ValueError("Source grid does not match the checkpoint size")

    with np.load(args.data, allow_pickle=False) as file:
        keys = ("X", "P", "W", "centroid", "area_cm2", "latency_s", "snr_db")
        data = {key: file[key] for key in keys}
    n = len(data["X"])
    shapes = ((n, 64, 100), (n, n_src), (n, 100), (n, 3), (n,), (n,), (n,))
    for key, shape in zip(keys, shapes):
        values = data[key]
        if not n or values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"{key}: expected finite float32 data with shape {shape}")
    if not np.isin(data["P"], (0, 1)).all() or (data["area_cm2"] <= 0).any():
        raise ValueError("Expected binary source labels and positive source areas")

    model = SimNet(n_ch=64, n_src=n_src, n_parcel=checkpoint["n_parcel"],
                   n_feat=config["n_feat"], n_conv=config["n_conv"],
                   dropout=config.get("dropout", 0))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    results = []
    source_maps = []
    if args.stream:
        print(f"Running SimNet inference on {n} simulated samples", flush=True)
    with torch.inference_mode():
        for start in range(0, n, 16):
            indices = np.arange(start, min(start + 16, n))
            wave, _ = make_batch(data, indices, "cpu")
            output = model(wave)
            peak, centroid, maps = peak_centroid_mm(output["dist"], xyz)
            area = soft_area_cm2(maps, share)
            source_maps.append(maps.numpy())
            for i, sample in enumerate(indices):
                target = data["centroid"][sample]
                row = dict(
                    sample=int(sample), peak_mm=peak[i].tolist(),
                    centroid_mm=centroid[i].tolist(), target_centroid_mm=target.tolist(),
                    centroid_distance_mm=float(np.linalg.norm(centroid[i].numpy() - target)),
                    map_area_cm2=area[i].item(),
                    area_head_cm2=output["area"][i, 0].exp().item(),
                    target_area_cm2=float(data["area_cm2"][sample]),
                )
                results.append(row)
                if args.stream:
                    pos = ", ".join(f"{value:.1f}" for value in row["centroid_mm"])
                    print(
                        f"[{sample + 1:03d}/{n:03d}] "
                        f"Center: ({pos}) mm | "
                        f"Distance: {row['centroid_distance_mm']:.2f} mm | "
                        f"Area: {row['map_area_cm2']:.2f} / {row['target_area_cm2']:.2f} cm^2",
                        flush=True,
                    )
                    if args.delay and sample + 1 < n:
                        time.sleep(args.delay)
    run = ROOT / "runs" / datetime.now().strftime("sim-loc-%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True)
    summary = {
        "data": str(args.data.resolve()), "assets": str(args.assets.resolve()),
        "weights": str(args.weights.resolve()), "samples": n,
        **{f"median_{key}": float(np.median([row[key] for row in results]))
           for key in ("centroid_distance_mm", "map_area_cm2", "target_area_cm2")},
    }
    (run / "localization.json").write_text(
        json.dumps(dict(summary=summary, predictions=results), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    np.savez_compressed(run / "source_maps.npz", xyz_mm=xyz.numpy(),
                        maps=np.concatenate(source_maps))
    print(json.dumps(summary, indent=2))
    print(run)


if __name__ == "__main__":
    main()
