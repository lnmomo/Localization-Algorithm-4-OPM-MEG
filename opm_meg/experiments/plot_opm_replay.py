"""Plot exploratory OPM predictions on the same grid without a reference."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_run", type=Path)
    parser.add_argument("simnet_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    matrix_info = json.loads((args.matrix_run / "summary.json").read_text(encoding="utf-8"))
    simnet_info = json.loads((args.simnet_run / "localization.json").read_text(encoding="utf-8"))
    for asset in ("epochs", "assets"):
        if matrix_info["inputs"][asset]["sha256"] != simnet_info["inputs"][asset]["sha256"]:
            raise ValueError(f"Run inputs differ for {asset}")
    if (matrix_info["case"] != simnet_info["case"]
            or matrix_info["coordinate_space"] != simnet_info["coordinate_space"]):
        raise ValueError("Case and coordinate frame must match")
    with np.load(args.matrix_run / "source_maps.npz") as matrix, np.load(
        args.simnet_run / "source_maps.npz"
    ) as simnet:
        events = matrix["events"]
        xyz = matrix["xyz_mm"]
        if not np.array_equal(events, simnet["events"]) or not np.array_equal(xyz, simnet["xyz_mm"]):
            raise ValueError("Event labels and ordered grid points must match")
        names = matrix_info["methods"] + simnet_info["weights"]
        maps = dict(zip(names, [matrix[name] for name in matrix_info["methods"]]
                        + [simnet[name] for name in simnet_info["weights"]]))
    if any(m.shape != (len(events), len(xyz)) or not np.isfinite(m).all()
           or np.any(m.max(axis=1) <= 0) for m in maps.values()):
        raise ValueError("Expected one finite source map per event and method")
    args.output.mkdir(parents=True, exist_ok=False)
    xlim = xyz[:, 0].min() - 5, xyz[:, 0].max() + 5
    zlim = xyz[:, 2].min() - 5, xyz[:, 2].max() + 5
    for i, event in enumerate(events):
        fig, axes = plt.subplots(4, 4, figsize=(13, 11), layout="constrained")
        for ax, (name, data) in zip(axes.flat, maps.items()):
            values = data[i]
            active = values >= .5 * values.max()
            peak = xyz[values.argmax()]
            ax.scatter(xyz[:, 0], xyz[:, 2], s=1, color="#dce1e4")
            ax.scatter(xyz[active, 0], xyz[active, 2], s=5, color="#298477")
            ax.scatter(peak[0], peak[2], marker="x", s=28, color="#a23a2a")
            ax.set(title=name, xlabel="Head X (mm)", ylabel="Head Z (mm)",
                   xlim=xlim, ylim=zlim, aspect="equal")
        for ax in axes.flat[len(maps):]:
            ax.set_axis_off()
        fig.suptitle(f"{matrix_info['case']} / {event} · Exploratory OPM estimates")
        fig.supxlabel("Green: at least 50% of map peak · Cross: peak · SQUID reference unavailable")
        fig.savefig(args.output / f"epoch-{i:02d}.png", dpi=150)
        plt.close(fig)
    (args.output / "inputs.json").write_text(json.dumps(
        dict(matrix_run=str(args.matrix_run.resolve()), simnet_run=str(args.simnet_run.resolve()),
             events=events.tolist(), methods=names), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
