"""Overlay independent OPM and SQUID point clouds for review, without event pairing."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.data.prepare_squid_pairs import head_to_mri


def read_table(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def plot_case(case, opm, squid, transform, output, *, extra_views=False):
    if not opm or {row["coordinate_space"] for row in opm} != {"head_mm"}:
        raise ValueError(f"{case}: expected OPM peak and centroid points in head mm")
    ref = np.array([[float(row[f"candidate_mri_{axis}_mm"]) for axis in "xyz"]
                    for row in squid])
    for point in ("peak", "centroid"):
        coords = np.array([[float(row[f"{point}_{axis}_mm"]) for axis in "xyz"]
                           for row in opm])
        aligned = mne.transforms.apply_trans(transform, coords / 1000) * 1000
        for row, xyz in zip(opm, aligned):
            row.update({f"candidate_mri_{point}_{axis}_mm": value
                        for axis, value in zip("xyz", xyz)})
    peaks = np.array([[row[f"candidate_mri_peak_{axis}_mm"] for axis in "xyz"] for row in opm])
    method_values = [row["method"] for row in opm]
    plot_projection(case, ref, peaks, method_values, (0, 2), output / f"{case}_overlay.png")
    if extra_views:
        for plane, suffix in (((0, 1), "xy"), ((1, 2), "yz")):
            plot_projection(case, ref, peaks, method_values, plane,
                            output / f"{case}_overlay_{suffix}.png")
    write_csv(output / f"{case}_opm_mri_candidate.csv", opm)


def plot_projection(case, ref, peaks, method_values, plane, output):
    x, y = plane
    methods = list(dict.fromkeys(method_values))
    figure, axes = plt.subplots((len(methods)+2)//3, 3, figsize=(11, 9), squeeze=False,
                                sharex=True, sharey=True, layout="constrained")
    extent = np.vstack((ref, peaks))
    for ax, method in zip(axes.flat, methods):
        points = peaks[np.array(method_values) == method]
        ax.scatter(points[:, x], points[:, y], color="#15818c", alpha=.45, s=13,
                   label=f"OPM peaks ({len(points)})")
        ax.scatter(ref[:, x], ref[:, y], color="#b35039", alpha=.62, s=13, marker="x",
                   label=f"SQUID Xfit ({len(ref)})")
        ax.set(title=method, xlim=(extent[:, x].min()-6, extent[:, x].max()+6),
               ylim=(extent[:, y].min()-6, extent[:, y].max()+6), aspect="equal")
        ax.grid(alpha=.19)
        ax.legend(fontsize=7, loc="lower right")
    for ax in list(axes.flat)[len(methods):]:
        ax.set_visible(False)
    figure.supxlabel(f"MRI {'XYZ'[x]} (mm)")
    figure.supylabel(f"MRI {'XYZ'[y]} (mm)")
    figure.suptitle(f"{case} | Exploratory MRI overlay of unpaired spikes\n"
                    "Candidate registration and point-sensor forward")
    figure.savefig(output, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baselines", "squid_points", "coreg", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--simnet", type=Path, help="Optional candidate SimNet point inventory")
    args = parser.parse_args()
    references = read_table(args.squid_points)
    cases = sorted({row["case"] for row in references})
    args.output.mkdir(parents=True)
    for case in cases:
        points = read_table(args.baselines / case / "opm_points.csv")
        if args.simnet:
            model_points = read_table(args.simnet / case / "opm_points.csv")
            aliases = {(row["event"], row["epoch_row"]) for row in points}
            if aliases != {(row["event"], row["epoch_row"]) for row in model_points}:
                raise ValueError(f"{case}: baseline and SimNet event inventories differ")
            points.extend(model_points)
        transform = head_to_mri(args.coreg / case / "opm/opm-candidate-trans.fif")
        if {row["case"] for row in points} != {case}:
            raise ValueError(f"{case}: OPM case mismatch")
        plot_case(case, points, [row for row in references if row["case"] == case],
                  transform, args.output)


if __name__ == "__main__":
    main()
