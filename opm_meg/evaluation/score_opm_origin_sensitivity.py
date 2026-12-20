"""Score changes in patient-level SQUID agreement under OPM modeling and channel choices."""

import argparse
from pathlib import Path

import numpy as np
import mne
from mne.transforms import apply_trans

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.experiments.compare_opm_conductors import compare as paired_shifts
from opm_meg.evaluation.compare_squid_reference import compare
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.data.prepare_squid_pairs import head_to_mri


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-simnet", action="store_true")
    condition = parser.add_mutually_exclusive_group()
    condition.add_argument("--compare-native-coil", action="store_true",
                        help="Compare the point magnetometer and native FIF 3024 definitions at zero offset")
    condition.add_argument("--compare-noise-omit", action="store_true",
                           help="Compare all channels with the QC-reviewed subset")
    condition.add_argument("--zero-only", action="store_true",
                           help="Score just the unshifted primary benchmark")
    parser.add_argument("--noise-omit-folder", default="opm-baseline-noise-omit",
                        help="Subdirectory of the run with QC-reviewed baseline results")
    args = parser.parse_args()
    if (args.compare_native_coil or args.compare_noise_omit) and args.include_simnet:
        parser.error("Coil and channel comparisons have classical method outputs only")
    ref = read_table(args.run / "reproduced/squid_dipoles.csv")
    output, forwards = [], []
    conditions = [("point", 0, "origin-baselines-0", "origin-fwd-0", "opm-point-sphere-fwd.fif")]
    if args.compare_native_coil:
        conditions.append(("fiff3024", 0, "native-3024-baselines", "native-3024-forward",
                           "opm-fiff3024-sphere-fwd.fif"))
    elif args.compare_noise_omit:
        conditions.append(("point", 0, args.noise_omit_folder, "origin-fwd-0",
                           "opm-point-sphere-fwd.fif"))
    elif not args.zero_only:
        conditions.extend(("point", offset, f"origin-baselines-{offset}", f"origin-fwd-{offset}",
                           "opm-point-sphere-fwd.fif") for offset in (-6, 6))
    for case in sorted({row["case"] for row in ref}):
        coreg = args.run / "coreg-python-batch" / case
        transforms = {device: head_to_mri(coreg / device / "opm-candidate-trans.fif")
                      for device in ("opm", "squid")}
        reference = apply_trans(transforms["squid"], coordinates(
            [row for row in ref if row["case"] == case], "") / 1000) * 1000
        nominal = args.run / "origin-baselines-0" / case
        nominal_simnet = args.run / "origin-simnet-results-0" / case
        baseline = {}
        forward_zero = mne.read_forward_solution(
            args.run / "origin-fwd-0" / case / "opm-point-sphere-fwd.fif", verbose="ERROR")
        for coil, offset, inverse_folder, forward_folder, name in conditions:
            candidate = args.run / inverse_folder / case
            if candidate != nominal:
                paired_shifts(nominal, candidate, channel_subset=args.compare_noise_omit)
            forward = mne.read_forward_solution(
                args.run / forward_folder / case / name, verbose="ERROR")
            if (forward["sol"]["row_names"] != forward_zero["sol"]["row_names"]
                    or not np.array_equal(forward["source_rr"], forward_zero["source_rr"])):
                raise ValueError(f"{case}: forward source or channel order changed")
            old, new = forward_zero["sol"]["data"], forward["sol"]["data"]
            forwards.append(dict(case=case, coil_model=coil, offset_local_z_mm=offset,
                                 relative_gain_matrix_change=float(np.linalg.norm(new-old) / np.linalg.norm(old))))
            groups = group_events(read_table(candidate / "opm_points.csv"), case)
            if args.include_simnet:
                model_path = args.run / f"origin-simnet-results-{offset}" / case
                if offset:
                    paired_shifts(nominal_simnet, model_path, simnet=True)
                model_groups = group_events(read_table(model_path / "opm_points.csv"), case)
                events = next(iter(groups.values())).keys()
                if (groups.keys() & model_groups.keys() or len(model_groups) != 2
                        or any(group.keys() != events for group in model_groups.values())):
                    raise ValueError(f"{case}: SimNet method or event inventory differs")
                groups.update(model_groups)
            for method, events in groups.items():
                xyz = apply_trans(transforms["opm"], coordinates(events.values(), "peak_") / 1000) * 1000
                score = compare(xyz, np.ones(len(xyz)), reference)
                if candidate == nominal:
                    baseline[method] = score["wasserstein_mm"]
                output.append(dict(case=case, method=method, condition=inverse_folder,
                                   coil_model=coil, offset_local_z_mm=offset,
                                   opm_points=len(xyz), **score,
                                   change_wasserstein_mm=score["wasserstein_mm"] - baseline[method]))
    args.output.mkdir(parents=True)
    write_csv(args.output / "per_case.csv", output)
    write_csv(args.output / "forward_changes.csv", forwards)
    cases = list(dict.fromkeys(row["case"] for row in output))
    fig, axes = plt.subplots(1, len(cases), figsize=(13, 5), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for ax, case in zip(axes.flat, cases, strict=True):
        rows = [row for row in output if row["case"] == case]
        x_field = "offset_local_z_mm"
        if args.compare_native_coil:
            x_field = "coil_model"
        elif args.compare_noise_omit:
            x_field = "condition"
        for method in dict.fromkeys(row["method"] for row in rows):
            items = sorted((row for row in rows if row["method"] == method),
                           key=lambda row: row["offset_local_z_mm"])
            ax.plot([row[x_field] for row in items],
                    [row["change_wasserstein_mm"] for row in items], marker="o", label=method)
        ax.set(title=case)
        if args.compare_native_coil:
            ax.set_xticks([0, 1], ["Point", "FIF 3024"])
        elif args.compare_noise_omit:
            ax.set_xticks([0, 1], ["All channels", "QC subset"])
        else:
            ax.set_xticks([-6, 0, 6])
        ax.axhline(0, color="#777777", linewidth=.7)
        ax.grid(alpha=.2)
    axes[0,-1].legend(fontsize=8, bbox_to_anchor=(1, 1), loc="upper left")
    xlabel, title, filename = ("Sensor origin offset along local Z (mm)",
                              "Sensitivity to the location of the OPM sensing center", "origin_agreement.png")
    if args.compare_native_coil:
        xlabel, title, filename = ("Software coil definition",
                                  "Sensitivity to the software coil definition", "coil_agreement.png")
    elif args.compare_noise_omit:
        xlabel, title, filename = ("OPM channel selection",
                                  "Sensitivity to excluding channels flagged by baseline noise QC",
                                  "noise_agreement.png")
    fig.supxlabel(xlabel)
    fig.supylabel("Change in Wasserstein distance to SQUID (mm)")
    fig.suptitle(title)
    fig.savefig(args.output / filename, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
