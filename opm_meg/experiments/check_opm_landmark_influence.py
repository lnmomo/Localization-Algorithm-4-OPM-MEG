"""Measure the influence of the left preauricular point on OPM registration."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from mne.io.constants import FIFF
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.compare_squid_reference import compare
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.data.prepare_squid_pairs import head_to_mri
from opm_meg.experiments.report_origin_benchmark import inventory

WEIGHTS = (1.0, 0.0, 10.0)


def landmark_qc(info, transform, scalp):
    dig = info["dig"]
    head = [point["r"] for point in dig if point["kind"] == FIFF.FIFFV_POINT_EXTRA]
    fid = {int(point["ident"]): point["r"] for point in dig if point["kind"] == FIFF.FIFFV_POINT_CARDINAL}
    if any(point["coord_frame"] != FIFF.FIFFV_COORD_HEAD for point in dig if point["kind"] in
           (FIFF.FIFFV_POINT_EXTRA, FIFF.FIFFV_POINT_CARDINAL)):
        raise ValueError("Expected landmarks and head shape in head coordinates")
    xyz = mne.transforms.apply_trans(transform, np.asarray(head)) * 1000
    distance = scalp.query(xyz)[0]
    row = dict(headshape_median_mm=float(np.median(distance)),
               headshape_p90_mm=float(np.quantile(distance, .9)))
    for label, ident in (("lpa", 1), ("nasion", 2), ("rpa", 3)):
        pos = mne.transforms.apply_trans(transform, fid[ident]) * 1000
        row[f"{label}_to_surface_mm"] = float(scalp.query(pos)[0])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run = args.run
    reference = run / "reproduced/squid_dipoles.csv"
    comparison = run / "origin-agreement-all/per_case.csv"
    cases = read_table(reference)
    archive = inventory(comparison, "offset_local_z_mm", {})
    files = {reference, comparison, Path(__file__)}
    args.output.mkdir(parents=True)
    qc, scores = [], []
    for case in sorted({r["case"] for r in cases}):
        coreg = run / "coreg-python-batch" / case
        folder = coreg / "opm"
        inputs = [folder / "coreg_summary.json", folder / "opm-candidate-trans.fif",
                  coreg / "squid/opm-candidate-trans.fif"]
        metadata = json.loads(inputs[0].read_text(encoding="utf-8"))
        subject = Path(metadata["t1"]).parent.parent.name
        mesh = folder / subject / "bem/outer_skin.surf"
        epochs = run / "opm-input" / case / "opm-spike-epo.fif"
        point_files = [run / arm / case / "opm_points.csv"
                       for arm in ("origin-baselines-0", "origin-simnet-results-0")]
        files.update((*inputs, mesh, epochs, *point_files, folder / subject / "mri/transforms/talairach.xfm"))
        info = mne.read_epochs(epochs, preload=False, verbose="ERROR").info
        original, squid = map(head_to_mri, inputs[1:])
        ref = mne.transforms.apply_trans(squid, coordinates([r for r in cases if r["case"] == case], "")
                                        / 1000) * 1000
        scalp = cKDTree(mne.read_surface(mesh, verbose="ERROR")[0])
        points = group_events([r for file in point_files for r in read_table(file)], case)
        if len(points) != 11 or any(group.keys() != points["MNE"].keys() for group in points.values()):
            raise ValueError(f"{case}: inconsistent method/event inventory")
        xyz = {method: coordinates(group.values(), "peak_") / 1000 for method, group in points.items()}
        baseline = {}
        out = args.output / case
        out.mkdir()
        for weight in WEIGHTS:
            fit = mne.coreg.Coregistration(info, subject, folder, fiducials="estimated")
            fit.fit_fiducials(verbose="ERROR")
            fit.fit_icp(n_iterations=30, nasion_weight=2, lpa_weight=weight, verbose="ERROR")
            if weight == 1 and not np.allclose(fit.trans["trans"], original["trans"], rtol=0, atol=1e-7):
                raise ValueError(f"{case}: epoch geometry does not reproduce the archived raw-FIF fit")
            mne.write_trans(out / f"lpa-{weight:g}-trans.fif", fit.trans, verbose="ERROR")
            delta = fit.trans["trans"] @ np.linalg.inv(original["trans"])
            qc.append(dict(case=case, lpa_weight=weight,
                           change_rotation_deg=float(np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude())),
                           **landmark_qc(info, fit.trans, scalp)))
            for method, cloud in xyz.items():
                positions = mne.transforms.apply_trans(fit.trans, cloud) * 1000
                score = compare(positions, np.ones(len(cloud)), ref)
                if weight == 1:
                    recorded = float(archive[case, 0, method]["wasserstein_mm"])
                    if not np.isclose(recorded, score["wasserstein_mm"], atol=1e-4, rtol=0):
                        raise ValueError(f"{case}/{method}: control distance differs")
                    baseline[method] = positions, score["wasserstein_mm"]
                before, distance = baseline[method]
                scores.append(dict(case=case, method=method, lpa_weight=weight, opm_points=len(cloud),
                                   median_peak_shift_mm=float(np.median(np.linalg.norm(positions-before, axis=1))),
                                   wasserstein_change_mm=score["wasserstein_mm"] - distance, **score))
        print(case, flush=True)
    write_csv(args.output / "registration_qc.csv", qc)
    write_csv(args.output / "squid_agreement.csv", scores)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    for ax, case in zip(axes, sorted({r["case"] for r in qc}), strict=True):
        items = [r for r in scores if r["case"] == case]
        for method in dict.fromkeys(r["method"] for r in items):
            rows = sorted((r for r in items if r["method"] == method), key=lambda r: r["lpa_weight"])
            ax.plot(range(len(rows)), [r["wasserstein_change_mm"] for r in rows], marker="o", label=method)
        ax.axhline(0, color="#777777", lw=.7)
        ax.set(title=case, xticks=[0, 1, 2], xticklabels=["0", "1", "10"])
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=7, bbox_to_anchor=(1, 1), loc="upper left")
    fig.supxlabel("Left preauricular landmark weight during ICP")
    fig.supylabel("Change in distance to SQUID (mm)")
    fig.suptitle("Registration sensitivity with fixed source estimates")
    fig.savefig(args.output / "landmark_agreement.png", dpi=155)
    plt.close(fig)
    (args.output / "provenance.json").write_text(json.dumps(dict(
        weights=WEIGHTS, mne_version=mne.__version__,
        inputs={str(path): digest(path) for path in sorted(files)}), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
