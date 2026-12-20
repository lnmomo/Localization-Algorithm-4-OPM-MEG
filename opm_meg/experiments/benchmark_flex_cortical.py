"""Compare FLEX-AP search on proximity and cortical triangle graphs."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from scipy.sparse import coo_matrix, diags, identity

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.experiments.benchmark_flex_multisource import flex_map
from opm_meg.evaluation.benchmark_sources import figures, flex_setup, measure, plt, scores
from opm_meg.data.check_opm_inputs import audit
from opm_meg.evaluation.compare_squid_reference import compare
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.localization.localize_opm_baselines import point_row
from opm_meg.localization.localize_real import prepare_waveforms
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.data.prepare_squid_pairs import head_to_mri


def mesh_smoothing(source_spaces, alpha=.35):
    edges = []
    offset = 0
    for src in source_spaces:
        vertices = src["vertno"]
        if src["use_tris"] is None or not np.array_equal(vertices, np.unique(vertices)):
            raise ValueError("Expected a cortical triangle mesh and ordered source vertices")
        triangles = src["use_tris"]
        pairs = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        pairs = pairs[np.isin(pairs, vertices).all(axis=1)]
        edges.append(np.searchsorted(vertices, pairs) + offset)
        offset += len(vertices)
    pairs = np.concatenate(edges)
    pairs = np.unique(np.concatenate((pairs, pairs[:, ::-1])), axis=0)
    adjacency = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(offset, offset)).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    scale = diags(1 / np.sqrt(np.maximum(degree, 1)))
    smoothing = ((1 - alpha) * identity(offset) + alpha * scale @ adjacency @ scale).tocsr()
    return smoothing, int(len(pairs) // 2), int(np.count_nonzero(degree == 0))


def predict(waves, gain, xyz, mesh):
    gain = gain.astype(float) / np.median(np.linalg.norm(gain, axis=0))
    graph, levels, dictionary, _, _ = flex_setup(gain, xyz)
    mesh, mesh_levels, mesh_dictionary, _, _ = flex_setup(gain, xyz, smoothing=mesh)
    maps = {"FLEX-AP approx": [], "FLEX-AP cortical Q1": [], "FLEX-AP cortical Q2": []}
    for wave in waves:
        for (name, values), (smoothing, orders, fields, count) in zip(
            maps.items(), ((graph, levels, dictionary, 1), (mesh, mesh_levels, mesh_dictionary, 1),
                           (mesh, mesh_levels, mesh_dictionary, 2)), strict=True
        ):
            patches, _, _ = flex_map(fields, wave, smoothing, orders, len(xyz), count)
            source = patches[:, 0] if count == 1 else scores(
                patches @ np.linalg.lstsq(gain @ patches, wave, rcond=None)[0])
            values.append(source)
    return {name: np.stack(values) for name, values in maps.items()}


def case_benchmark(run, case, output, reference_rows):
    asset = run / "origin-simnet-assets-0" / case
    epochs_folder = run / "opm-input" / case
    coreg = run / "coreg-python-batch" / case
    inputs = dict(
        forward=run / "origin-fwd-0" / case / "opm-point-sphere-fwd.fif",
        assets=asset / "assets.npz", test=asset / "independent_test.npz",
        epochs=epochs_folder / "opm-spike-epo.fif",
        covariance=epochs_folder / "noise-qc/opm-baseline-cov.fif",
        opm_transform=coreg / "opm/opm-candidate-trans.fif",
        squid_transform=coreg / "squid/opm-candidate-trans.fif",
        reference=run / "reproduced/squid_dipoles.csv")
    hashes = {name: digest(path) for name, path in inputs.items()}
    archived = run / "origin-common-0" / case
    provenance = json.loads((archived / "provenance.json").read_text(encoding="utf-8"))
    if (provenance["test_sha256"], provenance["forward_sha256"]) != (hashes["test"], hashes["forward"]):
        raise ValueError(f"{case}: lead field or test set differs from the archived simulation")
    forward = mne.read_forward_solution(inputs["forward"], verbose="ERROR")
    fixed = mne.convert_forward_solution(forward, surf_ori=True, force_fixed=True,
                                         use_cps=False, verbose="ERROR")
    xyz = fixed["source_rr"] * 1000
    mesh, edges, isolated = mesh_smoothing(fixed["src"])
    with np.load(inputs["assets"]) as data:
        share, channels = data["share_cm2"], data["channel_names"].tolist()
        if not np.array_equal(data["xyz_mm"], xyz) or channels != fixed["sol"]["row_names"]:
            raise ValueError(f"{case}: source or channel order differs")
    with np.load(inputs["test"]) as data:
        waves, masks, snr = data["X"], data["P"].astype(bool), data["snr_db"]
    waves -= waves[:, :, :20].mean(axis=-1, keepdims=True)
    sim = predict(waves.astype(float) / 1e-12, fixed["sol"]["data"], xyz, mesh)
    with np.load(archived / "predictions.npz") as data:
        if not np.array_equal(sim["FLEX-AP approx"], data["FLEX-AP approx"]):
            raise ValueError(f"{case}: simulation control source maps differ")
    rows = [dict(case=case, sample=i, method=name, snr_db=snr[i], **measure(values, mask, xyz, share))
            for name, source_maps in sim.items()
            for i, (values, mask) in enumerate(zip(source_maps, masks, strict=True))]

    epochs = mne.read_epochs(inputs["epochs"], verbose="ERROR")
    covariance = mne.read_cov(inputs["covariance"], verbose="ERROR")
    audit(epochs, covariance, forward)
    waves, events = prepare_waveforms(epochs)
    gain = mne.pick_channels_forward(forward, include=epochs.ch_names, ordered=True,
                                     verbose="ERROR")["sol"]["data"]
    covariance = mne.pick_channels_cov(covariance, include=epochs.ch_names, ordered=True)
    covariance["data"] = covariance.data.astype(float, copy=False)
    whitener, channel_order = mne.cov.compute_whitener(covariance, epochs.info, rank="full", verbose="ERROR")
    if channel_order != epochs.ch_names or not np.array_equal(forward["source_rr"], fixed["source_rr"]):
        raise ValueError(f"{case}: whitened channel order or fixed source grid differs")
    # Match the real-data FLEX control's dominant orientation and sign per vertex.
    columns = (whitener @ gain).reshape(len(channel_order), len(xyz), 3).transpose(1, 0, 2)
    _, _, directions = np.linalg.svd(columns, full_matrices=False)
    dominant = directions[:, 0, :]
    sign = np.sign(dominant[np.arange(len(xyz)), np.argmax(np.abs(dominant), axis=1)])
    real = predict(whitener @ waves, np.einsum("ncd,nd->cn", columns, dominant * sign[:, None]), xyz, mesh)
    control = run / "origin-baselines-0" / case
    with np.load(control / "source_maps.npz") as data:
        if (not np.array_equal(real["FLEX-AP approx"], data["FLEX-AP approx"])
                or not np.array_equal(events, data["events"])):
            raise ValueError(f"{case}: real-data control source maps or events differ")
    points = [point_row(case, i, event, name, "head_mm", xyz, estimate)
              for name, source_maps in real.items()
              for i, (event, estimate) in enumerate(zip(events, source_maps, strict=True))]
    squid = mne.transforms.apply_trans(head_to_mri(inputs["squid_transform"]),
                                       coordinates(reference_rows, "") / 1000) * 1000
    trans = head_to_mri(inputs["opm_transform"])
    peak_clouds = {name: mne.transforms.apply_trans(trans, xyz[values.argmax(axis=1)] / 1000) * 1000
                   for name, values in real.items()}
    agreement = [dict(case=case, method=name, opm_points=len(cloud),
                      **compare(cloud, np.ones(len(cloud)), squid))
                 for name, cloud in peak_clouds.items()]
    output.mkdir()
    write_csv(output / "opm_points.csv", points)
    np.savez_compressed(output / "source_maps.npz", xyz_mm=xyz, events=events, **real)
    np.savez_compressed(output / "predictions.npz", **sim)
    figures(output, rows, {name: values[0] for name, values in sim.items()}, xyz, masks[0], 0)
    fig, axes = plt.subplots(1, len(peak_clouds), figsize=(12, 4), layout="constrained",
                             sharex=True, sharey=True)
    for ax, (name, cloud) in zip(axes, peak_clouds.items(), strict=True):
        ax.scatter(cloud[:, 0], cloud[:, 2], c="#237677", s=9, alpha=.55, label="OPM")
        ax.scatter(squid[:, 0], squid[:, 2], facecolors="none", edgecolors="#ad4a35", s=22, label="SQUID")
        ax.set(title=name, aspect="equal", xlabel="MRI X (mm)")
    axes[0].set_ylabel("MRI Z (mm)")
    axes[-1].legend()
    fig.suptitle(f"{case} · {len(events)} OPM spikes and {len(squid)} SQUID dipoles")
    fig.savefig(output / "opm_squid.png", dpi=155)
    plt.close(fig)
    (output / "provenance.json").write_text(json.dumps(dict(
        inputs=hashes, graph_edges=edges, isolated_vertices=isolated, source_vertices=len(xyz),
        diffusion_alpha=.35, diffusion_orders=list(range(7)) + [8], max_sweeps=10,
        script_sha256=digest(Path(__file__))), indent=2), encoding="utf-8")
    return rows, agreement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference = read_table(args.run / "reproduced/squid_dipoles.csv")
    args.output.mkdir(parents=True)
    all_rows, all_agreement = [], []
    for case in sorted({row["case"] for row in reference}):
        rows, agreement = case_benchmark(args.run, case, args.output / case,
                                         [row for row in reference if row["case"] == case])
        all_rows.extend(rows)
        all_agreement.extend(agreement)
        print(f"{case}: {len(rows)} simulated scores and {len(agreement)} real-data methods", flush=True)
    write_csv(args.output / "per_sample.csv", all_rows)
    write_csv(args.output / "squid_agreement.csv", all_agreement)


if __name__ == "__main__":
    main()
