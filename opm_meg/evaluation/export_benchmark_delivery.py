"""Export and cross-check the zero-offset comparison for the three patient geometries."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from mne.transforms import apply_trans

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import figures, measure
from opm_meg.evaluation.compare_squid_reference import compare
from opm_meg.evaluation.compare_unpaired_opm_squid import coordinates, group_events
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.evaluation.plot_candidate_opm_squid import plot_case, read_table
from opm_meg.data.prepare_squid_pairs import head_to_mri
from opm_meg.experiments.report_origin_benchmark import inventory

SIZES = {"EPNC-009": (81, 73), "EPNC-012": (102, 58), "EPNC-025": (231, 46)}
ALIASES = {"SimNet-on": "SimNet EMD-on", "SimNet-off": "SimNet EMD-off"}
METHODS = {"MNE", "dSPM", "sLORETA", "eLORETA", "LCMV", "SBL", "FLEX-AP approx",
           "Champagne-NL", "TS-Champagne-NL adaptation", *ALIASES.values()}


def simulation(run, case, output, use, median_snr_example):
    common = run / "origin-common-0" / case
    assets = run / "origin-simnet-assets-0" / case
    meta = json.loads(use(common / "provenance.json").read_text(encoding="utf-8"))
    if (digest(use(assets / "independent_test.npz")) != meta["test_sha256"]
            or digest(use(run / "origin-fwd-0" / case / "opm-point-sphere-fwd.fif")) != meta["forward_sha256"]):
        raise ValueError(f"{case}: archived test or forward fingerprint differs")
    saved = read_table(use(common / "per_sample.csv"))
    indexed = {(ALIASES.get(row["method"], row["method"]), int(row["sample"])): row for row in saved}
    expected = {(method, i) for method in METHODS for i in range(200)}
    if len(saved) != len(expected) or indexed.keys() != expected:
        raise ValueError(f"{case}: sample/method inventory differs")
    with np.load(use(assets / "assets.npz")) as asset, np.load(assets / "independent_test.npz") as test:
        xyz, share, masks, snr = asset["xyz_mm"], asset["share_cm2"], test["P"].astype(bool), test["snr_db"]
    selected = int(np.argmin(np.abs(snr - np.median(snr)))) if median_snr_example else 0
    rows, summaries, example = [], [], {}
    with np.load(use(common / "predictions.npz")) as maps:
        for source, estimates in maps.items():
            method = ALIASES.get(source, source)
            scores = []
            for i, (values, mask) in enumerate(zip(estimates, masks, strict=True)):
                actual = measure(values, mask, xyz, share)
                reference = indexed[method, i]
                if (reference["case"] != case or not np.isclose(float(reference["snr_db"]), snr[i])
                        or any(not np.isclose(value, float(reference[field]), rtol=0, atol=1e-8)
                               for field, value in actual.items())):
                    raise ValueError(f"{case}/{method}/{i}: source map scores differ from archive")
                rows.append(dict(case=case, sample=i, method=method, snr_db=snr[i], **actual))
                scores.append(actual)
            summaries.append(dict(case=case, method=method, simulated_samples=len(scores),
                                  **{f"median_{key}": float(np.median([score[key] for score in scores]))
                                     for key in scores[0]}))
            example[method] = estimates[selected]
    if len(rows) != len(expected):
        raise ValueError(f"{case}: missing source maps")
    figures(output, rows, example, xyz, masks[selected], selected, sample_labels=median_snr_example)
    selection = dict(case=case, sample=selected, snr_db=float(snr[selected]),
                     true_area_cm2=float(share[masks[selected]].sum()))
    return rows, summaries, meta, selection


def real(run, case, output, references, archive, sim_meta, use, extra_views):
    sources = [run / folder / case for folder in ("origin-baselines-0", "origin-simnet-results-0")]
    metadata = [json.loads(use(path / "summary.json").read_text(encoding="utf-8")) for path in sources]
    baseline, simnet = metadata
    if (baseline["inputs"]["forward"]["sha256"] != sim_meta["forward_sha256"]
            or baseline["inputs"]["epochs"]["sha256"] != simnet["epochs_sha256"]
            or any(checkpoint != simnet["methods"][ALIASES[method]]["checkpoint_sha256"]
                   for method, checkpoint in sim_meta["checkpoints"].items())):
        raise ValueError(f"{case}: simulation and real results have inconsistent inputs")
    case_input = run / "opm-input" / case
    for key, filename in (("epochs", "opm-spike-epo.fif"),
                          ("covariance", "noise-qc/opm-baseline-cov.fif")):
        if digest(use(case_input / filename)) != baseline["inputs"][key]["sha256"]:
            raise ValueError(f"{case}: {key} fingerprint differs")
    rows = [row for path in sources for row in read_table(use(path / "opm_points.csv"))]
    groups = group_events(rows, case)
    if groups.keys() != METHODS or any(set(group) != set(groups["MNE"]) for group in groups.values()):
        raise ValueError(f"{case}: OPM method or event inventory differs")
    coreg = run / "coreg-python-batch" / case
    opm, squid = (head_to_mri(use(coreg / device / "opm-candidate-trans.fif"))
                  for device in ("opm", "squid"))
    ref = apply_trans(squid, coordinates(references, "") / 1000) * 1000
    if (len(groups["MNE"]), len(ref)) != SIZES[case]:
        raise ValueError(f"{case}: unexpected OPM/SQUID sample counts")
    plot_refs = [dict(row, **{f"candidate_mri_{axis}_mm": value
                             for axis, value in zip("xyz", xyz, strict=True)})
                 for row, xyz in zip(references, ref, strict=True)]
    write_csv(output / "squid_reference_mri.csv", plot_refs)
    peak, centroid, concentration = [], [], []
    for method, events in groups.items():
        for field, results in (("peak", peak), ("centroid", centroid)):
            xyz = apply_trans(opm, coordinates(events.values(), f"{field}_") / 1000) * 1000
            score = compare(xyz, np.ones(len(xyz)), ref)
            if field == "peak":
                _, counts = np.unique(xyz, axis=0, return_counts=True)
                concentration.append(dict(case=case, method=method, opm_events=len(xyz),
                                          unique_peaks=len(counts), modal_peak_events=int(counts.max()),
                                          modal_peak_fraction=float(counts.max()/len(xyz))))
                previous = archive[case, 0, method]
                if any(not np.isclose(value, float(previous[name]), rtol=0, atol=1e-7)
                       for name, value in score.items()):
                    raise ValueError(f"{case}/{method}: SQUID agreement differs from archive")
            results.append(dict(case=case, method=method, opm_points=len(xyz), **score))
    plot_case(case, rows, plot_refs, opm, output, extra_views=extra_views)
    return peak, centroid, concentration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extra-views", action="store_true", help="Also export XY and YZ projections")
    parser.add_argument("--median-snr-example", action="store_true",
                        help="Illustrate the sample nearest each case's median signal-to-noise ratio")
    args = parser.parse_args()
    files = {Path(__file__)}

    def use(path):
        files.add(path.resolve())
        return path

    archive = inventory(use(args.run / "origin-agreement-all/per_case.csv"), "offset_local_z_mm", {})
    references = read_table(use(args.run / "reproduced/squid_dipoles.csv"))
    if {row["case"] for row in references} != SIZES.keys():
        raise ValueError("SQUID reference case inventory differs")
    args.output.mkdir(parents=True)
    samples, summaries, peak, centroid, concentration = [], [], [], [], []
    examples = []
    for case in SIZES:
        output = args.output / case
        output.mkdir()
        per_sample, per_case, sim_meta, example = simulation(
            args.run, case, output, use, args.median_snr_example)
        examples.append(example)
        peaks, centroids, counts = real(args.run, case, output,
                                        [row for row in references if row["case"] == case],
                                        archive, sim_meta, use, args.extra_views)
        samples.extend(per_sample)
        summaries.extend(per_case)
        peak.extend(peaks)
        centroid.extend(centroids)
        concentration.extend(counts)
        print(f"{case}: {len(per_sample)} simulation rows, {len(peaks)} real method rows", flush=True)
    for name, rows in (("simulation_per_sample", samples), ("simulation_per_case", summaries),
                       ("squid_peak_agreement", peak), ("squid_centroid_agreement", centroid),
                       ("opm_peak_concentration", concentration)):
        write_csv(args.output / f"{name}.csv", rows)
    if args.median_snr_example:
        write_csv(args.output / "example_samples.csv", examples)
    (args.output / "manifest.json").write_text(json.dumps(dict(
        geometry="candidate spherical forward, FIF origin, separate head-to-MRI ICP transforms",
        units="FreeSurfer surface RAS mm for SQUID agreement",
        event_pairing="case only", sizes_by_case=SIZES, simulation_rows=len(samples),
        outputs={str(path.relative_to(args.output)): digest(path) for path in sorted(args.output.rglob("*"))
                 if path.is_file()},
        inputs={str(path.resolve()): digest(path) for path in sorted(files)}), indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
