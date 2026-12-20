"""Score complete simulated source distributions on the three patient grids."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from opm_meg.data.audit_squid_handoff import write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.models.evaluate_candidate_simnet import digest
from opm_meg.evaluation.plot_candidate_opm_squid import read_table
from opm_meg.evaluation.score_source_transport import transport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rows, summaries, ablations = [], [], []
    files = {Path(__file__), Path(__file__).parents[1] / "evaluation" / "score_source_transport.py"}
    for case in ("EPNC-009", "EPNC-012", "EPNC-025"):
        nominal = args.run / "origin-common-0" / case
        assets = args.run / "origin-simnet-assets-0" / case
        test, grid = assets / "independent_test.npz", assets / "assets.npz"
        maps, provenance = nominal / "predictions.npz", nominal / "provenance.json"
        files.update((test, grid, maps, provenance, nominal / "per_sample.csv"))
        meta = json.loads(provenance.read_text(encoding="utf-8"))
        if digest(test) != meta["test_sha256"]:
            raise ValueError(f"{case}: simulation truth file differs from provenance")
        with np.load(test) as data, np.load(grid) as space:
            masks = data["P"].astype(bool)
            xyz, share = space["xyz_mm"], space["share_cm2"]
        if masks.shape != (200, len(xyz)) or not masks.any(axis=1).all() or not (share > 0).all():
            raise ValueError(f"{case}: invalid truth or grid")
        cost = cdist(xyz, xyz)
        table = read_table(nominal / "per_sample.csv")
        keyed = {(r["method"], int(r["sample"])): r for r in table}
        scores = {}
        with np.load(maps) as data:
            if len(data.files) != 11 or len(table) != 2200 or set(keyed) != {
                    (method, i) for method in data.files for i in range(200)}:
                raise ValueError(f"{case}: method/sample inventory differs")
            for method, values in data.items():
                if (values.shape != masks.shape or not np.isfinite(values).all()
                        or np.any(values < 0) or np.any(values.sum(axis=1) <= 0)):
                    raise ValueError(f"{case}/{method}: invalid map")
                scores[method] = []
                for i, (mask, prediction) in enumerate(zip(masks, values, strict=True)):
                    value = transport(cost[mask], share[mask], prediction * share)
                    peak = float(keyed[method, i]["peak_mm"])
                    rows.append(dict(case=case, sample=i, method=method, transport_mm=value, peak_mm=peak))
                    scores[method].append(value)
                summaries.append(dict(case=case, method=method, samples=len(values),
                                      median_transport_mm=float(np.median(scores[method]))))
        diff = np.array(scores["SimNet-on"]) - np.array(scores["SimNet-off"])
        ablations.append(dict(case=case, n=len(diff), median_delta_mm=float(np.median(diff)),
                              improved_samples=int(np.count_nonzero(diff < 0))))
        print(case, len(scores), flush=True)
    write_csv(args.output / "per_sample.csv", rows)
    write_csv(args.output / "per_case.csv", summaries)
    write_csv(args.output / "emd_ablation.csv", ablations)
    cases = list(dict.fromkeys(r["case"] for r in summaries))
    methods = list(dict.fromkeys(r["method"] for r in summaries))
    fig, axes = plt.subplots(1, len(cases), figsize=(13, 5), sharey=True, layout="constrained")
    for ax, case in zip(axes, cases, strict=True):
        ax.boxplot([[r["transport_mm"] for r in rows if r["case"] == case and r["method"] == name]
                    for name in methods], tick_labels=methods, orientation="horizontal")
        ax.set(title=case)
        ax.grid(axis="x", alpha=.22)
    axes[0].invert_yaxis()
    fig.supxlabel("Full source-map transport to simulated truth (mm)")
    fig.savefig(args.output / "transport_by_case.png", dpi=155)
    plt.close(fig)
    (args.output / "provenance.json").write_text(json.dumps(
        {str(path): digest(path) for path in sorted(files)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
