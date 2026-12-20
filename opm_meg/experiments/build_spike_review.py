"""Build separate OPM and SQUID waveform galleries for cross-device event review."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from scipy.signal import butter, sosfiltfilt

from opm_meg.data.audit_squid_handoff import read_squid, write_csv
from opm_meg.evaluation.benchmark_sources import plt
from opm_meg.evaluation.plot_candidate_opm_squid import read_table


def draw_galleries(path, case, device, traces):
    with PdfPages(path) as pdf:
        for page, start in enumerate(range(0, len(traces), 12), start=1):
            fig, axes = plt.subplots(4, 3, figsize=(10, 9), sharex=True, sharey=True,
                                     layout="constrained")
            panels = traces[start:start + 12]
            for ax, (label, t, wave, fit_time) in zip(axes.flat, panels):
                baseline = (t >= -.250) & (t <= -.150)
                wave = wave - wave[:, baseline].mean(axis=1, keepdims=True)
                # Show the four channels with greatest peak-to-peak amplitude
                # near the marker, each scaled only for visual shape review.
                window = np.abs(t) <= .075
                strongest = np.argsort(np.ptp(wave[:, window], axis=1))[-4:]
                shown = wave[strongest]
                scale = np.maximum(np.abs(shown).max(axis=1), np.finfo(float).tiny)
                ax.plot(t * 1000, (shown / scale[:, None]).T, lw=.7, alpha=.7)
                ax.axvline(0, color="#333333", lw=.65)
                if fit_time is not None:
                    ax.axvline(fit_time, color="#ad4a35", lw=.7, linestyle="--")
                ax.set(title=label, ylim=(-1.12, 1.12))
                ax.grid(alpha=.16)
            for ax in list(axes.flat)[len(panels):]:
                ax.set_visible(False)
            fig.suptitle(f"{case} | {device} | review page {page}\n"
                         "Black: original marker. Dashed: candidate SQUID fit time.")
            fig.supxlabel("Time relative to marker (ms)")
            fig.supylabel("Normalized sensor waveform")
            pdf.savefig(fig)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "opm", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cases = json.loads((args.audit / "summary.json").read_text(encoding="utf-8"))
    markers = read_table(args.audit / "squid_markers.csv")
    args.output.mkdir(parents=True)
    index = []
    for record in cases:
        case = record["case"]
        raw = read_squid(Path(record["squid_fif"])).pick("mag", exclude="bads")
        rate = raw.info["sfreq"]
        sos = butter(4, (1, 80), btype="bandpass", fs=rate, output="sos")
        traces = []
        for row in (row for row in markers if row["case"] == case):
            sample = int(row["sample"])
            local = sample - raw.first_samp
            lo, hi = max(0, local - round(rate)), min(raw.n_times, local + round(rate) + 1)
            samples = np.arange(lo, hi)
            keep = np.abs(samples - local) <= round(.25 * rate)
            samples = samples[keep][::10]
            data = sosfiltfilt(sos, raw.get_data(start=lo, stop=hi), axis=1)[:, keep][:, ::10]
            label = f"EVL {row['marker_row']} ({row['label']})"
            fit = float(row["fit_minus_marker_ms"]) if row["fit_minus_marker_ms"] else None
            traces.append((label, (samples - local) / rate, data, fit))
            index.append(dict(case=case, device="SQUID", event=row["marker_row"], label=row["label"],
                              time_s=row["evl_seconds"], sample=sample,
                              candidate_xfit_row=row["tentative_bdip_row"],
                              gallery_page=(len(traces) - 1) // 12 + 1))
        draw_galleries(args.output / f"{case}_SQUID.pdf", case, "SQUID", traces)
        folder = args.opm / case
        epochs = mne.read_epochs(folder / "opm-spike-epo.fif", verbose="ERROR")
        times = epochs.times
        keep = np.abs(times) <= .250001
        wave = epochs.get_data()
        traces = []
        for row in read_table(folder / "events.csv"):
            if row["status"] != "kept":
                continue
            number = int(row["epoch_row"])
            if row["event"] != next(name for name, value in epochs.event_id.items()
                                     if value == epochs.events[number, 2]):
                raise ValueError(f"{case}: OPM event row mismatch")
            traces.append((row["event"], times[keep], wave[number][:, keep], None))
            index.append(dict(case=case, device="OPM", event=row["event"], label="",
                              time_s=row["recorded_seconds"], sample=row["sample"],
                              candidate_xfit_row="", gallery_page=(len(traces) - 1) // 12 + 1))
        draw_galleries(args.output / f"{case}_OPM.pdf", case, "OPM", traces)
        print(case, len(traces), flush=True)
    write_csv(args.output / "event_index.csv", index)
    (args.output / "review_sheet.csv").write_text(
        "case,shared_spike_type,opm_event,squid_evl_row,squid_xfit_row,reviewer,evidence,confirmed\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
