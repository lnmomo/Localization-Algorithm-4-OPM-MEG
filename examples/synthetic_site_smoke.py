"""Create a temporary 64-channel FIF and run the independent site signal stages."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import mne
import numpy as np


def main():
    rng = np.random.default_rng(42)
    sampling_rate = 1000
    time = np.arange(12 * sampling_rate) / sampling_rate
    event_seconds = (2.0, 5.0, 8.0)
    wave = rng.normal(0, 30e-15, (64, len(time)))
    wave += 150e-15 * np.sin(2 * np.pi * 50 * time)
    for second in event_seconds:
        wave += np.outer(np.linspace(30e-15, 280e-15, 64),
                         np.exp(-0.5 * ((time - second) / 0.015) ** 2))
    info = mne.create_info([f"OPM{i:02}" for i in range(64)], sampling_rate, "mag")
    raw = mne.io.RawArray(wave, info, first_samp=1200, verbose="ERROR")

    with TemporaryDirectory(prefix="opm-site-") as temporary:
        folder = Path(temporary)
        raw.save(folder / "example_raw.fif", verbose="ERROR")
        with (folder / "events.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("name", "onset_s"))
            writer.writerows(("synthetic_spike", second) for second in event_seconds)
        config = folder / "subjects.yaml"
        config.write_text("subjects:\n  example:\n    raw: example_raw.fif\n", encoding="utf-8")
        env = dict(os.environ, OPM_SITE_CONFIG=str(config))
        cmd = [sys.executable, "-m", "opm_meg.data.site.prep_site", "--subject", "example",
               "--only", "p1,p2,p6,p7"]
        result = subprocess.run(cmd, env=env)
        result.check_returncode()
        path = folder / "spike_epochs"
        epochs = mne.read_epochs(path / "example_spikes-epo.fif", verbose="ERROR")
        if epochs.get_data().shape != (3, 64, 161):
            raise AssertionError("Unexpected epoch dimensions")
        cov = mne.read_cov(path / "noise/noise_cov-baseline-shrunk.fif", verbose="ERROR")
        if cov.ch_names != epochs.ch_names or np.linalg.eigvalsh(cov.data).min() <= 0:
            raise AssertionError("Invalid covariance or mismatched channels")
        clean = mne.io.read_raw_fif(folder / "example_clean_raw.fif", verbose="ERROR")
        np.testing.assert_array_equal(epochs.events[:, 0] - clean.first_samp,
                                      200 * np.asarray(event_seconds, dtype=int))
        samples = clean.get_data()[0, 200:-200]
        seconds = np.arange(len(samples)) / clean.info["sfreq"]
        line_amplitude = 2 * abs(samples @ np.exp(-2j * np.pi * 50 * seconds)) / len(samples)
        if line_amplitude >= 15e-15:
            raise AssertionError("50 Hz tone was not sufficiently suppressed")
        qc = json.loads((folder / "prep/qc_example.json").read_text(encoding="utf-8"))
        if qc["checks"]["events"]["n"] != len(event_seconds) or qc["verdict"] != "warn":
            raise AssertionError("Unexpected QC result for a run without geometry")
        subprocess.run(cmd, env=env, check=True)
        subprocess.run(
            [sys.executable, "-m", "opm_meg.data.site.prep_all", "--stages", "p1,p2,p6,p7",
             "--summary", str(folder / "batch.json")], env=env, check=True)
        batch = json.loads((folder / "batch.json").read_text(encoding="utf-8"))
        if len(batch) != 1 or batch[0]["rc"] != 0:
            raise AssertionError("Unexpected batch summary")
        print("Synthetic site preprocessing passed.")


if __name__ == "__main__":
    main()
