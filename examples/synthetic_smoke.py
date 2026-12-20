"""Exercise the inverse and model entry points on data generated in memory."""

import numpy as np
import torch

from opm_meg.evaluation.benchmark_sources import measure, min_norm, scores
from opm_meg.evaluation.compare_unpaired_opm_squid import spatial_statistics
from opm_meg.models.step23_model import SimNet


def main():
    rng = np.random.default_rng(42)
    positions = rng.uniform(-30, 30, (16, 3))
    lead = rng.normal(size=(64, len(positions)))
    lead /= np.linalg.norm(lead, axis=0)
    injected = 5
    wave = np.exp(-np.linspace(-3, 3, 100) ** 2)
    observed = np.outer(lead[:, injected], wave)
    mask = np.arange(len(positions)) == injected
    for name, inverse in min_norm(lead).items():
        row = measure(scores(inverse @ observed), mask, positions, np.ones(len(positions)))
        if row["peak_mm"] != 0.0:
            raise AssertionError(f"{name} did not recover the injected peak: {row}")
        print(f"{name}: peak error {row['peak_mm']:.1f} mm, Dice {row['dice']:.3f}")

    statistics = spatial_statistics(positions[:3], positions[[1, 0, 2]])
    np.testing.assert_allclose(statistics["energy_statistic_mm"], 0, atol=1e-12)

    net = SimNet(n_src=len(positions), n_feat=16, n_parcel=4).eval()
    with torch.inference_mode():
        prediction = net(torch.tensor(observed[None], dtype=torch.float32))
    shapes = {name: tuple(values.shape) for name, values in prediction.items()}
    if shapes != {"dist": (1, 16, 100), "centroid": (1, 3), "area": (1, 1), "latency": (1, 1)}:
        raise AssertionError(f"Unexpected output shapes: {shapes}")
    if not all(torch.isfinite(values).all() for values in prediction.values()):
        raise AssertionError("Non-finite SimNet output")
    print("SimNet output shapes and unpaired comparison passed.")


if __name__ == "__main__":
    main()
