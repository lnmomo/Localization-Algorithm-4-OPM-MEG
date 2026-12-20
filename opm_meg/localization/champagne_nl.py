"""Fixed-orientation Champagne with diagonal sensor noise learning."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csc_matrix


def fit(lead, signal, max_iter=60, tol=1e-6):
    """Return posterior source time courses and the marginal likelihood cost history.

    Uses the convex bounding updates in Cai et al. (2021), DOI
    10.1016/j.neuroimage.2020.117411, restricted to scalar source coefficients.
    """
    column_norm = np.linalg.norm(lead, axis=0)
    data_variance = np.mean(signal**2)
    if (not np.isfinite(column_norm).all() or np.any(column_norm <= 0)
            or not np.isfinite(data_variance) or data_variance <= 0):
        raise ValueError("Champagne-NL requires nonzero lead columns and finite sensor power")
    dictionary = lead / column_norm
    y = signal / np.sqrt(data_variance)
    n_sensors, n_times = y.shape
    identity = np.eye(n_sensors)
    gamma = np.full(dictionary.shape[1], n_sensors / (2 * dictionary.shape[1]))
    noise = np.maximum(np.mean(y**2, axis=1) / 2, 1e-10)
    costs = []
    for iteration in range(max_iter + 1):
        covariance = (dictionary * gamma) @ dictionary.T + np.diag(noise)
        factor = cho_factor(covariance)
        inverse = cho_solve(factor, identity)
        precision_data = inverse @ y
        source = gamma[:, None] * (dictionary.T @ precision_data)
        cost = (2 * np.log(np.diag(factor[0])).sum()
                + np.sum(y * precision_data) / n_times)
        costs.append(cost)
        if iteration == max_iter or (
            iteration > 0 and abs(costs[-2] - cost) <= tol * max(1, abs(costs[-2]))
        ):
            break
        curvature = np.sum(dictionary * (inverse @ dictionary), axis=0)
        residual = y - dictionary @ source
        gamma = np.maximum(np.sqrt(np.mean(source**2, axis=1) / curvature), 1e-10)
        noise = np.maximum(np.sqrt(np.mean(residual**2, axis=1) / inverse.diagonal()), 1e-10)
    return source * (np.sqrt(data_variance) / column_norm[:, None]), costs


def build_patch_basis(first_map, neighbors):
    """Build tapered bases around selected peaks above 10% of the first map peak."""
    peak_order = np.argsort(-first_map, kind="stable")
    eligible = first_map >= .1 * first_map.max()
    suppressed = np.zeros(len(first_map), dtype=bool)
    vertices = []
    for center in peak_order[eligible[peak_order]]:
        if suppressed[center]:
            continue
        patch = neighbors[center]
        vertices.append(patch)
        suppressed[patch] = True
    sizes = np.array([len(patch) for patch in vertices])
    weights = []
    for patch in vertices:
        # Neighbor lists are ordered by distance, with the center first.
        taper = np.linspace(1, .5, len(patch))
        weights.append(taper / taper.sum())
    return csc_matrix(
        (np.concatenate(weights), np.concatenate(vertices), np.r_[0, sizes.cumsum()]),
        shape=(len(first_map), len(vertices)),
    )


def fit_patches(lead, signal, first_map, neighbors):
    """Fit the second stage using an existing first-stage map."""
    basis = build_patch_basis(first_map, neighbors)
    second, _ = fit(lead @ basis, signal)
    return np.abs(basis @ second).sum(axis=1)


def two_stage(lead, signal, neighbors):
    first, _ = fit(lead, signal)
    first_map = np.abs(first).sum(axis=1)
    return first_map, fit_patches(lead, signal, first_map, neighbors)
