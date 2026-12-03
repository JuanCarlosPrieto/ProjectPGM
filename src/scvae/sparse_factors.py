"""Fit Gaussian factor analysis without forming a dense cells-by-genes matrix."""

import numpy as np
from scipy.linalg import qr


def factor_scores(train, test, n_factors, seed, max_iter=1000):
    """Spectral FA updates as in sklearn, using centered sparse matrix products.

    For diagonal uniqueness psi, the leading eigenpairs of the whitened sample
    covariance give the loadings. Update psi using the residual variance.
    """
    n, d = train.shape
    mean = train.mean(axis=0).A1
    var = np.maximum(train.power(2).mean(axis=0).A1 - mean**2, 0)
    rng = np.random.default_rng(seed)
    psi = np.ones(d)
    old_ll = -np.inf
    for iteration in range(1, max_iter + 1):
        scale = np.sqrt(psi)
        omega = rng.standard_normal((d, n_factors + 10)).astype("float32")
        # Range finder for centered X / sqrt(psi) and two power iterations.
        for power in range(3):
            right = (omega / scale[:, None]).astype("float32")
            sample = train @ right - mean @ right
            q = qr(sample, mode="economic", check_finite=False)[0]
            small = (train.T @ q - mean[:, None] * q.sum(0)) / (
                scale[:, None] * np.sqrt(n)
            )
            if power < 2:
                omega = qr(small, mode="economic", check_finite=False)[0]
        u, s, _ = np.linalg.svd(small, full_matrices=False)
        eig = s[:n_factors] ** 2
        loadings = u[:, :n_factors] * np.sqrt(np.maximum(eig - 1, 0)) * scale[:, None]
        ll = (
            -n
            / 2
            * (np.log(eig).sum() + (var / psi).sum() - eig.sum() + np.log(psi).sum())
        )
        if ll - old_ll < 0.01:
            break
        old_ll = ll
        psi = np.maximum(var - np.square(loadings).sum(axis=1), 1e-12)
    coeff = loadings / psi[:, None]
    projection = coeff @ np.linalg.inv(np.eye(n_factors) + loadings.T @ coeff)
    return (
        train @ projection - mean @ projection,
        test @ projection - mean @ projection,
        iteration,
    )
