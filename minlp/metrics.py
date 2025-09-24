from typing import Dict
import numpy as np

def l_r_norm(w: np.ndarray, r: float) -> float:
    """Compute the ℓ_r norm (r >= 1)."""
    if r == np.inf:
        return float(np.max(np.abs(w)))
    if r < 1:
        raise ValueError("r must be >= 1 for a norm.")
    return float(np.linalg.norm(w, ord=r))

def test_mse(w_hat: np.ndarray, w_star: np.ndarray, sigma: float, n_test: int = 10000,
             rng: np.random.Generator = None) -> float:
    """
    Monte Carlo estimate of test MSE under the same Gaussian design/noise model:
        x ~ N(0,I_d), ξ ~ N(0, σ^2),
        y = x·w* + ξ,
        ŷ = x·w_hat,
        MSE = E[(ŷ - y)^2].
    """
    rng = np.random.default_rng() if rng is None else rng
    d = w_hat.shape[0]
    X_test = rng.standard_normal(size=(n_test, d))
    noise = rng.normal(loc=0.0, scale=sigma, size=n_test)
    y_test = X_test @ w_star + noise
    y_pred = X_test @ w_hat
    mse = float(np.mean((y_pred - y_test) ** 2))
    return mse

def population_test_mse(w_hat: np.ndarray, w_star: np.ndarray, sigma: float) -> float:
    """Exact population test MSE for isotropic Gaussian features."""
    delta = w_hat - w_star
    return float(delta @ delta + sigma**2)

def train_residual_norm(X: np.ndarray, y: np.ndarray, w_hat: np.ndarray) -> float:
    """Compute ||X w_hat - y||_2 (should be ~ 0 for exact interpolation)."""
    r = X @ w_hat - y
    return float(np.linalg.norm(r))


