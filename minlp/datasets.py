import numpy as np
from typing import Tuple

def make_wstar(d: int, s: int, mode: str = "e1", scale: float = 1.0, rng: np.random.Generator = None) -> np.ndarray:
    """
    Create a ground-truth vector w* in R^d.
    - mode="e1": w* = scale · e1
    - mode="flat": w* has s nonzeros, all equal to scale/√s on the first s coordinates
    """
    rng = np.random.default_rng() if rng is None else rng
    w = np.zeros(d, dtype=float)
    if mode == "e1":
        w[0] = scale
    elif mode == "flat":
        if s <= 0 or s > d:
            raise ValueError("For mode='flat', require 1 <= s <= d.")
        support = np.arange(s)  # deterministic support; change to rng.choice if you want random
        w_val = scale / np.sqrt(s)
        w[support] = w_val
    else:
        raise ValueError(f"Unknown mode '{mode}'. Expected 'e1' or 'flat'.")
    return w

def make_gaussian_design(n: int, d: int, rng: np.random.Generator = None) -> np.ndarray:
    """Return X ∈ R^{n×d} with i.i.d. N(0,1) entries."""
    rng = np.random.default_rng() if rng is None else rng
    X = rng.standard_normal(size=(n, d))
    return X

def make_observations(X: np.ndarray, wstar: np.ndarray, sigma: float, rng: np.random.Generator = None) -> np.ndarray:
    """Return y = X w* + ξ with ξ ~ N(0, σ^2 I_n)."""
    rng = np.random.default_rng() if rng is None else rng
    n = X.shape[0]
    noise = rng.normal(loc=0.0, scale=sigma, size=n)
    y = X @ wstar + noise
    return y
