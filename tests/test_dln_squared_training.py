# tests/test_dln_squared_training.py
import numpy as np
import pytest

try:
    import cupy as cp
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False

from minlp.solvers_dln_squared import fit_dln_squared_gd

@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_training_reduces_residual(backend):
    if backend == "cuda" and not HAS_CUPY:
        pytest.skip("CuPy not available; skipping CUDA backend test.")

    rng = np.random.default_rng(123)
    n, d = 80, 120
    X = rng.standard_normal((n, d)).astype(np.float32, order="F")
    # Create a noiseless target: y = X w*
    w_star = np.zeros(d, dtype=np.float32); w_star[:3] = [1.5, -0.7, 0.9]
    y = X @ w_star

    # Run GD (device is controlled by flag)
    beta_hat, info = fit_dln_squared_gd(
        X, y,
        alpha=1e-3,              # small alpha (rich-like)
        lr=None,                 # use heuristic
        max_epochs=20000,
        tol_abs=1e-7, tol_rel=1e-7,
        device=("cuda" if backend == "cuda" else "cpu"),
        dtype="float32",
        verbose=False,
    )

    # Check residual small
    res = np.linalg.norm(X @ beta_hat - y)
    assert res < 1e-3, f"Final residual too large: {res:.3e} (status={info['status']})"

