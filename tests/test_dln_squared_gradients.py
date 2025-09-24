# tests/test_dln_squared_gradients.py
import os
import math
import numpy as np
import pytest

# Try CuPy (optional GPU tests)
try:
    import cupy as cp
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False

from minlp.solvers_dln_squared import (
    dln_squared_loss, dln_squared_param_grads
)

def finite_diff_coord(loss_fn, X, y, w_plus, w_minus, idx, which, eps):
    """
    Central finite difference for one coordinate 'idx' of 'which' in {'w_plus','w_minus'}.
    Performs the FD in the same backend (numpy or cupy) as inputs.
    """
    xp = cp if (HAS_CUPY and isinstance(X, cp.ndarray)) else np
    # Work on copies
    w_p_up   = w_plus.copy()
    w_p_down = w_plus.copy()
    w_m_up   = w_minus.copy()
    w_m_down = w_minus.copy()

    if which == "w_plus":
        w_p_up[idx]   += eps
        w_p_down[idx] -= eps
    elif which == "w_minus":
        w_m_up[idx]   += eps
        w_m_down[idx] -= eps
    else:
        raise ValueError("which must be 'w_plus' or 'w_minus'")

    f_up   = loss_fn(X, y, w_p_up,   w_m_up)
    f_down = loss_fn(X, y, w_p_down, w_m_down)
    return (f_up - f_down) / (2.0 * eps)

@pytest.mark.parametrize("dtype,eps,rtol", [
    ("float64", 1e-6, 3e-4),
    ("float32", 1e-3, 1e-2),
])
@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_param_gradients_match_finite_differences(dtype, eps, rtol, backend):
    if backend == "cuda" and not HAS_CUPY:
        pytest.skip("CuPy not available; skipping CUDA backend test.")

    xp = cp if (backend == "cuda") else np
    dt = xp.float64 if dtype == "float64" else xp.float32

    rng = np.random.default_rng(0)
    n, d = 64, 128

    # Host draws, then move/convert once to backend/dtype; Fortran order helps GEMV
    X = rng.standard_normal((n, d)).astype(np.float64, copy=False, order="F")
    y = rng.standard_normal(n).astype(np.float64, copy=False)
    w_plus  = rng.standard_normal(d).astype(np.float64, copy=False)
    w_minus = rng.standard_normal(d).astype(np.float64, copy=False)

    Xd = xp.asarray(X, dtype=dt, order="F")
    yd = xp.asarray(y, dtype=dt)
    wpd = xp.asarray(w_plus, dtype=dt)
    wmd = xp.asarray(w_minus, dtype=dt)

    # Analytic grads (parameter-space)
    g_wp, g_wm = dln_squared_param_grads(Xd, yd, wpd, wmd)

    # Check a handful of random coordinates to keep the test fast
    idxs = rng.choice(d, size=min(d, 12), replace=False)

    for i in idxs:
        # w_plus coordinate check
        fd_i = finite_diff_coord(dln_squared_loss, Xd, yd, wpd, wmd, int(i), "w_plus", eps)
        gi = g_wp[i]
        # convert to host floats for robust comparison
        gi_f  = float(gi) if backend == "cpu" else float(cp.asnumpy(gi))
        fd_f  = float(fd_i) if backend == "cpu" else float(cp.asnumpy(fd_i))
        denom = max(1e-12, abs(gi_f) + abs(fd_f))
        rel_err = abs(gi_f - fd_f) / denom
        assert rel_err < rtol, f"w_plus grad mismatch at {i}: got {gi_f:.3e}, fd {fd_f:.3e}, rel_err {rel_err:.2e}"

        # w_minus coordinate check
        fd_i = finite_diff_coord(dln_squared_loss, Xd, yd, wpd, wmd, int(i), "w_minus", eps)
        gi = g_wm[i]
        gi_f  = float(gi) if backend == "cpu" else float(cp.asnumpy(gi))
        fd_f  = float(fd_i) if backend == "cpu" else float(cp.asnumpy(fd_i))
        denom = max(1e-12, abs(gi_f) + abs(fd_f))
        rel_err = abs(gi_f - fd_f) / denom
        assert rel_err < rtol, f"w_minus grad mismatch at {i}: got {gi_f:.3e}, fd {fd_f:.3e}, rel_err {rel_err:.2e}"

