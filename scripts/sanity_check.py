#!/usr/bin/env python3
"""
Minimal sanity checks for the minimum-ℓ_p interpolator (CVXPY + MOSEK).

What this script checks:
1) Interpolation:  ||X ŵ - Y||_2  ≈ 0.
2) KKT stationarity:  X^T λ ≈ ∇( (1/p)∑|w|^p ) = sign(w) ⊙ |w|^{p-1}.
3) Fenchel–Young identities at optimum:  ⟨Y,λ⟩ ≈ ||ŵ||_p^p ≈ ||X^T λ||_q^q.
4) Special case p=2:  ŵ ≈ X^+ Y (Moore–Penrose solution).

Usage
-----
python sanity_check.py --p 1.9 --n 50 --d 100 --s 1 --sigma 0.1 --seed 0
"""
import argparse
import numpy as np
import cvxpy as cp

def gaussian_design(n, d, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    return X

def sparse_signal(d, s, kind="e1", seed=0):
    """
    kind='e1' -> w* = e1
    kind='flat' -> support is the first s coords, entries = 1/sqrt(s)
    """
    w = np.zeros(d)
    if s <= 0:
        return w
    if kind == "e1":
        w[0] = 1.0
    elif kind == "flat":
        w[:s] = 1.0 / np.sqrt(s)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(d, size=s, replace=False)
        w[idx] = 1.0 / np.sqrt(s)
    return w

def min_lp_interpolator(X, Y, p=1.9):
    """
    Solve:  minimize (1/p)∑|w_i|^p  subject to X w = Y
    Returns (w, λ, info), where λ are the equality dual multipliers.
    """
    n, d = X.shape
    w = cp.Variable(d)
    objective = (1.0/p) * cp.sum(cp.power(cp.abs(w), p))
    constraints = [X @ w == Y]
    prob = cp.Problem(cp.Minimize(objective), constraints)
    solver = cp.MOSEK if "MOSEK" in cp.installed_solvers() else cp.SCS
    prob.solve(solver=solver, verbose=False)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"Solver did not converge: status={prob.status}")
    lam = -constraints[0].dual_value  # λ ∈ R^n
    return w.value, lam, {"status": prob.status, "solver": solver}

def grad_lp_p_over_p(w, p):
    # For p in (1, 2], derivative at 0 is 0, so this is safe.
    return np.sign(w) * np.power(np.abs(w), p-1.0)

def fenchel_young_triplet(X, Y, w, lam, p):
    q = p / (p - 1.0)
    left = float(Y @ lam)
    mid = float(np.sum(np.abs(w)**p))      # ||w||_p^p
    right = float(np.sum(np.abs(X.T @ lam)**q))  # ||X^T λ||_q^q
    return left, mid, right

def kkt_stationarity_residual(X, w, lam, p):
    grad = grad_lp_p_over_p(w, p)              # ∇f(w)
    lhs = X.T @ lam
    num = np.linalg.norm(lhs - grad, ord=np.inf)
    den = 1.0 + np.linalg.norm(lhs, ord=np.inf) + np.linalg.norm(grad, ord=np.inf)
    return num / den, {"lhs_inf": float(np.linalg.norm(lhs, np.inf)),
                       "grad_inf": float(np.linalg.norm(grad, np.inf))}

def run_once(n=50, d=100, s=1, p=1.9, sigma=0.1, seed=0, signal_kind="e1"):
    rng = np.random.default_rng(seed)
    X = gaussian_design(n, d, seed=seed)
    w_star = sparse_signal(d, s, kind=signal_kind, seed=seed)
    xi = rng.standard_normal(n) * sigma
    Y = X @ w_star + xi

    w_hat, lam, info = min_lp_interpolator(X, Y, p=p)
    res = np.linalg.norm(X @ w_hat - Y)  # should be ~ 0
    kkt_rel, kkt_meta = kkt_stationarity_residual(X, w_hat, lam, p)
    fy = fenchel_young_triplet(X, Y, w_hat, lam, p)
    fy_gap1 = abs(fy[0] - fy[1]) / (1.0 + abs(fy[1]))
    fy_gap2 = abs(fy[1] - fy[2]) / (1.0 + abs(fy[1]))

    out = {
        "status": info["status"],
        "solver": info["solver"],
        "interpolation_residual_l2": float(res),
        "kkt_stationarity_relative_inf": float(kkt_rel),
        "fenchel_young_gap1_rel": float(fy_gap1),  # |<Y,λ> - ||w||_p^p| / (1+||w||_p^p)
        "fenchel_young_gap2_rel": float(fy_gap2),  # ||w||_p^p vs ||X^T λ||_q^q
    }

    # Additional reference check for p=2: compare with Moore–Penrose
    if abs(p - 2.0) < 1e-12:
        w_plus = np.linalg.pinv(X) @ Y
        out["p2_rel_err_vs_pinv"] = float(np.linalg.norm(w_hat - w_plus) / (1.0 + np.linalg.norm(w_plus)))

    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--d", type=int, default=100)
    parser.add_argument("--s", type=int, default=1)
    parser.add_argument("--p", type=float, default=1.9)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--signal_kind", type=str, default="e1", choices=["e1", "flat", "random"])
    args = parser.parse_args()

    out = run_once(n=args.n, d=args.d, s=args.s, p=args.p, sigma=args.sigma, seed=args.seed, signal_kind=args.signal_kind)

    print("=== Sanity Check for minimum-ℓ_p interpolator ===")
    print(f"status: {out['status']} | solver: {out['solver']}")
    print(f"Interpolation residual ‖X ŵ - Y‖₂     : {out['interpolation_residual_l2']:.3e}")
    print(f"KKT stationarity residual (relative)  : {out['kkt_stationarity_relative_inf']:.3e}")
    print(f"Fenchel–Young gap1  (⟨Y,λ⟩ vs ‖ŵ‖_p^p): {out['fenchel_young_gap1_rel']:.3e}")
    print(f"Fenchel–Young gap2  (‖ŵ‖_p^p vs ‖X^Tλ‖_q^q): {out['fenchel_young_gap2_rel']:.3e}")
    if "p2_rel_err_vs_pinv" in out:
        print(f"p=2 check vs. pseudo-inverse (relative): {out['p2_rel_err_vs_pinv']:.3e}")

    print("\nRecommended thresholds for a pass on small problems:")
    print("  ‖X ŵ − Y‖₂ ≤ 1e−8 ; KKT ≤ 1e−6 ; FY gaps ≤ 1e−6 (MOSEK).")
    print("  With first-order solvers (SCS), values ≲1e−4–1e−3 are typically fine.")

if __name__ == "__main__":
    main()
