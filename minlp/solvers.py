from typing import Dict, Optional, Tuple
import numpy as np
import cvxpy as cp

def fit_min_lp(X: np.ndarray, y: np.ndarray, p: float = 1.9,
               solver: str = "MOSEK",
               solver_opts: Optional[Dict] = None,
               verbose: bool = False) -> Tuple[np.ndarray, Dict]:
    """
    Solve:  minimize ||w||_p  s.t.  X w = y
    Parameters
    ----------
    X : (n,d) design matrix
    y : (n,) response
    p : in [1, ∞). Our theory focuses on p∈(1,2].
    solver : which CVXPY solver to call (default: 'MOSEK').
    solver_opts : optional solver-specific keyword dict
    verbose : show solver output

    Returns
    -------
    w_hat : minimizer
    info : dict with cvxpy status, solve time, and objective value
    """
    n, d = X.shape
    w = cp.Variable(d)
    constraints = [X @ w == y]
    # Use p-norm directly; CVXPY will dispatch to MOSEK's power-cone (for 1<p<2) or SOC (p=2)
    objective = cp.Minimize(cp.norm(w, p))
    problem = cp.Problem(objective, constraints)

    # Choose solver
    solver_opts = {} if solver_opts is None else dict(solver_opts)
    chosen_solver = None
    if solver.upper() == "MOSEK":
        chosen_solver = cp.MOSEK
    else:
        # Keep it simple: fall back to ECOS (works for p in {1,2} reliably)
        chosen_solver = cp.ECOS

    problem.solve(solver=chosen_solver, verbose=verbose, **solver_opts)

    info = {
        "status": problem.status,
        "optimal_value": float(problem.value) if problem.value is not None else None,
        "solve_time": problem.solver_stats.solve_time if problem.solver_stats is not None else None,
        "solver": solver.upper()
    }
    if problem.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"CVXPY reported status '{problem.status}'")
    return np.asarray(w.value).ravel(), info
