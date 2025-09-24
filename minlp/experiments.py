# minlp/experiments.py
from dataclasses import dataclass
from typing import List, Optional
import time
import numpy as np
import pandas as pd

from .datasets import make_wstar, make_gaussian_design, make_observations
from .solvers import fit_min_lp
from .metrics import l_r_norm, test_mse, train_residual_norm, population_test_mse
from .solvers_dln_torch import fit_dln_squared_torch   # PyTorch DLN^2 solver


@dataclass
class ExperimentConfig:
    d: int
    n_list: List[int]
    p: Optional[float] = None        # Optional: required only for 'linreg'
    r_list: List[float] = None
    s: int = 1
    w_mode: str = "e1"  # "e1" or "flat"
    sigma: float = 0.0
    reps: int = 1
    seed: int = 0
    n_test: int = 0
    solver: str = "MOSEK"            # Only used by 'linreg'
    verbose: bool = False

    # model & DLN^2 (Theorem 1) options
    model: str = "linreg"            # "linreg" or "dln_squared"
    alpha: float = 1e-3              # w_+(0)=w_-(0)=α·1
    lr: Optional[float] = None       # DLN^2 learning rate (None => SGD baseline 1e-2)
    max_epochs: int = 50_000
    tol_abs: float = 1e-10
    tol_rel: float = 1e-10
    record_every: int = 0

    device: str = "cpu"              # "cpu" or "cuda"
    dtype: str = "float32"           # "float32" or "float64"


def run_n_sweep(cfg: ExperimentConfig) -> pd.DataFrame:
    rows = []
    base_rng = np.random.default_rng(cfg.seed)

    for rep in range(cfg.reps):
        # Derive a fresh RNG for each replicate to keep runs independent
        rng = np.random.default_rng(base_rng.integers(low=0, high=2**31 - 1))

        # Ground truth
        w_star = make_wstar(d=cfg.d, s=cfg.s, mode=cfg.w_mode, scale=1.0, rng=rng)

        for n in cfg.n_list:
            # Data
            X = make_gaussian_design(n=n, d=cfg.d, rng=rng)
            y = make_observations(X=X, wstar=w_star, sigma=cfg.sigma, rng=rng)

            # Fit model
            if cfg.model == "linreg":
                if cfg.p is None:
                    raise ValueError("ExperimentConfig.p must be set for model='linreg'.")
                t0 = time.perf_counter()
                w_hat, info = fit_min_lp(
                    X, y, p=cfg.p, solver=cfg.solver, solver_opts=None, verbose=cfg.verbose
                )
                t1 = time.perf_counter()

                solve_time = info["solve_time"] if info.get("solve_time") is not None else (t1 - t0)
                solver_logged = info.get("solver", "min-lp")
                status = info.get("status", "")
                optimal_value = info.get("optimal_value", np.nan)
                # DLN-only diagnostics -> NaN for linreg
                alpha_used = np.nan
                lr_used = np.nan
                epochs = np.nan
                lr_init = np.nan
                best_lr = np.nan
                best_train_loss = np.nan
                final_train_loss = np.nan
                stop_reason = np.nan
                p_logged = cfg.p

            elif cfg.model == "dln_squared":
                # Theorem 1 solver (PyTorch): β = (w_+ + w_-) ⊙ (w_+ − w_-) with w_±(0)=α·1
                w_hat, info = fit_dln_squared_torch(
                    X, y,
                    alpha=cfg.alpha,
                    lr=cfg.lr,                 # None -> 1e-2 baseline inside solver
                    max_epochs=cfg.max_epochs,
                    tol_abs=cfg.tol_abs,
                    tol_rel=cfg.tol_rel,
                    record_every=cfg.record_every,
                    verbose=cfg.verbose,
                    device=cfg.device,
                    dtype=cfg.dtype,
                )
                solve_time = info.get("solve_time", np.nan)
                # CVXPY 'solver' is irrelevant for DLN → log NaN to keep the column empty
                solver_logged = np.nan
                status = info.get("status", "")
                optimal_value = np.nan            # convex objective irrelevant here
                # DLN diagnostics
                alpha_used = info.get("alpha", cfg.alpha)
                lr_used = info.get("learning_rate", np.nan)           # final LR (post-schedule)
                epochs = info.get("epochs", np.nan)                    # epoch of best checkpoint
                lr_init = info.get("learning_rate_init", np.nan)
                best_lr = info.get("best_lr", np.nan)
                best_train_loss = info.get("best_train_loss", np.nan)
                final_train_loss = info.get("final_train_loss", np.nan)
                stop_reason = info.get("stop_reason", "")
                p_logged = np.nan                                      # p irrelevant for DLN

            else:
                raise ValueError(f"Unknown model: {cfg.model}")

            # Metrics on the returned predictor (NumPy)
            train_res = train_residual_norm(X, y, w_hat)
            y_norm = float(np.linalg.norm(y))
            train_res_rel = train_res / (y_norm + 1e-12)
            train_res_rmse = train_res / np.sqrt(len(y))

            if not cfg.n_test:
                mse = population_test_mse(w_hat, w_star, cfg.sigma)
            else:
                mse = test_mse(w_hat, w_star, sigma=cfg.sigma, n_test=cfg.n_test, rng=rng)

            # Log per-r
            for r in cfg.r_list:
                lr_val = l_r_norm(w_hat, r=r)
                row = dict(
                    # identifiers / config
                    rep=rep, n=n, d=cfg.d, p=p_logged, r=r, s=cfg.s, w_mode=cfg.w_mode, sigma=cfg.sigma,
                    seed=int(base_rng.bit_generator.state["state"]["state"]),  # baseline seed for reproducibility

                    # high-level
                    model=cfg.model,
                    solver=solver_logged,             # NaN for DLN, CVXPY solver name for linreg
                    status=status,
                    stop_reason=stop_reason,          # NaN for linreg, string for DLN

                    # timings
                    solve_time_sec=solve_time,

                    # objective/metrics
                    optimal_value=optimal_value,      # NaN for DLN
                    train_residual_norm=train_res,
                    train_residual_rel=train_res_rel,
                    train_residual_rmse=train_res_rmse,
                    test_mse=mse,
                    l_r=lr_val,

                    # DLN-only diagnostics (NaN for linreg)
                    alpha=alpha_used,
                    lr_used=lr_used,                  # final LR (post schedule) — used by plotting
                    epochs=epochs,                    # epoch when best checkpoint found
                    learning_rate_init=lr_init,
                    best_lr=best_lr,
                    best_train_loss=best_train_loss,
                    final_train_loss=final_train_loss,

                    # (optional) echo back device/dtype for convenience
                    device=cfg.device if cfg.model == "dln_squared" else np.nan,
                    dtype=cfg.dtype if cfg.model == "dln_squared" else np.nan,
                )
                rows.append(row)

    df = pd.DataFrame(rows).sort_values(["rep", "n", "r"]).reset_index(drop=True)
    return df

