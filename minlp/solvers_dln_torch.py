# minlp/solvers_dln_torch.py
from __future__ import annotations
import time
from typing import Dict, Any, Optional, Tuple

import numpy as np
import torch


def _torch_dtype(dtype_str: str):
    if dtype_str == "float32":
        return torch.float32
    if dtype_str == "float64":
        return torch.float64
    raise ValueError(f"Unsupported dtype: {dtype_str}")


@torch.no_grad()
def _current_lr(opt: torch.optim.Optimizer) -> float:
    for pg in opt.param_groups:
        return float(pg["lr"])
    return float("nan")


def fit_dln_squared_torch(
    X_np: np.ndarray,
    y_np: np.ndarray,
    *,
    # Theorem 1 init
    alpha: float = 1e-3,                   # w_+(0)=w_-(0)=α·1

    # LR (no hand-tuning required; defaults are robust)
    lr: Optional[float] = None,            # if None -> 1e-2 baseline

    # Loop control
    max_epochs: int = 50_000,

    # Residual-based early exit (fast interpolation check)
    tol_abs: float = 1e-10,                # on ||Xβ - y||_2
    tol_rel: float = 1e-10,                # on ||Xβ - y||_2 / ||y||_2

    # Logging
    record_every: int = 0,
    verbose: bool = False,

    # Numerics & backend
    device: str = "cpu",                   # 'cpu' or 'cuda'
    dtype: str = "float32",                # 'float32' or 'float64'

    # Minimal, sensible scheduling/stop knobs (kept internal defaults)
    lr_schedule: str = "plateau",          # 'plateau'|'step'|'cosine'|'none'
    lr_factor: float = 0.5,                # decay factor for plateau/step
    lr_patience: int = 1000,               # plateau patience (epochs)
    lr_threshold_rel: float = 1e-3,        # plateau relative threshold
    lr_step_size: int = 5000,              # stepLR step size
    lr_Tmax: Optional[int] = None,         # cosine T_max; default to max_epochs
    min_lr: float = 1e-8,                  # floor for LR
    loss_stop_rel_tol: Optional[float] = None,  # None -> dtype-based default
    loss_stop_patience: Optional[int] = None,   # None -> dtype-based default
    grad_clip: Optional[float] = None,     # None disables; else global grad-norm clip
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Squared diagonal linear network (Theorem 1) with full-batch SGD:

        beta = (w_plus + w_minus) * (w_plus - w_minus)   [hard-wired, numerically stable]
        yhat = X @ beta
        L    = (1/(2n)) * ||yhat - y||^2

    Returns:
      beta_hat (np.ndarray) — best effective predictor on CPU,
      info      (dict)      — diagnostics.
    """
    t0 = time.perf_counter()

    # ---- device/dtype ----
    use_cuda = (device == "cuda") and torch.cuda.is_available()
    dev = torch.device("cuda") if use_cuda else torch.device("cpu")
    tdt = _torch_dtype(dtype)

    # ---- data tensors ----
    X = torch.as_tensor(X_np, device=dev, dtype=tdt)  # (n,d)
    y = torch.as_tensor(y_np, device=dev, dtype=tdt)  # (n,)
    n, d = X.shape

    # ---- parameters: Theorem 1 init ----
    w_plus  = torch.full((d,), fill_value=alpha, device=dev, dtype=tdt, requires_grad=True)
    w_minus = torch.full((d,), fill_value=alpha, device=dev, dtype=tdt, requires_grad=True)

    # ---- LR baseline ----
    lr_init = 1e-2 if (lr is None) else float(lr)
    opt = torch.optim.SGD([w_plus, w_minus], lr=lr_init)

    # ---- LR scheduler (minimal + robust) ----
    if lr_schedule == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min",
            factor=lr_factor, patience=lr_patience,
            threshold=lr_threshold_rel, threshold_mode="rel",
            cooldown=0, min_lr=min_lr,
        )
    elif lr_schedule == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=lr_step_size, gamma=lr_factor)
    elif lr_schedule == "cosine":
        T_max = lr_Tmax if lr_Tmax is not None else max_epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T_max, eta_min=min_lr)
    elif lr_schedule == "none":
        sched = None
    else:
        raise ValueError("lr_schedule must be one of {'plateau','step','cosine','none'}")

    # ---- dtype-aware default tolerances ----
    # fp32 cannot reliably reach 1e-10 residuals here.
    if tdt == torch.float32:
        if tol_abs <= 1e-8: tol_abs = 1e-6
        if tol_rel <= 1e-8: tol_rel = 1e-6

    # Loss plateau defaults by dtype (stricter in float64)
    if loss_stop_rel_tol is None:
        loss_stop_rel_tol = 1e-4 if tdt == torch.float32 else 1e-6
    if loss_stop_patience is None:
        loss_stop_patience = 2000 if tdt == torch.float32 else 3000

    # ---- helpers ----
    def make_beta(wp: torch.Tensor, wm: torch.Tensor) -> torch.Tensor:
        # Hard-wired stable β: (w+ + w-) ⊙ (w+ − w-)
        return (wp + wm) * (wp - wm)

    y_norm = torch.norm(y).item()
    status = "running"
    stop_reason = ""

    history = []

    # best-so-far checkpoint (by loss)
    best_loss = float("inf")
    best_res = float("inf")
    best_epoch = 0
    best_lr = lr_init
    best_beta = None

    # Early-stop plateau bookkeeping
    epochs_since_improve = 0

    # ---- training loop ----
    for epoch in range(1, max_epochs + 1):
        opt.zero_grad(set_to_none=True)

        beta = make_beta(w_plus, w_minus)     # (d,)
        r = X.mv(beta) - y                    # (n,)
        loss = 0.5 * (r @ r) / n              # scalar

        # Quick residual checks (fast interpolation exit)
        res_abs = torch.norm(r).item()
        res_rel = res_abs / (y_norm + 1e-12)
        if (res_abs <= tol_abs) or (res_rel <= tol_rel):
            status = "converged"
            stop_reason = "residual_tol"

        # Track best by loss
        loss_val = float(loss.item())
        improved = False
        if np.isfinite(loss_val) and (loss_val < best_loss * (1.0 - loss_stop_rel_tol)):
            improved = True
            best_loss = loss_val
            best_res = min(best_res, res_abs)
            best_epoch = epoch
            best_lr = _current_lr(opt)
            with torch.no_grad():
                best_beta = make_beta(w_plus.detach(), w_minus.detach()).detach().clone()
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        # Early stop on loss plateau
        if (status == "running") and (epochs_since_improve >= loss_stop_patience):
            status = "plateau"
            stop_reason = "loss_plateau"

        if status != "running":
            # Update scheduler one last time with the measured loss (for plateau)
            if (sched is not None) and (lr_schedule == "plateau"):
                sched.step(loss_val)
            break

        # Backprop & step
        loss.backward()

        if grad_clip is not None and np.isfinite(grad_clip):
            torch.nn.utils.clip_grad_norm_([w_plus, w_minus], max_norm=grad_clip)

        # guard against NaN/Inf in grads
        for p in (w_plus, w_minus):
            if p.grad is not None and (not torch.isfinite(p.grad).all()):
                status = "nan_in_grad"; stop_reason = "nan_in_grad"
                break
        if status != "running":
            break

        opt.step()

        # guard against NaN/Inf in params
        if (not torch.isfinite(w_plus).all()) or (not torch.isfinite(w_minus).all()):
            status = "nan_in_param"; stop_reason = "nan_in_param"
            break

        # Update LR scheduler (keyed on LOSS)
        if sched is not None:
            if lr_schedule == "plateau":
                sched.step(loss_val)
            else:
                sched.step()

        if record_every and (epoch % record_every == 0):
            if verbose:
                print(f"[DLN^2 Torch {device}/{dtype}] ep={epoch} |r|={res_abs:.3e} "
                      f"rel={res_rel:.3e} loss={loss_val:.3e} lr={_current_lr(opt):.3g}")
            with torch.no_grad():
                history.append(dict(
                    epoch=epoch,
                    train_residual=res_abs,
                    train_residual_rel=res_rel,
                    train_loss=loss_val,
                    beta_l2=torch.norm(beta).item(),
                    params_l2_sq=(w_plus.pow(2).sum() + w_minus.pow(2).sum()).item(),
                    lr=_current_lr(opt),
                    improved=improved,
                ))

    # finalize: choose best checkpoint if available
    if best_beta is None:
        with torch.no_grad():
            best_beta = make_beta(w_plus, w_minus).detach()

    beta_hat_np = best_beta.detach().cpu().numpy()

    # Measured final residual & loss at best checkpoint
    with torch.no_grad():
        r_best = X.mv(best_beta) - y
        res_final = torch.norm(r_best).item()
        loss_final = 0.5 * float((r_best @ r_best).item()) / n

    t1 = time.perf_counter()
    info = dict(
        solver=f"DLN^2-Torch[{('cuda' if use_cuda else 'cpu')},{dtype}]",
        status=(status if status != "running" else "max_epochs"),
        stop_reason=stop_reason if stop_reason else ("max_epochs" if status == "running" else status),
        optimal_value=None,
        solve_time=t1 - t0,
        epochs=best_epoch,                   # epoch of best checkpoint
        learning_rate_init=lr_init,
        learning_rate=_current_lr(opt),      # final LR after scheduling
        best_lr=best_lr,                     # LR when best was found
        best_train_loss=best_loss,
        final_train_loss=loss_final,         # loss at best checkpoint
        final_residual=res_final,            # ||Xβ - y||2 at best checkpoint
        alpha=alpha,
        lr_schedule=lr_schedule,
        lr_factor=lr_factor,
        lr_patience=lr_patience,
        lr_threshold_rel=lr_threshold_rel,
        min_lr=min_lr,
        loss_stop_rel_tol=loss_stop_rel_tol,
        loss_stop_patience=loss_stop_patience,
        tol_abs=tol_abs,
        tol_rel=tol_rel,
        history=history,
    )
    return beta_hat_np, info

