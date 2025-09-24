#!/usr/bin/env python3
"""
Learning-curve plots with theory overlays (flat w* case).

For each (sigma, p, s):
  - Left y: generalization error (mean±std across seeds) vs n (linear x).
  - Right y: ℓ_r norms (mean±std across seeds) vs n, for all r ≤ p.
  - Theory overlays: slopes fixed by corollary. One shared breakpoint n_hat across r
    (fitted in log-space with per-curve normalization). If a split fit is not feasible,
    fall back to bulk-only overlay.
  - Selection rule:
      * If --force-split-if-ple is given and p ≤ value → draw split (if feasible).
      * Otherwise choose the model with smaller normalized log-SSE (no tolerance).

CLI example:
  python scripts/plot_learning_curves_flat.py --csv results/.../combined.csv \
    --exclude-k 2 --show-nhat --force-split-if-ple 1.6
"""

import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import matplotlib.colors as mcolors

# ---------- style ----------

GEN_COLS = ["test_mse", "generalization_error", "gen_error", "mse"]

LR_COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
    "#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
]
LR_MARKERS = ["s", "^", "D", "v", "P", "X", "*", "<", ">", "h"]

GEN_COLOR  = "#111111"
GEN_MARKER = "o"

OVERLAY_ALPHA = 0.85
BULK_DASH  = (0, (2, 2))   # short dashes
SPIKE_DASH = (0, (6, 2))   # long dashes
HALO       = [pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()]
OVERLAY_LW = 2.0

plt.rcParams.update({
    # Match the working script's canvas/text sizing (prettiness sacrificed)
    "font.size": 24,       # base (ticks, legend text)
    "axes.titlesize": 24,  # title
    "axes.labelsize": 28,  # x/y labels
    "legend.fontsize": 24,
    "xtick.labelsize": 24,
    "ytick.labelsize": 24,
    "figure.dpi": 240,
    "savefig.dpi": 240,
})

# ---------- helpers ----------

def pick_gen_col(df: pd.DataFrame) -> str:
    for c in GEN_COLS:
        if c in df.columns:
            return c
    raise SystemExit(f"None of {GEN_COLS} found in CSV columns: {list(df.columns)}")

def nice_r_label(r: float) -> str:
    return f"ℓ_{int(round(r))}" if abs(r - round(r)) < 1e-9 else f"ℓ_{r}"

def tag_float(x: float, prefix: str) -> str:
    return f"{prefix}{str(x).replace('.', 'p').replace('-', 'm')}"

def lighten(color: str, amount: float = 0.35) -> str:
    c = np.array(mcolors.to_rgb(color)); w = np.array([1.0, 1.0, 1.0])
    return mcolors.to_hex(((1-amount)*c + amount*w).clip(0,1))

def to_seed_means(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    if "seed" not in df.columns:
        dfx = df.assign(seed="0")
    else:
        dfx = df
    dfx = dfx.dropna(subset=[value_col])
    if "rep" in dfx.columns:
        return dfx.groupby(["n", "seed"], as_index=False)[value_col].mean()
    return dfx[["n", "seed", value_col]]

def agg_across_seeds(per_seed_df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    agg = (per_seed_df
           .groupby("n", as_index=False)[value_col]
           .agg(mean="mean", std="std", count="size")
           .sort_values("n"))
    agg["std"] = agg["std"].fillna(0.0)
    return agg.rename(columns={value_col: "mean"})

# ---------- theory shapes (slopes only; amplitudes fitted) ----------

def bulk_shape_base(n: np.ndarray, d: int, s: int, r: float) -> np.ndarray:
    """
    Flat w*: bulk subspace has dimension (d - s).
      shape ∝ (d - s)^{1/r - 1} * sqrt(n)
    """
    bulk_dim = max(int(d) - int(s), 1)
    return (bulk_dim ** (1.0 / r - 1.0)) * np.sqrt(np.maximum(n, 1.0))

def spike_shape_base(n: np.ndarray, p: float, r: float) -> np.ndarray:
    """
    Spike-dominated branch: same n-slope as in the single-spike case.
      if r ≤ 2(p-1): ∝ n^{1/r - 1/(2(p-1))}
      else: constant
    (All s-dependence is absorbed into the fitted amplitude.)
    """
    thr = 2.0 * (p - 1.0)
    if r <= thr + 1e-12:
        expo = (1.0 / r) - (1.0 / (2.0 * (p - 1.0)))
        return np.power(np.maximum(n, 1.0), expo)
    return np.ones_like(n, dtype=float)

# ---------- log-space errors & fits ----------

def fit_scale_log(y: np.ndarray, f: np.ndarray, w: Optional[np.ndarray] = None, eps: float = 1e-12) -> float:
    """Minimize sum w * (log y - log(C f))^2  ⇒  log C = mean_w(log y - log f)."""
    mask = np.isfinite(y) & np.isfinite(f) & (f > 0)
    if w is not None:
        mask &= np.isfinite(w) & (w > 0)
    if mask.sum() < 2:
        return 1.0
    zy = np.log(np.maximum(y[mask], eps))
    zf = np.log(np.maximum(f[mask], eps))
    if w is None:
        return float(np.exp(np.mean(zy - zf)))
    wv = w[mask]
    return float(np.exp(np.sum(wv * (zy - zf)) / np.sum(wv)))

def log_sse(y: np.ndarray, Cf: np.ndarray, w: Optional[np.ndarray] = None, eps: float = 1e-12) -> float:
    zy = np.log(np.maximum(y, eps))
    zc = np.log(np.maximum(Cf, eps))
    if w is None:
        return float(np.sum((zy - zc) ** 2))
    return float(np.sum(w * (zy - zc) ** 2))

# ---------- shared-breakpoint split fit ----------

def fit_shared_breakpoint_balanced(
    lr_by_r: Dict[float, pd.DataFrame], d_used: int, s_used: int, p_val: float,
    min_left: int, min_right: int, weighted: bool, exclude_k: int
) -> Tuple[Optional[float], Dict[float, Tuple[float, float]], float]:
    """
    One n_hat minimizing SUM over r of normalized, (optionally) weighted log-SSE.
    Returns (n_hat, {r:(Cb,Cs)}, total_normalized_logSSE_at_best).
    """
    all_n = np.sort(np.unique(np.concatenate([df["n"].values for df in lr_by_r.values()])))
    if all_n.size < (min_left + min_right):
        return None, {}, np.inf

    best = (None, np.inf, {})
    for idx in range(min_left, all_n.size - min_right + 1):
        n0 = all_n[idx]
        total = 0.0
        scales: Dict[float, Tuple[float, float]] = {}
        feasible_any = False

        for r, df_r in lr_by_r.items():
            x   = df_r["n"].to_numpy(float)
            y   = df_r["mean_lr"].to_numpy(float)
            err = df_r["std_lr"].to_numpy(float) if "std_lr" in df_r else None

            w = None
            if weighted and err is not None:
                epsw = max(1e-12, 0.01*np.nanmedian(np.abs(y)))
                w = 1.0 / (np.maximum(err, 0.0)**2 + epsw**2)

            fB = bulk_shape_base(x, d_used, s_used, r)
            fS = spike_shape_base(x, p_val, r)

            mL = x < n0; mR = x >= n0
            if not mL.any() and not mR.any():
                continue
            feasible_any = True

            idxL = np.where(mL)[0]; idxR = np.where(mR)[0]
            if exclude_k > 0 and idxL.size > 0:
                mL[idxL[-exclude_k:]] = False
            if exclude_k > 0 and idxR.size > 0:
                mR[idxR[:exclude_k]] = False

            used = 0; sse_r = 0.0

            Cb = 0.0
            if mL.sum() >= 2:
                Cb = fit_scale_log(y[mL], fB[mL], (w[mL] if (w is not None) else None))
                sse_r += log_sse(y[mL], Cb * fB[mL], (w[mL] if (w is not None) else None))
                used  += int(mL.sum())

            Cs = 0.0
            if mR.sum() >= 2:
                Cs = fit_scale_log(y[mR], fS[mR], (w[mR] if (w is not None) else None))
                sse_r += log_sse(y[mR], Cs * fS[mR], (w[mR] if (w is not None) else None))
                used  += int(mR.sum())

            if used == 0:
                continue
            scales[r] = (Cb, Cs)
            total += sse_r / used  # normalize per-curve

        if feasible_any and total < best[1]:
            best = (n0, total, scales)

    return best[0], best[2], best[1]

def total_log_sse_bulk_only(
    lr_by_r: Dict[float, pd.DataFrame], d_used: int, s_used: int, weighted: bool
) -> Tuple[float, Dict[float, float]]:
    """
    Fit bulk-only overlay for each r across all n (log-space).
    Return (sum of normalized log-SSE across r, {r: C_bulk}).
    """
    total = 0.0
    scales = {}
    for r, df_r in lr_by_r.items():
        x   = df_r["n"].to_numpy(float)
        y   = df_r["mean_lr"].to_numpy(float)
        err = df_r["std_lr"].to_numpy(float) if "std_lr" in df_r else None
        w = None
        if weighted and err is not None:
            epsw = max(1e-12, 0.01*np.nanmedian(np.abs(y)))
            w = 1.0 / (np.maximum(err, 0.0)**2 + epsw**2)
        fB = bulk_shape_base(x, d_used, s_used, r)
        Cb = fit_scale_log(y, fB, w)
        scales[r] = Cb
        sse = log_sse(y, Cb * fB, w)
        total += sse / max(1, len(y))
    return total, scales

# ---------- aggregation per (sigma, p, s) ----------

def aggregate_for_sigma_p_s(df: pd.DataFrame, sigma: float, p_val: float, s_val: int, gen_col: str,
                            include_nonoptimal: bool = False
                            ) -> Tuple[pd.DataFrame, Dict[float, pd.DataFrame], Optional[int]]:
    d = df[(df["sigma"] == sigma) & (df["p"] == p_val) & (df["s"] == s_val)].copy()
    if not include_nonoptimal and "status" in d.columns:
        d = d[d["status"].astype(str).str.lower().eq("optimal")]

    d_vals = d["d"].dropna().unique() if "d" in d.columns else np.array([None])
    d_used = int(d_vals[0]) if len(d_vals) >= 1 and d_vals[0] is not None else None

    # generalization: deduplicate across r -> per-seed means -> across seeds
    if "r" in d.columns:
        keys = ["n"]
        if "seed" in d.columns: keys.append("seed")
        if "rep" in d.columns:  keys.append("rep")
        d_gen = (d.dropna(subset=[gen_col]).sort_values(keys)
                  .drop_duplicates(subset=keys, keep="first"))
    else:
        d_gen = d.dropna(subset=[gen_col])
    gen_seed = to_seed_means(d_gen[["n","seed",gen_col]] if "seed" in d_gen.columns else d_gen.assign(seed="0")[["n","seed",gen_col]],
                             value_col=gen_col)
    gen_agg  = agg_across_seeds(gen_seed, value_col=gen_col).rename(columns={"mean": "mean_err", "std": "std_err"})

    # ℓ_r curves
    lr_by_r: Dict[float, pd.DataFrame] = {}
    if "l_r" in d.columns and "r" in d.columns:
        r_vals = sorted({float(rv) for rv in d["r"].dropna().unique()
                         if float(rv) <= float(p_val) + 1e-12})
        for r in r_vals:
            dr = d[(d["r"] == r) & (~d["l_r"].isna())]
            if dr.empty:
                continue
            lr_seed = to_seed_means(dr[["n","seed","l_r"]] if "seed" in d.columns else dr.assign(seed="0")[["n","seed","l_r"]],
                                    value_col="l_r")
            lr_agg  = agg_across_seeds(lr_seed, value_col="l_r").rename(columns={"mean": "mean_lr", "std": "std_lr"})
            lr_by_r[r] = lr_agg

    return gen_agg, lr_by_r, d_used

# ---------- plotting ----------

def plot_sigma_p_s(sigma: float, p_val: float, s_val: int,
                   gen: pd.DataFrame, lr_by_r: Dict[float, pd.DataFrame], d_used: Optional[int],
                   outdir: Path, gen_label: str,
                   weighted: bool, exclude_k: int, show_nhat: bool,
                   force_split_if_ple: Optional[float]):

    # Match working script canvas
    fig, ax = plt.subplots(figsize=(8.8, 6.8))

    # left: generalization
    ax.errorbar(gen["n"], gen["mean_err"], yerr=gen["std_err"],
                marker=GEN_MARKER, linestyle="-", color=GEN_COLOR,
                label=gen_label, linewidth=1.8, markersize=5.5, zorder=2)
    ax.set_xlabel("n (samples)")
    ax.set_ylabel(gen_label)
    ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=0)

    ax2 = ax.twinx()
    h_data, l_data = ax.get_legend_handles_labels()

    saw_bulk, saw_spike = False, False

    # data curves
    for idx, (r, df_r) in enumerate(sorted(lr_by_r.items(), key=lambda kv: kv[0])):
        base_color  = LR_COLORS[idx % len(LR_COLORS)]
        marker = LR_MARKERS[idx % len(LR_MARKERS)]
        label  = f"{nice_r_label(r)} norm"
        ax2.errorbar(df_r["n"], df_r["mean_lr"], yerr=df_r["std_lr"],
                     marker=marker, linestyle="-", color=base_color,
                     label=label, linewidth=1.6, markersize=5.0, zorder=2)

    # ---- compute both fits (if possible) ----
    n_hat, scales_shared, broken_sse = (None, {}, np.inf)
    bulk_sse, bulk_scales = (np.inf, {})

    if d_used is not None and lr_by_r:
        n_hat, scales_shared, broken_sse = fit_shared_breakpoint_balanced(
            lr_by_r, d_used, s_val, p_val,
            min_left=2, min_right=2, weighted=weighted, exclude_k=exclude_k
        )
        bulk_sse, bulk_scales = total_log_sse_bulk_only(
            lr_by_r, d_used, s_val, weighted=weighted
        )

    # ---- selection rule ----
    force_split = (force_split_if_ple is not None) and (p_val <= force_split_if_ple)
    if force_split:
        use_bulk_only = (n_hat is None)   # split required, but may be infeasible
        if n_hat is None:
            print(f"[σ={sigma}, p={p_val}, s={s_val}] force-split requested but split fit not feasible "
                  f"(need ≥2 pts per side after exclude_k={exclude_k}); falling back to bulk.")
    else:
        # pick the fit with smaller normalized log-SSE (no tolerance)
        use_bulk_only = (bulk_sse <= broken_sse)

    # ---- draw overlays ----
    if d_used is not None:
        for idx, (r, df_r) in enumerate(sorted(lr_by_r.items(), key=lambda kv: kv[0])):
            base_color  = LR_COLORS[idx % len(LR_COLORS)]
            overlay_col = lighten(base_color, amount=0.35)
            x = df_r["n"].to_numpy(float)
            fB = bulk_shape_base(x, d_used, s_val, r)

            if use_bulk_only:
                # bulk across all n
                Cb = bulk_scales.get(r, None)
                if Cb is None:
                    y   = df_r["mean_lr"].to_numpy(float)
                    err = df_r["std_lr"].to_numpy(float) if "std_lr" in df_r else None
                    w = None
                    if weighted and err is not None:
                        epsw = max(1e-12, 0.01*np.nanmedian(np.abs(y)))
                        w = 1.0 / (np.maximum(err, 0.0)**2 + epsw**2)
                    Cb = fit_scale_log(y, fB, w)
                ax2.plot(x, Cb*fB, linestyle=BULK_DASH, color=overlay_col,
                         alpha=OVERLAY_ALPHA, linewidth=OVERLAY_LW, path_effects=HALO,
                         zorder=3, label="_nolegend_")
                saw_bulk = True
            else:
                # split with shared n_hat
                fS = spike_shape_base(x, p_val, r)
                mL = x < n_hat; mR = x >= n_hat
                # exclude near-boundary for clarity (already used in fit)
                if exclude_k > 0:
                    iL = np.where(mL)[0];  iR = np.where(mR)[0]
                    if iL.size > 0: mL[iL[-exclude_k:]] = False
                    if iR.size > 0: mR[iR[:exclude_k]]  = False
                Cb, Cs = scales_shared.get(r, (0.0, 0.0))
                if mL.any() and Cb > 0.0:
                    ax2.plot(x[mL], Cb*fB[mL], linestyle=BULK_DASH, color=overlay_col,
                             alpha=OVERLAY_ALPHA, linewidth=OVERLAY_LW, path_effects=HALO,
                             zorder=3, label="_nolegend_"); saw_bulk = True
                if mR.any() and Cs > 0.0:
                    ax2.plot(x[mR], Cs*fS[mR], linestyle=SPIKE_DASH, color=overlay_col,
                             alpha=OVERLAY_ALPHA, linewidth=OVERLAY_LW, path_effects=HALO,
                             zorder=3, label="_nolegend_"); saw_spike = True

    ax2.set_ylabel("ℓ_r norm")

    # Legend (figure-level, outside axes)
    h2, l2 = ax2.get_legend_handles_labels()
    extras_h = []
    extras_l = []
    if saw_bulk:
        extras_h.append(Line2D([0],[0], linestyle=BULK_DASH, color="0.35",
                               alpha=OVERLAY_ALPHA, linewidth=OVERLAY_LW, label="theory (bulk‑dom.)"))
        extras_l.append("theory (bulk‑dom.)")
    if saw_spike:
        extras_h.append(Line2D([0],[0], linestyle=SPIKE_DASH, color="0.35",
                               alpha=OVERLAY_ALPHA, linewidth=OVERLAY_LW, label="theory (spike‑dom.)"))
        extras_l.append("theory (spike‑dom.)")
    handles = h_data + h2 + extras_h
    labels  = l_data + l2 + extras_l
    ncol = 2 if len(labels) <= 6 else 3

    title = fr"$\sigma={sigma}$, $p={p_val}$, $s={s_val}$"
    if (not use_bulk_only) and (n_hat is not None) and show_nhat:
        title += fr"  (shared $\hat n_\star \!\approx\! {n_hat:.0f}$)"

    leg = fig.legend(handles, labels,
                     loc="upper center",
                     bbox_to_anchor=(0.5, 0.98),
                     bbox_transform=fig.transFigure,
                     ncol=ncol, frameon=False, title=title)
    if leg and leg.get_title():
        leg.get_title().set_fontsize(plt.rcParams["axes.labelsize"])

    # Reserve headroom for the legend band
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.70))

    # filenames
    base_tag = f"{tag_float(sigma,'sig')}_{tag_float(p_val,'p')}"
    out_tag = f"{base_tag}_s{int(s_val)}"     # keep PNG name unchanged
    out_png = outdir / f"learning_curves_{out_tag}.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight", bbox_extra_artists=(leg,))

    # ALSO save a PDF copy under plots-pdf/ with pattern xxx_s_{sparsity}.pdf
    pdf_dir = outdir / "plots-pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = pdf_dir / f"learning_curves_{base_tag}_s{int(s_val)}.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", bbox_extra_artists=(leg,))

    plt.close(fig)
    mode = "bulk-only" if use_bulk_only else f"broken (n_hat≈{n_hat:.3g})"
    print(f"[σ={sigma}, p={p_val}, s={s_val}] → {out_png} & {out_pdf}  mode={mode}; "
          f"bulkSSE={bulk_sse:.3g}, brokenSSE={broken_sse:.3g}")

# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--csv", required=True, help="Path to combined.csv")
    ap.add_argument("--out", default=None, help="Output directory (default: <csv_dir>/plots)")
    ap.add_argument("--all-status", action="store_true", help="Include non-optimal rows if present")

    # fitting knobs
    ap.add_argument("--no-weighted-fits", dest="weighted", action="store_false", default=True,
                    help="Disable 1/std^2 weighting when fitting amplitudes")
    ap.add_argument("--exclude-k", type=int, default=2,
                    help="Exclude K points nearest to n_hat on each side for overlays and fitting")

    # new behavior: optional forced split for small p
    ap.add_argument("--force-split-if-ple", dest="force_split_if_ple",
                    type=float, default=None,
                    help="Force a split overlay when p ≤ this value (e.g., 1.6)")
    ap.add_argument("--force_split_if_ple", dest="force_split_if_ple",
                    type=float, default=None, help=argparse.SUPPRESS)

    ap.add_argument("--show-nhat", action="store_true", help="Show fitted shared n_hat in the title")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    outdir = Path(args.out) if args.out else (csv_path.parent / "plots")
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    # Need 's' for flat w*
    needed = ["p", "n", "sigma", "d", "s"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")
    gen_col = pick_gen_col(df)

    df = df.copy()
    for c in ["p","n","r","sigma","d","s"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    sigmas = np.sort(df["sigma"].dropna().unique())
    p_vals = np.sort(df["p"].dropna().unique())

    for sigma in sigmas:
        for p_val in p_vals:
            s_vals = np.sort(df[(df["sigma"] == sigma) & (df["p"] == p_val)]["s"].dropna().unique())
            for s_val in s_vals:
                gen_agg, lr_by_r, d_used = aggregate_for_sigma_p_s(
                    df, sigma, p_val, int(s_val), gen_col,
                    include_nonoptimal=args.all_status
                )
                if gen_agg.empty:
                    continue
                plot_sigma_p_s(sigma, p_val, int(s_val), gen_agg, lr_by_r, d_used, outdir,
                               gen_label=("Generalization error" if gen_col=="test_mse" else gen_col),
                               weighted=args.weighted,
                               exclude_k=max(0, args.exclude_k),
                               show_nhat=args.show_nhat,
                               force_split_if_ple=args.force_split_if_ple)

    print(f"All plots saved under: {outdir.resolve()}")

if __name__ == "__main__":
    main()

