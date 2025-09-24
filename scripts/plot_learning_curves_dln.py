#!/usr/bin/env python3
"""
Learning-curve plots for Diagonal Linear Networks (DLN) -- no theory overlays.

For each (sigma, alpha, learning_rate [, s]):
  - Left y: generalization error (mean±std across seeds) vs n (linear x).
  - Right y: ℓ_r norms (mean±std across seeds) vs n, but only for r ≤ p̂(alpha).
  - p̂(alpha) is estimated from user-provided calibrations (default: the 3 pairs
    you supplied) using a chosen method (default: piecewise linear in log alpha).

CLI examples:
  python scripts/plot_dln_learning_curves.py --csv results/.../combined.csv \
    --show-pest

  # custom calibration and mapping method
  python scripts/plot_dln_learning_curves.py --csv results/.../combined.csv \
    --calib "1.1:0.00102,1.5:0.0664,1.9:0.229" --alpha2p-method piecewise-log
"""

import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import matplotlib.colors as mcolors

# ---------- style (kept consistent with theory-overlay figures) ----------

GEN_COLS = ["test_mse", "generalization_error", "gen_error", "mse"]

LR_COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
    "#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
]
LR_MARKERS = ["s", "^", "D", "v", "P", "X", "*", "<", ">", "h"]

GEN_COLOR  = "#111111"
GEN_MARKER = "o"

HALO       = [pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()]

plt.rcParams.update({
    # Match the working script (larger fonts & higher DPI)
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

def pick_lr_col(df: pd.DataFrame) -> str:
    candidates = ["lr", "learning_rate", "eta", "step_size", "stepsize", "step"]
    for c in candidates:
        if c in df.columns:
            return c
    raise SystemExit(f"Could not find a learning-rate column among {candidates}")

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

# ---------- α → p mapping ----------

DEFAULT_CALIB = [(1.1, 0.00102), (1.5, 0.0664), (1.9, 0.229)]  # (p, alpha)

def parse_calib(spec: Optional[str]) -> List[Tuple[float, float]]:
    """
    Parse a calibration string like "1.1:0.00102,1.5:0.0664,1.9:0.229"
    Returns a sorted list of (p, alpha) by alpha.
    """
    if not spec:
        pairs = DEFAULT_CALIB
    else:
        pairs = []
        for chunk in spec.split(","):
            if not chunk.strip():
                continue
            p_str, a_str = chunk.split(":")
            pairs.append((float(p_str.strip()), float(a_str.strip())))
    # sort by alpha increasing
    pairs = sorted(pairs, key=lambda t: t[1])
    return pairs

def map_alpha_to_p_piecewise_log(alpha: float, calib: List[Tuple[float, float]],
                                 clamp: Tuple[float, float] = (1.0+1e-6, 1.999)) -> float:
    """
    Piecewise-linear interpolation/extrapolation in log(alpha) through the calibration points.
    """
    alphas = np.array([a for _, a in calib], dtype=float)
    ps     = np.array([p for p, _ in calib], dtype=float)
    logs   = np.log(np.maximum(alphas, 1e-300))
    x      = float(np.log(max(alpha, 1e-300)))

    if x <= logs[0]:
        slope = (ps[1] - ps[0]) / (logs[1] - logs[0])
        p = ps[0] + slope * (x - logs[0])
    elif x >= logs[-1]:
        slope = (ps[-1] - ps[-2]) / (logs[-1] - logs[-2])
        p = ps[-1] + slope * (x - logs[-1])
    else:
        i = int(np.searchsorted(logs, x) - 1)
        i = max(0, min(i, len(ps)-2))
        slope = (ps[i+1] - ps[i]) / (logs[i+1] - logs[i])
        p = ps[i] + slope * (x - logs[i])

    return float(np.clip(p, clamp[0], clamp[1]))

def map_alpha_to_p_log_linear(alpha: float, calib: List[Tuple[float, float]],
                              clamp: Tuple[float, float] = (1.0+1e-6, 1.999)) -> float:
    """
    Least-squares fit of p ≈ A + B * log(alpha) over calibration pairs.
    """
    alphas = np.array([a for _, a in calib], dtype=float)
    ps     = np.array([p for p, _ in calib], dtype=float)
    X = np.vstack([np.ones_like(alphas), np.log(np.maximum(alphas, 1e-300))]).T
    # Solve min ||Xθ - p||_2
    theta, *_ = np.linalg.lstsq(X, ps, rcond=None)
    A, B = theta
    p = float(A + B * np.log(max(alpha, 1e-300)))
    return float(np.clip(p, clamp[0], clamp[1]))

def build_alpha2p(method: str, calib: List[Tuple[float, float]]):
    method = method.strip().lower()
    if method in ("piecewise-log", "piecewise", "pw-log"):
        return lambda a: map_alpha_to_p_piecewise_log(a, calib)
    elif method in ("log-linear", "loglin", "ll"):
        return lambda a: map_alpha_to_p_log_linear(a, calib)
    else:
        raise SystemExit(f"Unknown --alpha2p-method '{method}'. Use 'piecewise-log' or 'log-linear'.")

# ---------- aggregation per (sigma, alpha, lr [, s]) ----------

def aggregate_for_sigma_alpha_lr_s(df: pd.DataFrame, sigma: float, alpha: float, lrcol: str,
                                   lr_val: float, s_val: Optional[int], gen_col: str,
                                   include_nonoptimal: bool = False
                                   ) -> Tuple[pd.DataFrame, Dict[float, pd.DataFrame], Optional[int]]:
    m = (df["sigma"] == sigma) & (df["alpha"] == alpha) & (df[lrcol] == lr_val)
    if s_val is not None and "s" in df.columns:
        m &= (df["s"] == s_val)
    d = df[m].copy()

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

    # ℓ_r curves (unfiltered; r≤p filtering happens later)
    lr_by_r: Dict[float, pd.DataFrame] = {}
    if "l_r" in d.columns and "r" in d.columns:
        r_vals = sorted({float(rv) for rv in d["r"].dropna().unique()})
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

def plot_panel(sigma: float, alpha: float, lrcol: str, lr_val: float, s_val: Optional[int],
               pest: float,
               gen: pd.DataFrame, lr_by_r: Dict[float, pd.DataFrame],
               outdir: Path, gen_label: str, show_pest: bool):

    # Canvas size to match working script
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

    # --- plot only r ≤ p̂(alpha)
    kept = {r: df_r for r, df_r in lr_by_r.items() if r <= pest + 1e-12}

    for idx, (r, df_r) in enumerate(sorted(kept.items(), key=lambda kv: kv[0])):
        base_color  = LR_COLORS[idx % len(LR_COLORS)]
        marker = LR_MARKERS[idx % len(LR_MARKERS)]
        label  = f"{nice_r_label(r)} norm"
        ax2.errorbar(df_r["n"], df_r["mean_lr"], yerr=df_r["std_lr"],
                     marker=marker, linestyle="-", color=base_color,
                     label=label, linewidth=1.6, markersize=5.0, zorder=2,
                     path_effects=HALO)

    ax2.set_ylabel("ℓ_r norm")

    # Legend (figure-level, outside axes)
    h2, l2 = ax2.get_legend_handles_labels()
    handles = h_data + h2
    labels  = l_data + l2
    ncol = 2 if len(labels) <= 6 else 3

    s_str = (f", $s={int(s_val)}$" if s_val is not None else "")
    title = fr"$\sigma={sigma}$, $\alpha={alpha}$, {lrcol}={lr_val}{s_str}"
    if show_pest and np.isfinite(pest):
        title += fr"  ($\hat p(\alpha)\!\approx\!{pest:.2f}$)"
    leg = fig.legend(handles, labels,
                     loc="upper center",
                     bbox_to_anchor=(0.5, 0.98),
                     bbox_transform=fig.transFigure,
                     ncol=ncol, frameon=False, title=title)
    if leg and leg.get_title():
        leg.get_title().set_fontsize(plt.rcParams["axes.labelsize"])

    # Reserve headroom for the legend band
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.70))

    # filename
    out_tag = f"{tag_float(sigma,'sig')}_{tag_float(alpha,'alpha')}_"
    out_tag += f"{lrcol}{tag_float(lr_val,'')}"
    if s_val is not None:
        out_tag += f"_s{int(s_val)}"
    out_png = outdir / f"learning_curves_dln_{out_tag}.png"

    # Save PNG and also a PDF copy (same naming, to plots-pdf/)
    fig.savefig(out_png, dpi=180, bbox_inches="tight", bbox_extra_artists=(leg,))
    pdf_dir = outdir / "plots-pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = pdf_dir / f"learning_curves_dln_{out_tag}.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", bbox_extra_artists=(leg,))

    plt.close(fig)
    print(f"[σ={sigma}, α={alpha}, {lrcol}={lr_val}{', s='+str(int(s_val)) if s_val is not None else ''}] "
          f"→ {out_png} & {out_pdf}  (p̂={pest:.3f}; r≤p: {sorted(kept.keys())})")

# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--csv", required=True, help="Path to combined.csv")
    ap.add_argument("--out", default=None, help="Output directory (default: <csv_dir>/plots)")
    ap.add_argument("--all-status", action="store_true", help="Include non-optimal rows if present")

    # mapping p̂(α)
    ap.add_argument("--alpha2p-method", default="piecewise-log",
                    choices=["piecewise-log", "log-linear"],
                    help="Method to estimate p from alpha")
    ap.add_argument("--calib", default="1.1:0.00102,1.5:0.0664,1.9:0.229",
                    help='Calibration pairs as "p:alpha" comma-separated (default: your trio)')
    ap.add_argument("--show-pest", action="store_true",
                    help="Show the estimated p̂(α) in the panel title")

    # plotting knobs
    ap.add_argument("--lr-col", default=None,
                    help="Learning-rate column name (auto-detect if omitted)")

    args = ap.parse_args()

    csv_path = Path(args.csv)
    outdir = Path(args.out) if args.out else (csv_path.parent / "plots")
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    # Required columns
    needed = ["p", "n", "sigma", "d", "alpha"]  # 'p' may exist in DLN CSV; we ignore it here
    missing = [c for c in ["n", "sigma", "alpha"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")
    gen_col = pick_gen_col(df)
    lrcol = args.lr_col if args.lr_col else pick_lr_col(df)

    # numeric conversions
    df = df.copy()
    for c in ["p","n","r","sigma","d","alpha","s",lrcol]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # calibration & mapper
    calib = parse_calib(args.calib)
    alpha2p = build_alpha2p(args.alpha2p_method, calib)
    print(f"α→p method: {args.alpha2p_method}; calib: {calib}")

    sigmas = np.sort(df["sigma"].dropna().unique())
    alphas = np.sort(df["alpha"].dropna().unique())

    for sigma in sigmas:
        for alpha in alphas:
            pest = float(alpha2p(alpha))
            # collect learning rates present for this (sigma, alpha)
            m_sa = (df["sigma"] == sigma) & (df["alpha"] == alpha)
            lr_vals = np.sort(df.loc[m_sa, lrcol].dropna().unique())

            # s handling (group by s if present, else single None)
            has_s = "s" in df.columns and df.loc[m_sa, "s"].notna().any()
            s_vals = np.sort(df.loc[m_sa, "s"].dropna().unique()) if has_s else np.array([None])

            for lr_val in lr_vals:
                for s_val in s_vals:
                    gen_agg, lr_by_r, d_used = aggregate_for_sigma_alpha_lr_s(
                        df, sigma, alpha, lrcol, lr_val, (int(s_val) if s_val is not None else None),
                        gen_col, include_nonoptimal=args.all_status
                    )
                    if gen_agg.empty:
                        continue
                    plot_panel(sigma, alpha, lrcol, lr_val, (int(s_val) if s_val is not None else None),
                               pest, gen_agg, lr_by_r, outdir,
                               gen_label=("Generalization error" if gen_col=="test_mse" else gen_col),
                               show_pest=args.show_pest)

    print(f"All DLN plots saved under: {outdir.resolve()}")

if __name__ == "__main__":
    main()

