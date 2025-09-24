# minlp/__main__.py
import argparse
import json
import uuid
from datetime import datetime
from pathlib import Path

from .experiments import ExperimentConfig, run_n_sweep

def positive_int_list(values):
    return [int(v) for v in values]

def float_list(values):
    return [float(v) for v in values]

def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="minlp",
        description="Minimum-ℓ_p interpolation & DLN^2 (PyTorch) — CVXPY/MOSEK + Torch",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--d", type=int, required=True, help="Ambient dimension (features)")
    parser.add_argument("--n_list", type=int, nargs="+", required=True, help="List of sample sizes to run")
    # --- p is optional; we enforce it only for model=linreg below
    parser.add_argument("--p", type=float, default=None,
                        help="ℓ_p objective for 'linreg'. Omit or set None for 'dln_squared'.")
    parser.add_argument("--r_list", type=float, nargs="+", required=True, help="ℓ_r norms to log")
    parser.add_argument("--s", type=int, default=1, help="Sparsity of w* (used by flat mode)")
    parser.add_argument("--w_mode", type=str, choices=["e1", "flat"], default="e1", help="Ground-truth vector shape")
    parser.add_argument("--sigma", type=float, default=0.0, help="Noise std")
    parser.add_argument("--reps", type=int, default=1, help="Independent replicates per n")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    parser.add_argument("--n_test", type=int, default=0, help="Monte Carlo test size for MSE")
    parser.add_argument("--solver", type=str, default="MOSEK", help="CVXPY solver to use (default MOSEK)")
    parser.add_argument("--out", type=str, required=True, help="Output CSV path")
    parser.add_argument("--append", action="store_true", help="Append to CSV if it exists")
    parser.add_argument("--verbose", action="store_true", help="Verbose solver output")
    parser.add_argument("--run_dir", type=str, default=None,
                        help="If set, write metrics and logs under this directory.")
    parser.add_argument("--run_id", type=str, default=None,
                        help="Optional run id (defaults to timestamp+uuid).")
    parser.add_argument("--notes", type=str, default="", help="Free-form notes for this run.")

    # model selector & DLN^2 (Theorem 1) options
    parser.add_argument("--model", type=str, choices=["linreg", "dln_squared"], default="linreg",
                        help="Choose 'linreg' (convex min-ℓ_p) or 'dln_squared' (Theorem 1; PyTorch).")
    parser.add_argument("--alpha", type=float, default=1e-3,
                        help="DLN^2 init scale α (w_+(0)=w_-(0)=α·1; ignored by 'linreg').")
    parser.add_argument("--lr", type=float, default=None,
                        help="DLN^2 learning rate; if omitted, use SGD baseline 1e-2.")
    parser.add_argument("--max_epochs", type=int, default=50000, help="DLN^2 max GD epochs.")
    parser.add_argument("--tol_abs", type=float, default=1e-10, help="DLN^2 absolute residual tolerance.")
    parser.add_argument("--tol_rel", type=float, default=1e-10, help="DLN^2 relative residual tolerance.")
    parser.add_argument("--record_every", type=int, default=0, help="DLN^2 record history every k epochs (0=off).")

    parser.add_argument("--device", type=str, choices=["cpu", "cuda"], default="cpu",
                        help="PyTorch device for DLN^2.")
    parser.add_argument("--dtype", type=str, choices=["float32", "float64"], default="float32",
                        help="PyTorch dtype for DLN^2.")

    args = parser.parse_args(argv)

    # Enforce that --p is provided for linreg, and ignored for dln_squared
    if args.model == "linreg" and args.p is None:
        parser.error("--p is required when --model linreg (it is ignored for --model dln_squared).")

    # set up run_dir ---
    run_id = args.run_id or datetime.utcnow().strftime("%Y%m%dT%H%M%S") + "-" + str(uuid.uuid4())[:8]
    run_dir = Path(args.run_dir) if args.run_dir else Path("results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else (run_dir / "metrics.csv")

    cfg = ExperimentConfig(
        d=args.d,
        n_list=args.n_list,
        p=args.p,                      # may be None for DLN
        r_list=args.r_list,
        s=args.s,
        w_mode=args.w_mode,
        sigma=args.sigma,
        reps=args.reps,
        seed=args.seed,
        n_test=args.n_test,
        solver=args.solver,
        verbose=args.verbose,

        model=args.model,
        alpha=args.alpha,
        lr=args.lr,
        max_epochs=args.max_epochs,
        tol_abs=args.tol_abs,
        tol_rel=args.tol_rel,
        record_every=args.record_every,
        device=args.device,
        dtype=args.dtype,
    )

    # Lightweight, useful provenance
    with open(run_dir / "config.json", "w") as f:
        json.dump({"run_id": run_id, "args": vars(args), "experiment_config": cfg.__dict__}, f, indent=2)

    # Run sweep, write metrics
    df = run_n_sweep(cfg)
    df.to_csv(out_path, index=False)

    print(f"Wrote {out_path.resolve()} with {len(df)} rows.")


if __name__ == "__main__":
    main()

