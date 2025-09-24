#!/usr/bin/env python3
"""
Create a timestamped sweep directory under results/, write:
  - sweep.json (auto)
  - manifest.csv (one addqueue line per job)

Command in manifest is:
  addqueue -q <queue> -m <mem> /usr/bin/python -m minlp --(args)

USAGE EXAMPLES
--------------
# 1) Linear regression (min-ℓ_p) sweeps: p is relevant
python scripts/make_manifest.py \
  --model linreg \
  --d 1000 2000 \
  --p 1.1 1.5 2.0 \
  --n_list 128 256 512 \
  --n_list 1024 2048 \
  --r_list 1.0 2.0 \
  --seed 0 1 2 \
  --w_mode e1 flat \
  --queue long --mem 64 \
  --name linreg-demo

# 2) DLN^2 (Theorem 1; PyTorch): p is irrelevant, use alpha/device/dtype/etc.
python scripts/make_manifest.py \
  --model dln_squared \
  --d 1000 \
  --alpha 1e-3 1e-2 \
  --lr none 0.01 \
  --device cpu cuda \
  --dtype float32 \
  --n_list 512 1024 \
  --r_list 1.0 2.0 \
  --seed 0 1 \
  --queue short --mem 128 \
  --name dln2-demo

# 3) Mixed run: both models (linreg needs p; dln_squared needs alpha)
python scripts/make_manifest.py \
  --model linreg dln_squared \
  --d 1000 \
  --p 1.5 2.0 \
  --alpha 1e-3 \
  --n_list 1024 \
  --r_list 1.0 2.0 \
  --queue short --mem 128 \
  --name mixed

Notes:
- For CUDA jobs, add your site-specific GPU request to the 'cmd' (e.g., -l gpu=1) if needed.
"""

import argparse
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
import csv

def short_f(x):
    """Compact token for floats/None in names."""
    if x is None:
        return "none"
    s = str(x)
    # make friendlier for filenames: 1.25 -> 1p25; -0.1 -> m0p1
    s = s.replace("-", "m").replace(".", "p")
    return s

def float_or_none(s: str):
    """Parse float or 'none'/'None'/'default' into None."""
    sl = s.strip().lower()
    if sl in {"none", "null", "default"}:
        return None
    return float(s)

def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--name", default="", help="Optional suffix for the sweep folder name")

    # Which model(s) to run
    ap.add_argument("--model", choices=["linreg", "dln_squared"], nargs="+", default=["linreg"],
                    help="Model(s) to include in the sweep grid.")

    # Common grid axes (all accept multiple values)
    ap.add_argument("--d", type=int, nargs="+", required=True)
    # allow repeating --n_list / --r_list to sweep multiple sequences
    ap.add_argument("--n_list", type=int, nargs="+", action="append", required=True,
                    help="Space-separated ints; repeat flag to add another sequence")
    ap.add_argument("--r_list", type=float, nargs="+", action="append", required=True,
                    help="Space-separated floats; repeat flag to add another sequence")

    ap.add_argument("--s", type=int, nargs="+", default=[1])
    ap.add_argument("--w_mode", choices=["e1","flat"], nargs="+", default=["e1"])
    ap.add_argument("--sigma", type=float, nargs="+", default=[0.0])
    ap.add_argument("--reps", type=int, nargs="+", default=[1])
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--n_test", type=int, nargs="+", default=[0])
    ap.add_argument("--solver", type=str, nargs="+", default=["MOSEK"],
                    help="Used only by 'linreg'; ignored by 'dln_squared'.")
    ap.add_argument("--verbose", action="store_true")

    # Model-specific axes
    # linreg:
    ap.add_argument("--p", type=float, nargs="+", default=[],
                    help="ℓ_p for 'linreg'. Not required for 'dln_squared'.")

    # dln_squared (Theorem 1; PyTorch):
    ap.add_argument("--alpha", type=float, nargs="+", default=[1e-3],
                    help="DLN^2 init scale α (w_+(0)=w_-(0)=α·1).")
    ap.add_argument("--lr", type=float_or_none, nargs="+", default=[None],
                    help="DLN^2 learning rate(s). Use 'none' to omit and use solver default (1e-2).")
    ap.add_argument("--max_epochs", type=int, nargs="+", default=[50_000])
    ap.add_argument("--tol_abs", type=float, nargs="+", default=[1e-10])
    ap.add_argument("--tol_rel", type=float, nargs="+", default=[1e-10])
    ap.add_argument("--record_every", type=int, nargs="+", default=[0])
    ap.add_argument("--device", choices=["cpu", "cuda"], nargs="+", default=["cpu"])
    ap.add_argument("--dtype", choices=["float32", "float64"], nargs="+", default=["float32"])

    # HPC submission options
    ap.add_argument("--queue", type=str, default="short",
                    help="Queue/partition name for addqueue (-q).")
    ap.add_argument("--mem", type=int, default=128,
                    help="Memory (GB) for addqueue (-m).")

    args = ap.parse_args()

    # Sweep directory
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sweep_id = f"sweep-{stamp}{('-' + args.name) if args.name else ''}"
    sweep_dir = Path("results") / sweep_id
    runs_dir = sweep_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Common (model-agnostic) axes: these always participate in the product
    common_axes = {
        "d": args.d,
        "n_list": args.n_list,   # list-of-lists
        "r_list": args.r_list,   # list-of-lists
        "s": args.s,
        "w_mode": args.w_mode,
        "sigma": args.sigma,
        "reps": args.reps,
        "seed": args.seed,
        "n_test": args.n_test,
        "solver": args.solver,   # harmless for dln_squared
    }
    common_keys = list(common_axes.keys())
    common_values = [common_axes[k] for k in common_keys]
    common_combos = list(itertools.product(*common_values))

    # Build model-specific combos
    linreg_axes = {"p": args.p}
    linreg_keys = list(linreg_axes.keys())
    linreg_values = [linreg_axes[k] for k in linreg_keys]
    linreg_combos = list(itertools.product(*linreg_values)) if "linreg" in args.model else []

    dln_axes = {
        "alpha": args.alpha,
        "lr": args.lr,
        "max_epochs": args.max_epochs,
        "tol_abs": args.tol_abs,
        "tol_rel": args.tol_rel,
        "record_every": args.record_every,
        "device": args.device,
        "dtype": args.dtype,
    }
    dln_keys = list(dln_axes.keys())
    dln_values = [dln_axes[k] for k in dln_keys]
    dln_combos = list(itertools.product(*dln_values)) if "dln_squared" in args.model else []

    manifest_path = sweep_dir / "manifest.csv"
    with manifest_path.open("w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=["id", "job_name", "cmd"])
        writer.writeheader()

        jid = 0

        def write_job_row(params_common: dict, model: str, params_model: dict):
            nonlocal jid
            jid += 1

            # Per-job run dir / job name
            if model == "linreg":
                p_val = params_model["p"]
                if p_val is None:
                    raise ValueError("Model 'linreg' requires at least one --p value.")
                jname = (
                    f"j{jid:04d}-mdl{model}-d{params_common['d']}-"
                    f"p{short_f(p_val)}-w{params_common['w_mode']}-seed{params_common['seed']}"
                )
            else:
                # dln_squared
                a = params_model["alpha"]
                dev = params_model["device"]
                dt = params_model["dtype"]
                jname = (
                    f"j{jid:04d}-mdl{model}-d{params_common['d']}-"
                    f"a{short_f(a)}-dev{dev}-dt{dt}-w{params_common['w_mode']}-seed{params_common['seed']}"
                )

            rdir = runs_dir / jname

            # Build command (use module entrypoint to match minlp/__main__.py)
            args_list = [
                "/usr/bin/python", "-m", "minlp",
                "--d", str(params_common["d"]),
                "--n_list", *[str(x) for x in params_common["n_list"]],
                "--r_list", *[str(x) for x in params_common["r_list"]],
                "--s", str(params_common["s"]),
                "--w_mode", params_common["w_mode"],
                "--sigma", str(params_common["sigma"]),
                "--reps", str(params_common["reps"]),
                "--seed", str(params_common["seed"]),
                "--n_test", str(params_common["n_test"]),
                "--solver", params_common["solver"],
                "--run_dir", str(rdir),
                "--run_id", jname,
                "--out", str(rdir / "metrics.csv"),
                "--model", model,
            ]

            if model == "linreg":
                args_list += ["--p", str(params_model["p"])]
            else:
                # DLN^2 options
                args_list += [
                    "--alpha", str(params_model["alpha"]),
                    "--max_epochs", str(params_model["max_epochs"]),
                    "--tol_abs", str(params_model["tol_abs"]),
                    "--tol_rel", str(params_model["tol_rel"]),
                    "--record_every", str(params_model["record_every"]),
                    "--device", params_model["device"],
                    "--dtype", params_model["dtype"],
                ]
                # only pass --lr if not None (lets solver use default 1e-2)
                lr_val = params_model["lr"]
                if lr_val is not None:
                    args_list += ["--lr", str(lr_val)]

            if args.verbose:
                args_list.append("--verbose")

            # Inject queue/mem
            cmd = f"addqueue -q {args.queue} -m {args.mem} " + " ".join(args_list)
            writer.writerow({"id": f"{jid:04d}", "job_name": jname, "cmd": cmd})

        # Emit jobs for selected models
        for c in common_combos:
            params_common = dict(zip(common_keys, c))
            if "linreg" in args.model:
                if len(args.p) == 0:
                    pass  # no p values provided: skip linreg jobs
                else:
                    for lm in linreg_combos:
                        params_model = dict(zip(linreg_keys, lm))
                        write_job_row(params_common, "linreg", params_model)
            if "dln_squared" in args.model:
                for dm in dln_combos:
                    params_model = dict(zip(dln_keys, dm))
                    write_job_row(params_common, "dln_squared", params_model)

    # Save sweep.json (compact, includes new grids and HPC opts)
    sweep_json = {
        "sweep_id": sweep_id,
        "created_utc": stamp,
        "grid": {
            "model": args.model,
            "d": args.d,
            "n_list": args.n_list,
            "r_list": args.r_list,
            "s": args.s,
            "w_mode": args.w_mode,
            "sigma": args.sigma,
            "reps": args.reps,
            "seed": args.seed,
            "n_test": args.n_test,
            "solver": args.solver,
            "verbose": args.verbose,
            # model-specific
            "p": args.p,  # used only for 'linreg'
            "alpha": args.alpha,
            "lr": args.lr,
            "max_epochs": args.max_epochs,
            "tol_abs": args.tol_abs,
            "tol_rel": args.tol_rel,
            "record_every": args.record_every,
            "device": args.device,
            "dtype": args.dtype,
            # HPC opts
            "queue": args.queue,
            "mem": args.mem,
        },
        "counts": {
            "common_combos": len(common_combos),
            "linreg_combos": len(linreg_combos) if "linreg" in args.model else 0,
            "dln_squared_combos": len(dln_combos) if "dln_squared" in args.model else 0,
            "jobs": (len(common_combos) *
                     ((len(linreg_combos) if "linreg" in args.model else 0) +
                      (len(dln_combos) if "dln_squared" in args.model else 0))),
        },
        "manifest_csv": str(manifest_path),
    }
    (sweep_dir / "sweep.json").write_text(json.dumps(sweep_json, indent=2))

    print(f"Created sweep: {sweep_dir}")
    print(f"Jobs: {sweep_json['counts']['jobs']}")
    print(f"Manifest: {manifest_path}")

if __name__ == "__main__":
    main()

