# scripts/collect.py
#!/usr/bin/env python3
"""
Collect a sweep's results into combined.csv (ready for plotting).

USAGE:
  python scripts/collect.py results/sweep-YYYYmmddTHHMMSSZ
  # or omit arg to pick the latest results/sweep-*
"""
import argparse
import json
from pathlib import Path
import pandas as pd

# Meta keys from experiment_config we DO NOT want to replicate per row
EXCLUDE_META_KEYS = {
    "n_list", "r_list",      # redundant: per-line 'n' and 'r' already exist
    # add more if you decide they are noisy:
    # "notes", "run_dir",
}

def newest_sweep(root="results"):
    sweeps = sorted(Path(root).glob("sweep-*"))
    return sweeps[-1] if sweeps else None

def to_scalar(v):
    # Turn lists/dicts into compact JSON so Pandas can broadcast a scalar per row
    if isinstance(v, (list, dict)):
        return json.dumps(v, separators=(",", ":"))
    return v

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dir", nargs="?", help="Path to results/sweep-... directory")
    args = ap.parse_args()

    sweep_dir = Path(args.sweep_dir) if args.sweep_dir else newest_sweep()
    if not sweep_dir or not sweep_dir.exists():
        raise SystemExit("No sweep dir found. Provide one, e.g. results/sweep-YYYYmmddTHHMMSSZ")

    frames = []
    runs_root = sweep_dir / "runs"
    for run_dir in sorted(runs_root.glob("*")):
        m = run_dir / "metrics.csv"
        c = run_dir / "config.json"
        if not (m.exists() and c.exists()):
            continue

        df = pd.read_csv(m)
        cfg = json.loads(c.read_text())

        # Always add sweep_id and run_id explicitly
        df["sweep_id"] = sweep_dir.name
        df["run_id"] = cfg.get("run_id", run_dir.name)

        # Pull experiment_config, but do NOT overwrite columns already in df,
        # and skip noisy/redundant keys like n_list/r_list.
        meta = cfg.get("experiment_config", {})
        for k, v in meta.items():
            if k in EXCLUDE_META_KEYS:
                continue
            if k in df.columns:
                # Respect per-row values from metrics.csv; do not overwrite
                continue
            df[k] = to_scalar(v)

        frames.append(df)

    if not frames:
        raise SystemExit(f"No completed runs under {runs_root}/*/metrics.csv")

    out = pd.concat(frames, ignore_index=True)

    # Drop any redundant list-style columns if they slipped in
    out = out.drop(columns=["n_list", "r_list"], errors="ignore")

    # Bring useful columns forward if present
    front = [
        "sweep_id", "run_id", "d", "p", "w_mode", "s", "sigma", "seed",
        "reps", "n_test", "solver", "model"
    ]
    front = [c for c in front if c in out.columns]
    out = out[front + [c for c in out.columns if c not in front]]

    out_path = sweep_dir / "combined.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path} with {len(out)} rows from {len(frames)} runs.")

if __name__ == "__main__":
    main()

