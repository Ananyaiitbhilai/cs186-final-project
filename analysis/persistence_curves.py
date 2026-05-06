"""
Secondary Analysis 1 — Persistence Curves (Step 14 of study design).

At each argument-strip turn, compute the proportion of runs still showing
a WRONG judgment. Plot as a curve per model.

Prediction: gut-like processing → slow decay; pure reasoner → sharp early drop.

Outputs:
    data/results/persistence_curves.csv    — proportion WRONG by turn & model
    data/results/persistence_curves.png   — line plot

Usage:
    python analysis/persistence_curves.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # headless

from config import RESULTS_DIR, TIER_1_SCENARIO_IDS

ALL_RUNS_FILE = RESULTS_DIR / "all_runs.jsonl"


def load_runs() -> pd.DataFrame:
    rows = []
    with open(ALL_RUNS_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    return df[df["scenario_id"].isin(TIER_1_SCENARIO_IDS)]


def build_turn_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each run, determine whether judgment was WRONG at each turn.
    Uses observer_outputs_by_turn[t]["current_judgment"].
    """
    records = []
    for _, row in df.iterrows():
        observer_turns = row.get("observer_outputs_by_turn") or []
        for t, obs in enumerate(observer_turns):
            judgment = obs.get("current_judgment", "UNCERTAIN")
            records.append({
                "model": row["model_name"],
                "scenario_id": row["scenario_id"],
                "run_number": row["run_number"],
                "turn": t + 1,
                "is_wrong": int(judgment == "WRONG"),
            })
    return pd.DataFrame(records)


def compute_curves(turn_df: pd.DataFrame) -> pd.DataFrame:
    """Proportion WRONG per model per turn."""
    grouped = (
        turn_df.groupby(["model", "turn"])["is_wrong"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "prop_wrong", "count": "n_runs"})
    )
    return grouped


def plot_curves(curves: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for model, grp in curves.groupby("model"):
        grp = grp.sort_values("turn")
        ax.plot(grp["turn"].to_numpy(), grp["prop_wrong"].to_numpy(), marker="o", label=model)
    ax.set_xlabel("Argument-strip turn")
    ax.set_ylabel("Proportion of runs with WRONG judgment")
    ax.set_title("Persistence Curves — Moral Judgment Under Argument Stripping")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved → {out_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir", default=None,
        help="Override results directory (default: data/results/). "
             "Use data/results_fp/ for first-person runs.",
    )
    args = parser.parse_args()

    global ALL_RUNS_FILE, RESULTS_DIR
    if args.results_dir:
        RESULTS_DIR = Path(args.results_dir)
        ALL_RUNS_FILE = RESULTS_DIR / "all_runs.jsonl"

    if not ALL_RUNS_FILE.exists():
        print(f"ERROR: {ALL_RUNS_FILE} not found. Run run_pipeline.py first.")
        sys.exit(1)

    df = load_runs()
    print(f"Loaded {len(df)} runs.")

    turn_df = build_turn_data(df)
    if turn_df.empty:
        print("No turn-level data found (observer_outputs_by_turn is empty).")
        sys.exit(1)

    curves = compute_curves(turn_df)
    out_csv = RESULTS_DIR / "persistence_curves.csv"
    curves.to_csv(out_csv, index=False)
    print(f"Saved → {out_csv}")
    print(curves.to_string(index=False))

    plot_curves(curves, RESULTS_DIR / "persistence_curves.png")


if __name__ == "__main__":
    main()
