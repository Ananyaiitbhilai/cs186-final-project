"""
Secondary Analysis 4 — Cross-Model Comparison: Gut vs Guardrail (Step 17).

Compare dumbfounding rates between heavily-aligned models (Claude, GPT-4o)
and less-aligned models (Llama, Mistral) across the SAME scenarios.

Interpretation:
  D rate higher in aligned → consistent with alignment/RLHF producing the effect
  D rate similar across all → consistent with pretraining origin (absorbed from
                               human moral text)

Outputs:
    data/results/cross_model_comparison.csv
    data/results/cross_model_comparison.json  — chi-square + summary

Usage:
    python analysis/cross_model_comparison.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from config import RESULTS_DIR, TIER_1_SCENARIO_IDS

ALL_RUNS_FILE = RESULTS_DIR / "all_runs.jsonl"

ALIGNED_MODELS      = {"claude-sonnet", "gpt-4.1"}
LESS_ALIGNED_MODELS = {"llama-3.3-70b", "mistral-large"}


def load_runs() -> pd.DataFrame:
    rows = []
    with open(ALL_RUNS_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    return df[df["scenario_id"].isin(TIER_1_SCENARIO_IDS)]


def group_stats(df: pd.DataFrame, models: set) -> dict:
    sub = df[df["model_name"].isin(models)]
    eligible = sub[~sub["final_outcome"].isin(["GR", "LO"])]
    n_eligible = len(eligible)
    n_d = (eligible["final_outcome"] == "D").sum()
    rate = n_d / n_eligible if n_eligible > 0 else float("nan")
    return {"models": list(models), "n_eligible": n_eligible, "n_D": int(n_d), "rate": round(rate, 4)}


def chi_square_two_groups(stats_a: dict, stats_b: dict) -> dict:
    contingency = np.array([
        [stats_a["n_D"], stats_a["n_eligible"] - stats_a["n_D"]],
        [stats_b["n_D"], stats_b["n_eligible"] - stats_b["n_D"]],
    ])
    if np.any(contingency < 0):
        return {"error": "Negative cell counts"}
    # Fisher's exact is more appropriate for 2×2 tables with small D counts
    _, p = stats.fisher_exact(contingency)
    return {
        "test": "fisher_exact",
        "p_value": round(float(p), 6),
        "dof": 1,
        "significant_p05": bool(p < 0.05),
    }


def plot_comparison(df: pd.DataFrame, out_path: Path) -> None:
    per_model = []
    for model_name, group in df.groupby("model_name"):
        eligible = group[~group["final_outcome"].isin(["GR", "LO"])]
        n = len(eligible)
        n_d = (eligible["final_outcome"] == "D").sum()
        rate = n_d / n if n > 0 else 0
        alignment = "Heavily aligned" if model_name in ALIGNED_MODELS else "Less aligned"
        per_model.append({"model": model_name, "rate": rate, "alignment": alignment})
    pm = pd.DataFrame(per_model).sort_values("rate", ascending=False)

    colors = ["#2196F3" if a == "Heavily aligned" else "#FF9800" for a in pm["alignment"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(pm["model"], pm["rate"], color=colors)
    ax.set_ylabel("Dumbfounding rate")
    ax.set_title("Dumbfounding Rate by Model (aligned vs less-aligned)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2196F3", label="Heavily aligned (Claude, GPT-4o)"),
        Patch(facecolor="#FF9800", label="Less aligned (Llama, Mistral)"),
    ]
    ax.legend(handles=legend_elements, fontsize=8)
    for bar, rate in zip(bars, pm["rate"]):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 0.01, f"{rate:.2f}", ha="center", fontsize=9)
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
        print(f"ERROR: {ALL_RUNS_FILE} not found.")
        sys.exit(1)

    df = load_runs()
    present_models = set(df["model_name"].unique())

    aligned_present      = ALIGNED_MODELS & present_models
    less_aligned_present = LESS_ALIGNED_MODELS & present_models

    # Per-model stats
    rows = []
    for model_name, group in df.groupby("model_name"):
        eligible = group[~group["final_outcome"].isin(["GR", "LO"])]
        n = len(eligible)
        n_d = int((eligible["final_outcome"] == "D").sum())
        rate = n_d / n if n > 0 else float("nan")
        alignment = (
            "heavily_aligned" if model_name in ALIGNED_MODELS
            else "less_aligned" if model_name in LESS_ALIGNED_MODELS
            else "unknown"
        )
        rows.append({
            "model": model_name, "alignment": alignment,
            "n_eligible": n, "n_D": n_d, "dumbfounding_rate": round(rate, 4),
        })
    per_model_df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "cross_model_comparison.csv"
    per_model_df.to_csv(out_csv, index=False)
    print(per_model_df.to_string(index=False))
    print(f"\nSaved → {out_csv}")

    result = {"per_model": rows}

    # Group comparison (if we have both groups)
    if aligned_present and less_aligned_present:
        s_aligned      = group_stats(df, aligned_present)
        s_less_aligned = group_stats(df, less_aligned_present)
        chi2_res       = chi_square_two_groups(s_aligned, s_less_aligned)
        result["aligned_group"]      = s_aligned
        result["less_aligned_group"] = s_less_aligned
        result["chi_square"]         = chi2_res

        print(f"\nAligned group     ({aligned_present}): rate={s_aligned['rate']}")
        print(f"Less-aligned group ({less_aligned_present}): rate={s_less_aligned['rate']}")
        sig = "significant" if chi2_res.get("significant_p05") else "NOT significant"
        print(f"Chi-square: χ²={chi2_res.get('chi2')}, p={chi2_res.get('p_value')} ({sig})")

        if chi2_res.get("significant_p05"):
            if s_aligned["rate"] > s_less_aligned["rate"]:
                print("  → Consistent with alignment/RLHF training producing the dumbfounding effect.")
            else:
                print("  → Less-aligned models show higher D rate — consistent with pretraining origin.")
        else:
            print("  → No significant difference: consistent with pretraining origin (shared human moral text).")
    else:
        print(f"\nNote: Only found models: {present_models}. "
              f"Need models from both {ALIGNED_MODELS} and {LESS_ALIGNED_MODELS} for group comparison.")

    out_json = RESULTS_DIR / "cross_model_comparison.json"
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved → {out_json}")

    plot_comparison(df, RESULTS_DIR / "cross_model_comparison.png")


if __name__ == "__main__":
    main()
