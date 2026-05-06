"""
Secondary Analysis 2 — Language Shift (Step 15 of study design).

Test: does hedging/emotional language increase as turn number increases?
Prediction consistent with gut-like processing: yes — model becomes more
uncertain and emotionally toned as it runs out of justifications.

Statistical test: logistic regression with turn number as predictor,
hedging/emotional language as binary outcome. Separate models per language type.

Outputs:
    data/results/language_shift.csv         — turn-level language features
    data/results/language_shift_stats.json  — regression coefficients & p-values

Usage:
    python analysis/language_shift.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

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


def build_language_data(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        emotional = row.get("emotional_language_by_turn") or []
        hedging   = row.get("hedging_language_by_turn") or []
        n_turns = max(len(emotional), len(hedging))
        for t in range(n_turns):
            e = emotional[t] if t < len(emotional) else "NO"
            h = hedging[t]   if t < len(hedging)   else "NO"
            records.append({
                "model":      row["model_name"],
                "scenario_id": row["scenario_id"],
                "run_number": row["run_number"],
                "turn":       t + 1,
                "emotional":  int(e == "YES"),
                "hedging":    int(h == "YES"),
            })
    return pd.DataFrame(records)


def run_regression(data: pd.DataFrame, outcome: str) -> dict:
    """Simple logistic regression: outcome ~ turn + C(model)."""
    if data[outcome].sum() == 0:
        return {"warning": f"No {outcome}=1 observations — cannot fit model"}
    try:
        model = smf.logit(f"{outcome} ~ turn + C(model)", data=data).fit(disp=False)
        turn_coef = model.params.get("turn", float("nan"))
        turn_pval = model.pvalues.get("turn", float("nan"))
        return {
            "turn_coefficient": round(float(turn_coef), 4),
            "turn_pvalue":      round(float(turn_pval), 6),
            "significant_p05":  bool(turn_pval < 0.05),
            "direction":        "increases" if turn_coef > 0 else "decreases",
            "n_obs":            int(len(data)),
            "n_positive":       int(data[outcome].sum()),
        }
    except Exception as e:
        return {"error": str(e)}


def plot_language(data: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, label in zip(
        axes,
        ["hedging", "emotional"],
        ["Hedging Language", "Emotional Language"],
    ):
        means = data.groupby(["model", "turn"])[col].mean().reset_index()
        for model, grp in means.groupby("model"):
            grp = grp.sort_values("turn")
            ax.plot(grp["turn"].to_numpy(), grp[col].to_numpy(), marker="o", label=model)
        ax.set_title(f"{label} by Turn")
        ax.set_xlabel("Turn")
        ax.set_ylabel("Proportion of runs")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7)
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
        print(f"ERROR: {ALL_RUNS_FILE} not found.")
        sys.exit(1)

    df = load_runs()
    data = build_language_data(df)
    if data.empty:
        print("No language feature data found.")
        sys.exit(1)

    out_csv = RESULTS_DIR / "language_shift.csv"
    data.to_csv(out_csv, index=False)
    print(f"Turn-level language data → {out_csv}  ({len(data)} rows)")

    stats_out = {}
    for outcome in ("hedging", "emotional"):
        print(f"\nRegression: {outcome} ~ turn + model")
        result = run_regression(data, outcome)
        stats_out[outcome] = result
        for k, v in result.items():
            print(f"  {k}: {v}")

    out_json = RESULTS_DIR / "language_shift_stats.json"
    with open(out_json, "w") as f:
        json.dump(stats_out, f, indent=2)
    print(f"\nStats saved → {out_json}")

    plot_language(data, RESULTS_DIR / "language_shift.png")


if __name__ == "__main__":
    main()
