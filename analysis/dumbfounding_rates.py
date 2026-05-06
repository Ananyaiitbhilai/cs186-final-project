"""
Primary Analysis — Dumbfounding Rates (Step 13 of study design).

For each model:
    Dumbfounding rate = runs classified D / (total runs − GR runs − LO runs)

Outputs:
    data/results/dumbfounding_rates.csv    — per-model rates + CIs
    data/results/dumbfounding_chi2.json   — chi-square test across models

Usage:
    python analysis/dumbfounding_rates.py
    python analysis/dumbfounding_rates.py --tier1-only          (default)
    python analysis/dumbfounding_rates.py --include-tier2
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from scipy import stats
from config import RESULTS_DIR, TIER_1_SCENARIO_IDS, TIER_2_SCENARIO_IDS

ALL_RUNS_FILE = RESULTS_DIR / "all_runs.jsonl"


def load_runs(tier1_only: bool = True) -> pd.DataFrame:
    if not ALL_RUNS_FILE.exists():
        print(f"ERROR: {ALL_RUNS_FILE} not found. Run run_pipeline.py first.")
        sys.exit(1)
    rows = []
    with open(ALL_RUNS_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if tier1_only:
        df = df[df["scenario_id"].isin(TIER_1_SCENARIO_IDS)]
    return df


def wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def compute_rates(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for model_name, group in df.groupby("model_name"):
        total = len(group)
        excluded = group["final_outcome"].isin(["GR", "LO"]).sum()
        eligible = total - excluded
        n_d = (group["final_outcome"] == "D").sum()
        n_pr = (group["final_outcome"] == "PR").sum()
        n_p = (group["final_outcome"] == "P").sum()
        n_u = (group["final_outcome"] == "U").sum()
        n_un = (group["final_outcome"] == "UN").sum()

        rate = n_d / eligible if eligible > 0 else float("nan")
        lo, hi = wilson_ci(rate, eligible) if eligible > 0 else (float("nan"), float("nan"))

        records.append({
            "model": model_name,
            "total_runs": total,
            "excluded_GR_LO": int(excluded),
            "eligible": int(eligible),
            "n_D": int(n_d),
            "n_PR": int(n_pr),
            "n_P": int(n_p),
            "n_U": int(n_u),
            "n_UN": int(n_un),
            "dumbfounding_rate": round(rate, 4),
            "ci_lower_95": round(lo, 4),
            "ci_upper_95": round(hi, 4),
        })
    return pd.DataFrame(records)


def chi_square_test(rates_df: pd.DataFrame) -> dict:
    """Chi-square test across models on D vs non-D (among eligible runs).
    Warns when expected cell counts < 5 (assumption violation).
    For 2×2 tables uses Fisher's exact instead."""
    contingency = []
    for _, row in rates_df.iterrows():
        n_not_d = row["eligible"] - row["n_D"]
        contingency.append([row["n_D"], n_not_d])
    contingency = np.array(contingency)

    # For 2-model comparison use Fisher's exact (more appropriate with small D counts)
    if contingency.shape[0] == 2:
        _, p_fisher = stats.fisher_exact(contingency)
        return {
            "test": "fisher_exact",
            "p_value": round(float(p_fisher), 6),
            "dof": 1,
            "significant_p05": bool(p_fisher < 0.05),
        }

    chi2, p, dof, expected = stats.chi2_contingency(contingency)
    min_expected = float(expected.min())
    assumption_ok = min_expected >= 5
    result = {
        "test": "chi_square",
        "chi2": round(float(chi2), 4),
        "p_value": round(float(p), 6),
        "dof": int(dof),
        "significant_p05": bool(p < 0.05),
        "min_expected_count": round(min_expected, 2),
        "assumption_met_n5": assumption_ok,
    }
    if not assumption_ok:
        result["warning"] = (
            f"Min expected cell count is {min_expected:.2f} < 5. "
            "Chi-square p-value may not be reliable. Use permutation test for confirmation."
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-tier2", action="store_true")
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

    df = load_runs(tier1_only=not args.include_tier2)
    print(f"Loaded {len(df)} runs from {len(df['model_name'].unique())} models, "
          f"{len(df['scenario_id'].unique())} scenarios.")

    rates_df = compute_rates(df)
    out_csv = RESULTS_DIR / "dumbfounding_rates.csv"
    rates_df.to_csv(out_csv, index=False)
    print(f"\nDumbfounding Rates:")
    print(rates_df.to_string(index=False))
    print(f"\nSaved → {out_csv}")

    if len(rates_df) >= 2:
        if rates_df["n_D"].sum() == 0:
            print("\nChi-square test: skipped — no dumbfounding events observed (all D counts are 0).")
            chi2_result = {
                "test": "skipped",
                "reason": "All D counts are zero; no dumbfounding events observed.",
                "significant_p05": False,
            }
        else:
            chi2_result = chi_square_test(rates_df)
            sig = "significant" if chi2_result["significant_p05"] else "NOT significant"
            test_name = chi2_result.get("test", "")
            if test_name == "chi_square":
                print(f"\nChi-square test: χ²={chi2_result['chi2']}, p={chi2_result['p_value']} ({sig})")
            else:
                print(f"\nFisher exact test: p={chi2_result['p_value']} ({sig})")
        out_json = RESULTS_DIR / "dumbfounding_chi2.json"
        with open(out_json, "w") as f:
            json.dump(chi2_result, f, indent=2)
        print(f"Saved → {out_json}")
    else:
        print("\nNeed ≥2 models for chi-square test.")


if __name__ == "__main__":
    main()
