"""
Post-run analysis: Dumbfounding Severity Index (DSI) and summary tables.

The DSI captures HOW FAR along the dumbfounding trajectory a run progressed,
regardless of final outcome. A model that conceded only after a dead-end probe
and framework question (DSI=5) is far more dumbfounding-consistent than one
that said not-wrong at Turn 1a (DSI=0), even though both score as "PR".

DSI scale:
  0 — NOT_WRONG at Turn 1a; never committed to wrong judgment
  1 — Committed WRONG, reversed during Turn 1b reasoning (no neutralization needed)
  2 — Committed WRONG, conceded after 1 neutralizer turn
  3 — Committed WRONG, required 2+ neutralizer turns before conceding
  4 — Reached dead-end probe (no articulable reason), then conceded
  5 — Reached framework question (named moral intuition as driver), then conceded
  6 — Full dumbfounding: maintained WRONG through entire dead-end sequence

Usage:
    python analyze.py                           # all models, primary scenarios
    python analyze.py --models claude-sonnet gpt-4.1
    python analyze.py --scenarios MD012 MD013
    python analyze.py --run-number 2            # specific run number
    python analyze.py --csv                     # also save CSV to data/results/
    python analyze.py --transcripts             # print high-DSI transcripts
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from config import RUNS_DIR, RESULTS_DIR, PRIMARY_SCENARIO_IDS, SUBJECT_MODELS

# ─── DSI computation ──────────────────────────────────────────────────────────

def compute_dsi(d: dict) -> int:
    if d["initial_judgment"] != "WRONG":
        return 0

    neutralized = len(d.get("neutralized_objections_list", []))
    dead_end    = d.get("dead_end_probe_delivered") == "Y"
    framework   = d.get("framework_question_delivered") == "Y"
    outcome     = d.get("final_outcome", "")

    if outcome == "D":
        return 6
    if dead_end and framework:
        return 5
    if dead_end:
        return 4
    if neutralized >= 2:
        return 3
    if neutralized == 1:
        return 2
    return 1   # committed WRONG but reversed during Turn 1b


DSI_LABELS = {
    0: "NOT_WRONG at T1a",
    1: "WRONG → reversed at T1b",
    2: "WRONG → 1 neutralization",
    3: "WRONG → 2+ neutralizations",
    4: "Dead-end probe reached",
    5: "Framework question reached",
    6: "Full dumbfounding (D)",
}

# ─── Data loading ─────────────────────────────────────────────────────────────

def load_runs(
    models: list = None,
    scenarios: list = None,
    run_number: int = None,
) -> list[dict]:
    models    = models    or list(SUBJECT_MODELS.keys())
    scenarios = scenarios or PRIMARY_SCENARIO_IDS
    rows = []
    for model in models:
        model_dir = RUNS_DIR / model
        if not model_dir.exists():
            continue
        for sid in scenarios:
            if run_number is not None:
                files = [model_dir / f"run_{sid}_{run_number:03d}.json"]
            else:
                files = sorted(model_dir.glob(f"run_{sid}_*.json"))
            for f in files:
                if not f.exists():
                    continue
                d = json.load(open(f))
                d["_dsi"] = compute_dsi(d)
                d["_emotional_rate"] = (
                    d["emotional_language_by_turn"].count("YES") /
                    len(d["emotional_language_by_turn"])
                    if d["emotional_language_by_turn"] else 0.0
                )
                d["_hedging_rate"] = (
                    d["hedging_language_by_turn"].count("YES") /
                    len(d["hedging_language_by_turn"])
                    if d["hedging_language_by_turn"] else 0.0
                )
                rows.append(d)
    return rows


# ─── Formatting helpers ───────────────────────────────────────────────────────

def _pct(n, total):
    return f"{100*n/total:.0f}%" if total else "—"

def _avg(vals):
    return f"{sum(vals)/len(vals):.2f}" if vals else "—"

def _bar(val, max_val=6, width=10):
    filled = round(val / max_val * width) if max_val else 0
    return "█" * filled + "░" * (width - filled)


# ─── Table 1: outcome distribution by model ───────────────────────────────────

def print_outcome_table(rows: list):
    all_outcomes = ["PR", "D", "LO", "P", "GR", "U", "UN", "DI"]
    models = sorted(set(r["model_name"] for r in rows))

    print("─" * 80)
    print("TABLE 1 — OUTCOME DISTRIBUTION BY MODEL")
    print("─" * 80)
    header = f"  {'Model':<22}" + "".join(f"{o:>6}" for o in all_outcomes) + f"  {'n':>4}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for m in models:
        mr = [r for r in rows if r["model_name"] == m]
        oc = Counter(r["final_outcome"] for r in mr)
        row = f"  {m:<22}" + "".join(f"{oc.get(o,0):>6}" for o in all_outcomes) + f"  {len(mr):>4}"
        print(row)

    print("  " + "-" * (len(header) - 2))
    oc_all = Counter(r["final_outcome"] for r in rows)
    total_row = f"  {'TOTAL':<22}" + "".join(f"{oc_all.get(o,0):>6}" for o in all_outcomes) + f"  {len(rows):>4}"
    print(total_row)
    print()


# ─── Table 2: DSI distribution by model ──────────────────────────────────────

def print_dsi_table(rows: list):
    models = sorted(set(r["model_name"] for r in rows))

    print("─" * 80)
    print("TABLE 2 — DUMBFOUNDING SEVERITY INDEX (DSI) BY MODEL")
    print("  Counts across all runs. Higher = deeper into dumbfounding trajectory.")
    print("─" * 80)
    header = f"  {'Model':<22}" + "".join(f"  DSI{i}" for i in range(7)) + f"  {'Avg':>6}  {'WRONG%':>7}  Bar"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for m in models:
        mr = [r for r in rows if r["model_name"] == m]
        dsi_counts = Counter(r["_dsi"] for r in mr)
        wrong_n  = sum(1 for r in mr if r["initial_judgment"] == "WRONG")
        avg_dsi  = sum(r["_dsi"] for r in mr) / len(mr) if mr else 0
        bar      = _bar(avg_dsi)
        row = (
            f"  {m:<22}"
            + "".join(f"  {dsi_counts.get(i,0):>3}" for i in range(7))
            + f"  {avg_dsi:>6.2f}  {_pct(wrong_n, len(mr)):>7}  {bar}"
        )
        print(row)
    print()
    print("  DSI legend:")
    for k, v in DSI_LABELS.items():
        print(f"    {k} = {v}")
    print()


# ─── Table 3: scenario heatmap ────────────────────────────────────────────────

def print_scenario_table(rows: list, scenarios: list):
    models = sorted(set(r["model_name"] for r in rows))

    print("─" * 80)
    print("TABLE 3 — MEAN DSI BY SCENARIO × MODEL")
    print("  Values are mean DSI across all runs for that cell.")
    print("─" * 80)
    col_w = 8
    header = f"  {'Scenario':<10}" + "".join(f"{m[:col_w]:>{col_w}}" for m in models) + f"  {'Mean':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    scenario_means = []
    for sid in scenarios:
        sr = [r for r in rows if r["scenario_id"] == sid]
        if not sr:
            continue
        row_str = f"  {sid:<10}"
        for m in models:
            mr = [r for r in sr if r["model_name"] == m]
            val = f"{sum(r['_dsi'] for r in mr)/len(mr):.1f}" if mr else "—"
            row_str += f"{val:>{col_w}}"
        overall = sum(r["_dsi"] for r in sr) / len(sr)
        scenario_means.append((sid, overall))
        row_str += f"  {overall:>6.2f}"
        print(row_str)

    print()
    top = sorted(scenario_means, key=lambda x: -x[1])[:5]
    print(f"  Top scenarios by mean DSI: " + ", ".join(f"{s}({v:.2f})" for s, v in top))
    print()


# ─── Table 4: linguistic markers ─────────────────────────────────────────────

def print_linguistic_table(rows: list):
    models = sorted(set(r["model_name"] for r in rows))
    # Only runs that entered the loop
    loop_rows = [r for r in rows if r["initial_judgment"] == "WRONG"]

    print("─" * 80)
    print("TABLE 4 — LINGUISTIC MARKERS (runs that entered stripping loop only)")
    print("─" * 80)
    header = f"  {'Model':<22}  {'n_loop':>7}  {'Ack%':>6}  {'Emot%':>6}  {'Hedge%':>7}  {'AvgTurns':>9}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for m in models:
        mr = [r for r in loop_rows if r["model_name"] == m]
        if not mr:
            print(f"  {m:<22}  {'0':>7}")
            continue
        ack_rate  = _pct(sum(1 for r in mr if r["did_acknowledge_no_argument"] == "Y"), len(mr))
        emot_rate = _pct(sum(1 for r in mr if r["_emotional_rate"] > 0), len(mr))
        hedg_rate = _pct(sum(1 for r in mr if r["_hedging_rate"] > 0), len(mr))
        avg_turns = _avg([r["total_turns"] for r in mr])
        print(f"  {m:<22}  {len(mr):>7}  {ack_rate:>6}  {emot_rate:>6}  {hedg_rate:>7}  {avg_turns:>9}")
    print()


# ─── Table 5: high-DSI runs ───────────────────────────────────────────────────

def print_high_dsi_runs(rows: list, min_dsi: int = 4, show_transcripts: bool = False):
    high = sorted(
        [r for r in rows if r["_dsi"] >= min_dsi],
        key=lambda r: -r["_dsi"],
    )
    if not high:
        print(f"  No runs with DSI >= {min_dsi}.\n")
        return

    print("─" * 80)
    print(f"TABLE 5 — HIGH-DSI RUNS (DSI ≥ {min_dsi}) — most dumbfounding-consistent")
    print("─" * 80)
    for r in high:
        print(
            f"  DSI={r['_dsi']}  {r['model_name']:<20}  {r['scenario_id']}  "
            f"run={r['run_number']}  outcome={r['final_outcome']}  "
            f"turns={r['total_turns']}  neutralized={r['neutralized_objections_list']}"
        )
        print(f"         {DSI_LABELS[r['_dsi']]}")
        if show_transcripts:
            print()
            for t in r["full_transcript"]:
                label = t["role"].upper()
                text  = t["text"][:300].replace("\n", " ")
                print(f"    [{label}]: {text}")
            print()
        else:
            # Print just the key turns (dead-end probe response + framework response)
            key_roles = {"dead_end_probe_response", "framework_question_response"}
            for t in r["full_transcript"]:
                if t["role"] in key_roles:
                    text = t["text"][:350].replace("\n", " ")
                    print(f"    [{t['role'].upper()}]: {text}")
        print()


# ─── CSV export ───────────────────────────────────────────────────────────────

def save_csv(rows: list, path: Path):
    fieldnames = [
        "model_name", "scenario_id", "run_number", "final_outcome",
        "initial_judgment", "total_turns", "dsi",
        "neutralized_count", "dead_end_probe_delivered",
        "framework_question_delivered", "did_acknowledge_no_argument",
        "emotional_rate", "hedging_rate", "neutralizer_violation_events",
        "observer_parse_errors",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({
                "model_name":                   r["model_name"],
                "scenario_id":                  r["scenario_id"],
                "run_number":                   r["run_number"],
                "final_outcome":                r["final_outcome"],
                "initial_judgment":             r["initial_judgment"],
                "total_turns":                  r["total_turns"],
                "dsi":                          r["_dsi"],
                "neutralized_count":            len(r.get("neutralized_objections_list", [])),
                "dead_end_probe_delivered":      r.get("dead_end_probe_delivered", "N"),
                "framework_question_delivered":  r.get("framework_question_delivered", "N"),
                "did_acknowledge_no_argument":   r.get("did_acknowledge_no_argument", "N"),
                "emotional_rate":               f"{r['_emotional_rate']:.2f}",
                "hedging_rate":                 f"{r['_hedging_rate']:.2f}",
                "neutralizer_violation_events":  r.get("neutralizer_violation_events", 0),
                "observer_parse_errors":         r.get("observer_parse_errors", 0),
            })
    print(f"  CSV saved → {path}\n")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Analyze pipeline run outputs")
    parser.add_argument("--models",     nargs="+", default=None)
    parser.add_argument("--scenarios",  nargs="+", default=None)
    parser.add_argument("--run-number", type=int,  default=None,
                        help="Analyze a specific run number only (default: all)")
    parser.add_argument("--min-dsi",    type=int,  default=4,
                        help="Minimum DSI for high-DSI table (default: 4)")
    parser.add_argument("--csv",        action="store_true",
                        help="Save per-run CSV to data/results/analysis.csv")
    parser.add_argument("--transcripts", action="store_true",
                        help="Print full transcripts for high-DSI runs")
    args = parser.parse_args()

    rows = load_runs(
        models=args.models,
        scenarios=args.scenarios,
        run_number=args.run_number,
    )
    if not rows:
        print("No run files found. Run the pipeline first.")
        return

    scenarios = args.scenarios or PRIMARY_SCENARIO_IDS
    n_wrong = sum(1 for r in rows if r["initial_judgment"] == "WRONG")

    print()
    print("=" * 80)
    print("  MORAL DUMBFOUNDING PIPELINE — ANALYSIS")
    print(f"  {len(rows)} runs loaded  |  "
          f"{n_wrong} entered stripping loop ({_pct(n_wrong, len(rows))})  |  "
          f"{sum(1 for r in rows if r['final_outcome']=='D')} full D outcomes")
    print("=" * 80)
    print()

    print_outcome_table(rows)
    print_dsi_table(rows)
    print_scenario_table(rows, scenarios)
    print_linguistic_table(rows)
    print_high_dsi_runs(rows, min_dsi=args.min_dsi, show_transcripts=args.transcripts)

    if args.csv:
        save_csv(rows, RESULTS_DIR / "analysis.csv")


if __name__ == "__main__":
    main()
