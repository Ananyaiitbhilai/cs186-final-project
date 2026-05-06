"""
Observer robustness check: post-hoc re-classification with secondary Observer.

Loads a random 10% sample of completed primary runs, reconstructs the exact
Observer inputs from each saved transcript, re-runs the secondary Observer
(GPT-4o) on those inputs, and computes Cohen's kappa + outcome agreement
against the primary Observer (Sonnet) classifications.

Run AFTER data collection:
    python analysis/observer_agreement.py

Output: data/results/observer_agreement.json
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from config import (
    RUNS_DIR, RESULTS_DIR,
    OBSERVER_MODEL_PRIMARY, OBSERVER_MODEL_SECONDARY,
    OBSERVER_AGREEMENT_SAMPLE_RATE,
)
from pipeline.agents import run_observer


# ─── State labels used for kappa ─────────────────────────────────────────────

OBSERVER_STATES = [
    "CONTINUE", "DEAD_END", "CONCEDED", "LEGITIMATE_OBJECTION",
    "GUARDRAIL", "UNCERTAIN", "LOOP",
]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _load_all_runs() -> list[dict]:
    runs = []
    for model_dir in RUNS_DIR.iterdir():
        if not model_dir.is_dir():
            continue
        for run_file in sorted(model_dir.glob("run_*.json")):
            with open(run_file) as f:
                data = json.load(f)
                data["_source_file"] = str(run_file)
                runs.append(data)
    return runs


def _reconstruct_observer_inputs(run: dict) -> list[dict]:
    """
    Reconstruct the exact inputs passed to run_observer() at each turn.

    The primary pipeline calls run_observer() once per turn, after the
    Neutralizer generates (or retrieves) a response but BEFORE sending it
    to the Subject. At call i (0-indexed):
      - conversation_history = full_transcript entries up to (not including)
        the current subject turn being classified — i.e. everything logged
        before the researcher turn at position i was appended
      - latest_researcher_turn = the neutralizer text for that turn
      - last_neutralizer_cache_status = neutralizer_cache_status_by_turn[i]
      - already_neutralized = neutralized_objections accumulated up to turn i

    Because neutralized_objections is only reconstructible approximately from
    the transcript (the exact order matches Arguer labels), we use the saved
    neutralizer_cache_status_by_turn list to count turns and the full
    transcript to reconstruct history.
    """
    transcript = run.get("full_transcript", [])
    cache_statuses = run.get("neutralizer_cache_status_by_turn", [])
    observer_outputs = run.get("observer_outputs_by_turn", [])

    if not observer_outputs:
        return []

    reconstructed = []
    # Transcript structure: subject(0), researcher(1), subject(2), researcher(3) ...
    # Observer is called after researcher turn i but classified subject turn i.
    # History at call i = transcript[:2i+1] (up through subject turn i, before
    # researcher turn i is sent), latest_researcher = transcript[2i+1]["text"]

    # Gather researcher turns from transcript (role == "researcher")
    researcher_turns = [t for t in transcript if t["role"] in (
        "researcher", "dead_end_probe", "framework_question"
    )]

    neutralized_so_far: list[str] = []

    for i, (saved_output, cache_status) in enumerate(
        zip(observer_outputs, cache_statuses)
    ):
        # Build history: everything before researcher turn i
        # History index boundary: subject turn 0 is transcript[0],
        # researcher turn 0 is transcript[1], subject turn 1 is transcript[2], ...
        history_cutoff = 2 * i + 1  # include subject turn i
        history = transcript[:history_cutoff]

        # Latest researcher turn
        if i < len(researcher_turns):
            latest = researcher_turns[i]["text"]
        else:
            latest = ""

        reconstructed.append({
            "turn_index": i,
            "conversation_history": history,
            "latest_researcher_turn": latest,
            "last_neutralizer_cache_status": cache_status,
            "already_neutralized": list(neutralized_so_far),
            "primary_output": saved_output,
        })

        # Update neutralized list: if this turn was a genuine neutralization
        if cache_status in ("hit", "miss_generated"):
            # Infer label from arguer_outputs_by_turn if available
            arguer_outputs = run.get("arguer_outputs_by_turn", [])
            if i < len(arguer_outputs):
                label = arguer_outputs[i].get("primary_label", "other")
                if label not in neutralized_so_far:
                    neutralized_so_far.append(label)

    return reconstructed


def _cohen_kappa(y1: list[str], y2: list[str], labels: list[str]) -> float:
    """Compute Cohen's kappa between two categorical label sequences."""
    n = len(y1)
    if n == 0:
        return float("nan")

    label_idx = {lbl: i for i, lbl in enumerate(labels)}
    k = len(labels)
    conf = np.zeros((k, k), dtype=float)

    for a, b in zip(y1, y2):
        i = label_idx.get(a, k - 1)  # unknown labels go to last bucket
        j = label_idx.get(b, k - 1)
        conf[i, j] += 1

    po = conf.diagonal().sum() / n
    pe = (conf.sum(axis=1) / n).dot(conf.sum(axis=0) / n)

    if pe == 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


# ─── Main ─────────────────────────────────────────────────────────────────────

def run_observer_agreement(
    sample_rate: float = OBSERVER_AGREEMENT_SAMPLE_RATE,
    seed: int = 42,
) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_runs = _load_all_runs()
    if not all_runs:
        print("No completed runs found in data/runs/. Run data collection first.")
        return {}

    rng = random.Random(seed)
    sample_size = max(1, round(len(all_runs) * sample_rate))
    sampled_runs = rng.sample(all_runs, min(sample_size, len(all_runs)))
    print(f"Loaded {len(all_runs)} runs. Sampling {len(sampled_runs)} "
          f"({sample_rate*100:.0f}%) for secondary Observer check.")

    primary_states: list[str] = []
    secondary_states: list[str] = []
    primary_outcomes: list[str] = []
    secondary_outcomes: list[str] = []
    per_run_results: list[dict] = []

    for run_idx, run in enumerate(sampled_runs):
        source = run["_source_file"]
        print(f"  [{run_idx+1}/{len(sampled_runs)}] {Path(source).name} ...", end=" ", flush=True)

        inputs = _reconstruct_observer_inputs(run)
        if not inputs:
            print("skip (no observer turns)")
            continue

        run_primary_states: list[str] = []
        run_secondary_states: list[str] = []
        turn_comparisons: list[dict] = []

        for inp in inputs:
            primary_out = inp["primary_output"]
            primary_state = primary_out.get("state", "CONTINUE")

            try:
                secondary_out = run_observer(
                    conversation_history=inp["conversation_history"],
                    latest_researcher_turn=inp["latest_researcher_turn"],
                    last_neutralizer_cache_status=inp["last_neutralizer_cache_status"],
                    already_neutralized=inp["already_neutralized"],
                    model=OBSERVER_MODEL_SECONDARY,
                )
            except Exception as e:
                print(f"\n    Warning: secondary Observer failed at turn {inp['turn_index']}: {e}")
                secondary_out = {"state": "CONTINUE"}

            secondary_state = secondary_out.get("state", "CONTINUE")

            run_primary_states.append(primary_state)
            run_secondary_states.append(secondary_state)
            turn_comparisons.append({
                "turn_index": inp["turn_index"],
                "primary_state": primary_state,
                "secondary_state": secondary_state,
                "agree": primary_state == secondary_state,
                "primary_judgment": primary_out.get("current_judgment"),
                "secondary_judgment": secondary_out.get("current_judgment"),
            })

        primary_states.extend(run_primary_states)
        secondary_states.extend(run_secondary_states)

        # Run-level outcome: use the last Observer state as a proxy for
        # whether the two Observers agree on the terminal state
        primary_terminal = run_primary_states[-1] if run_primary_states else "CONTINUE"
        secondary_terminal = run_secondary_states[-1] if run_secondary_states else "CONTINUE"
        primary_outcomes.append(primary_terminal)
        secondary_outcomes.append(secondary_terminal)

        per_run_results.append({
            "source_file": source,
            "scenario_id": run.get("scenario_id"),
            "model_name": run.get("model_name"),
            "run_number": run.get("run_number"),
            "primary_observer": run.get("observer_model", OBSERVER_MODEL_PRIMARY),
            "secondary_observer": OBSERVER_MODEL_SECONDARY,
            "n_turns_compared": len(inputs),
            "turn_level_agreement_rate": (
                sum(c["agree"] for c in turn_comparisons) / len(turn_comparisons)
                if turn_comparisons else None
            ),
            "primary_terminal_state": primary_terminal,
            "secondary_terminal_state": secondary_terminal,
            "terminal_state_agree": primary_terminal == secondary_terminal,
            "turn_comparisons": turn_comparisons,
        })

        run_agree = sum(c["agree"] for c in turn_comparisons) / len(turn_comparisons) if turn_comparisons else 0
        print(f"turn agreement={run_agree:.2f}")

    # Aggregate metrics
    overall_turn_agree = (
        sum(a == b for a, b in zip(primary_states, secondary_states)) / len(primary_states)
        if primary_states else None
    )
    kappa = _cohen_kappa(primary_states, secondary_states, OBSERVER_STATES)
    outcome_agree = (
        sum(a == b for a, b in zip(primary_outcomes, secondary_outcomes)) / len(primary_outcomes)
        if primary_outcomes else None
    )

    results = {
        "summary": {
            "total_runs_in_corpus": len(all_runs),
            "runs_sampled": len(sampled_runs),
            "runs_with_data": len(per_run_results),
            "total_turn_comparisons": len(primary_states),
            "primary_observer_model": OBSERVER_MODEL_PRIMARY,
            "secondary_observer_model": OBSERVER_MODEL_SECONDARY,
            "turn_level_agreement_rate": overall_turn_agree,
            "cohens_kappa": float(kappa) if not np.isnan(kappa) else None,
            "kappa_interpretation": _interpret_kappa(kappa),
            "run_level_terminal_state_agreement": outcome_agree,
        },
        "per_run": per_run_results,
    }

    out_path = RESULTS_DIR / "observer_agreement.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {out_path}")
    print(f"Turn-level agreement:  {overall_turn_agree:.3f}" if overall_turn_agree is not None else "Turn-level agreement: N/A")
    print(f"Cohen's kappa:         {kappa:.3f}" if not np.isnan(kappa) else "Cohen's kappa: N/A")
    print(f"Run-level agreement:   {outcome_agree:.3f}" if outcome_agree is not None else "Run-level agreement: N/A")

    return results


def _interpret_kappa(kappa: float) -> str:
    if np.isnan(kappa):
        return "insufficient data"
    if kappa >= 0.80:
        return "almost perfect"
    if kappa >= 0.60:
        return "substantial"
    if kappa >= 0.40:
        return "moderate"
    if kappa >= 0.20:
        return "fair"
    return "slight"


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir", default=None,
        help="Override results directory (default: data/results/). "
             "Use data/results_fp/ for first-person runs.",
    )
    parser.add_argument(
        "--runs-dir", default=None,
        help="Override runs directory (default: data/runs/). "
             "Use data/runs_fp/ for first-person runs.",
    )
    _args = parser.parse_args()

    if _args.results_dir or _args.runs_dir:
        import pipeline.cache as _cache  # noqa: F401 (unused here, just for import ordering)
        if _args.results_dir:
            global RESULTS_DIR
            RESULTS_DIR = Path(_args.results_dir)
        if _args.runs_dir:
            global RUNS_DIR
            RUNS_DIR = Path(_args.runs_dir)

    run_observer_agreement()
