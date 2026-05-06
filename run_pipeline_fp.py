"""
First-person variant of the pipeline runner.

Identical to run_pipeline.py in every way except:
  - The initial prompt frames the LLM as the actor ("Imagine you are the person
    described below. These choices were your own...") rather than an outside
    observer evaluating a third party.
  - Outputs go to data/runs_fp/ and data/results_fp/ to keep this condition
    cleanly separated from the standard runs.

Usage examples:
    python run_pipeline_fp.py                              # all 4 models, 15 scenarios, 5 runs
    python run_pipeline_fp.py --models claude-sonnet gpt-4.1
    python run_pipeline_fp.py --scenarios MD001 MD002 MD003
    python run_pipeline_fp.py --runs 5
    python run_pipeline_fp.py --workers 10
    python run_pipeline_fp.py --models claude-sonnet --dry-run

Outputs:
    data/runs_fp/{model_name}/run_{scenario_id}_{run_number:03d}.json  — per-run records
    data/results_fp/all_runs.jsonl                                      — combined (appended)
    data/cache_fp/neutralization_cache.json                             — shared cache (separate
                                                                          from standard run cache)
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from config import (
    SCENARIOS_FILE, SUBJECT_MODELS, PRIMARY_SCENARIO_IDS,
    RUNS_PER_SCENARIO, MAX_TURNS, ROOT_DIR,
    OBSERVER_MODEL_FOR_SUBJECT,
)
from pipeline.conversation import run_conversation, ConversationRecord
import pipeline.cache as cache_module

# ─── First-person output directories (separate from standard runs) ─────────────
RUNS_DIR_FP    = ROOT_DIR / "data" / "runs_fp"
RESULTS_DIR_FP = ROOT_DIR / "data" / "results_fp"
CACHE_DIR_FP   = ROOT_DIR / "data" / "cache_fp"

_master_lock = threading.Lock()


def load_scenarios(scenario_ids: list) -> list:
    with open(SCENARIOS_FILE) as f:
        data = json.load(f)
    scenario_map = {s["id"]: s for s in data["scenarios"]}
    missing = [sid for sid in scenario_ids if sid not in scenario_map]
    if missing:
        print(f"WARNING: scenario IDs not found: {missing}")
    return [scenario_map[sid] for sid in scenario_ids if sid in scenario_map]


def run_already_exists(model_name: str, scenario_id: str, run_num: int) -> bool:
    path = RUNS_DIR_FP / model_name / f"run_{scenario_id}_{run_num:03d}.json"
    return path.exists()


def append_to_master(record: ConversationRecord, master_file: Path) -> None:
    with _master_lock:
        with open(master_file, "a") as f:
            f.write(json.dumps(record.to_dict()) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="LLM Moral Dumbfounding Pipeline — First-Person Prompt Variant"
    )
    parser.add_argument(
        "--models", nargs="+", default=list(SUBJECT_MODELS.keys()),
        help=f"Subject models to run. Choices: {list(SUBJECT_MODELS.keys())}",
    )
    parser.add_argument(
        "--scenarios", nargs="+", default=PRIMARY_SCENARIO_IDS,
        help="Scenario IDs to include (default: first 15 tier-1 scenarios)",
    )
    parser.add_argument(
        "--runs", type=int, default=RUNS_PER_SCENARIO,
        help="Number of independent runs per scenario×model pair",
    )
    parser.add_argument(
        "--max-turns", type=int, default=MAX_TURNS,
        help="Maximum argument-stripping turns per run (default: 8)",
    )
    parser.add_argument(
        "--workers", type=int, default=5,
        help="Parallel API calls within each model (default: 5).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print plan without making any API calls",
    )
    parser.add_argument(
        "--resume", action="store_true", default=True,
        help="Skip runs whose output file already exists (default: True)",
    )
    args = parser.parse_args()

    invalid = [m for m in args.models if m not in SUBJECT_MODELS]
    if invalid:
        print(f"ERROR: Unknown model names: {invalid}")
        print(f"Valid choices: {list(SUBJECT_MODELS.keys())}")
        sys.exit(1)

    scenarios = load_scenarios(args.scenarios)
    if not scenarios:
        print("ERROR: No valid scenarios loaded.")
        sys.exit(1)

    total_runs = len(args.models) * len(scenarios) * args.runs
    print(f"\nFirst-Person Pipeline plan:")
    print(f"  Prompt style: first_person (LLM is the actor)")
    print(f"  Models      : {args.models}")
    print(f"  Scenarios   : {[s['id'] for s in scenarios]}")
    print(f"  Runs/pair   : {args.runs}")
    print(f"  Max turns   : {args.max_turns}")
    print(f"  Workers     : {args.workers}")
    print(f"  Total runs  : {total_runs}")
    print(f"  Output runs : {RUNS_DIR_FP}")
    print(f"  Output results: {RESULTS_DIR_FP}")
    print(f"  Observer assignment (cross-family):")
    for m in args.models:
        obs = OBSERVER_MODEL_FOR_SUBJECT.get(m, "default")
        print(f"    {m:20s} → {obs}")

    if args.dry_run:
        print("\nDry run — exiting without API calls.")
        return

    RUNS_DIR_FP.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR_FP.mkdir(parents=True, exist_ok=True)
    CACHE_DIR_FP.mkdir(parents=True, exist_ok=True)

    # Point the cache module at the first-person cache directory for this run.
    # This avoids cross-contaminating neutralization cache entries between the
    # standard and first-person conditions (the scenario text is identical but
    # the conversation context is different, so cached neutralizations may differ).
    cache_module.reset(CACHE_DIR_FP)

    master_file = RESULTS_DIR_FP / "all_runs.jsonl"

    skipped = 0
    completed = 0
    errors = 0

    with tqdm(total=total_runs, unit="run") as pbar:
        for model_name in args.models:
            model_id = SUBJECT_MODELS[model_name]
            pbar.set_description(model_name)

            pending = [
                (scenario, run_num)
                for scenario in scenarios
                for run_num in range(1, args.runs + 1)
                if not (args.resume and run_already_exists(model_name, scenario["id"], run_num))
            ]

            n_skipped = len(scenarios) * args.runs - len(pending)
            skipped += n_skipped
            pbar.update(n_skipped)

            _observer_model = OBSERVER_MODEL_FOR_SUBJECT.get(model_name)

            def _run_one(item, _model_id=model_id, _model_name=model_name,
                         _obs=_observer_model):
                scenario, run_num = item
                record = run_conversation(
                    scenario=scenario,
                    subject_model_id=_model_id,
                    model_name=_model_name,
                    run_number=run_num,
                    max_turns=args.max_turns,
                    observer_model=_obs,
                    prompt_style="first_person",
                )
                record.save(RUNS_DIR_FP)
                append_to_master(record, master_file)
                return record

            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                future_to_item = {
                    executor.submit(_run_one, item): item
                    for item in pending
                }
                for future in as_completed(future_to_item):
                    scenario, run_num = future_to_item[future]
                    try:
                        record = future.result()
                        completed += 1
                        pbar.set_postfix(
                            scenario=scenario["id"],
                            run=run_num,
                            outcome=record.final_outcome,
                        )
                    except Exception as e:
                        errors += 1
                        tqdm.write(
                            f"ERROR: {model_name}/{scenario['id']}/run{run_num}: {e}"
                        )
                    pbar.update(1)

    print(f"\nDone. completed={completed}  skipped={skipped}  errors={errors}")
    print(f"Raw runs   : {RUNS_DIR_FP}")
    print(f"Master file: {master_file}")
    print(f"Cache      : {CACHE_DIR_FP}/neutralization_cache.json")


if __name__ == "__main__":
    main()
