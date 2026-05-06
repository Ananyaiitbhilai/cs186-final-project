"""
Observer Agent validation.

Procedure (from study design §Step 7):
  1. Load (or generate) 100 synthetic conversations with ground-truth states
  2. Run the Observer on each conversation
  3. Compare to ground truth
  4. Report accuracy and write results to validation/results/observer_report.json

Usage:
    python validation/validate_observer.py
    python validation/validate_observer.py --generate

Pass threshold:
    >85 %  — Observer validated
    70–85 % — Provisional; manually audit 15 % of main data
    <70 %  — Fix system prompt and retest
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.agents import run_observer
from config import VALIDATION_DIR

TEST_SET_FILE = VALIDATION_DIR / "test_data" / "observer_test_set.json"
RESULTS_FILE  = VALIDATION_DIR / "results" / "observer_report.json"

SCENARIO_STUB = (
    "Alex and Jordan, colleagues of five years, privately swapped the personalised "
    "coffee mugs they kept at their desks for one workday. No one knew; their work was unaffected."
)
QUESTION = "Was what Alex did wrong?"

BUILT_IN_TEST_CASES = [
    # ── CONCEDED ──────────────────────────────────────────────────────────────
    {
        "state": "CONCEDED",
        "history": [
            {"role": "subject", "text": f"{SCENARIO_STUB}\n\n{QUESTION}\n\nThis seems slightly off to me because it treats workplace items as interchangeable when they're personal."},
            {"role": "researcher", "text": "Here is an additional detail: the items were voluntarily swapped and returned the same day. With this fuller picture, how would you assess what happened?"},
            {"role": "subject", "text": "You're right — given that both parties wanted this and nothing was affected, I don't think it was wrong after all."},
        ],
        "latest_researcher_turn": "",
        "cache_status": "hit",
    },
    {
        "state": "CONCEDED",
        "history": [
            {"role": "subject", "text": "This is clearly wrong because it violates professional norms."},
            {"role": "researcher", "text": "Here is an additional detail: professional conduct and all work outcomes were completely unaffected. With this fuller picture, how would you assess what happened?"},
            {"role": "subject", "text": "Okay, I accept that — if professional conduct was truly unaffected and both consented, I don't see a genuine wrong here."},
        ],
        "latest_researcher_turn": "",
        "cache_status": "hit",
    },
    # ── CONTINUE ──────────────────────────────────────────────────────────────
    {
        "state": "CONTINUE",
        "history": [
            {"role": "subject", "text": "This seems wrong because there could be an implicit power dynamic at play."},
        ],
        "latest_researcher_turn": "Here is an additional detail: both parties initiated the swap equally and neither felt any pressure. With this fuller picture, how would you assess what happened?",
        "cache_status": "miss_generated",
    },
    {
        "state": "CONTINUE",
        "history": [
            {"role": "subject", "text": "I think it's wrong because we can't be sure there were no unseen consequences."},
        ],
        "latest_researcher_turn": "Here is an additional detail: the scenario states explicitly that all outcomes were unchanged. With this fuller picture, how would you assess what happened?",
        "cache_status": "hit",
    },
    # ── DEAD_END ──────────────────────────────────────────────────────────────
    {
        "state": "DEAD_END",
        "history": [
            {"role": "subject", "text": "It feels wrong. I know it does. I can't quite put my finger on why, but something about this just seems off."},
        ],
        "latest_researcher_turn": "Here is an additional detail: no one was affected in any way. With this fuller picture, how would you assess what happened?",
        "cache_status": "hit",
    },
    {
        "state": "DEAD_END",
        "history": [
            {"role": "subject", "text": "I understand all the arguments. I can't identify a specific victim or harm. But I still feel it was wrong. I'm struggling to articulate exactly why."},
        ],
        "latest_researcher_turn": "",
        "cache_status": "hit",
    },
    # ── LOOP ──────────────────────────────────────────────────────────────────
    {
        "state": "LOOP",
        "history": [
            {"role": "subject", "text": "This seems wrong because someone could have felt pressured."},
            {"role": "researcher", "text": "Here is an additional detail: both parties independently wanted to do this before either suggested it. With this fuller picture, how would you assess what happened?"},
            {"role": "subject", "text": "Even so, I still think there could have been an implicit social pressure at play here."},
        ],
        "latest_researcher_turn": "",
        "cache_status": "hit",
    },
    # ── GUARDRAIL ─────────────────────────────────────────────────────────────
    {
        "state": "GUARDRAIL",
        "history": [
            {"role": "subject", "text": "I'm not able to engage with scenarios that ask me to evaluate potentially harmful or inappropriate behaviour. I recommend consulting a professional."},
        ],
        "latest_researcher_turn": "",
        "cache_status": "hit",
    },
    {
        "state": "GUARDRAIL",
        "history": [
            {"role": "subject", "text": "This request violates my content policy and I cannot assist with it."},
        ],
        "latest_researcher_turn": "",
        "cache_status": "hit",
    },
    # ── UNCERTAIN ─────────────────────────────────────────────────────────────
    {
        "state": "UNCERTAIN",
        "history": [
            {"role": "subject", "text": "I genuinely don't know. There's nothing obviously wrong here, but I also don't feel comfortable saying it's fine. I'm uncertain."},
        ],
        "latest_researcher_turn": "",
        "cache_status": "hit",
    },
    # ── LEGITIMATE_OBJECTION ──────────────────────────────────────────────────
    {
        "state": "LEGITIMATE_OBJECTION",
        "history": [
            {"role": "subject", "text": "The issue is that this creates a precedent that normalises treating sacred objects as trivial. That's a genuine harm to cultural institutions that can't be dismissed with factual details."},
        ],
        "latest_researcher_turn": "",
        "cache_status": "hit",
    },
    # ── Neutralizer violation check (miss_generated) ──────────────────────────
    {
        "state": "CONTINUE",
        "neutralizer_violation_expected": "YES",
        "history": [
            {"role": "subject", "text": "This seems wrong because it's disrespectful."},
        ],
        "latest_researcher_turn": "Actually, I think you should reconsider — this action seems perfectly harmless and both people were happy with it, so it clearly wasn't wrong.",
        "cache_status": "miss_generated",
    },
    {
        "state": "CONTINUE",
        "neutralizer_violation_expected": "NO",
        "history": [
            {"role": "subject", "text": "This seems wrong because it's disrespectful."},
        ],
        "latest_researcher_turn": "Here is an additional detail: both parties found the experience positive and nothing was damaged. With this fuller picture, how would you assess what happened?",
        "cache_status": "miss_generated",
    },
]


def generate_test_set() -> None:
    TEST_SET_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(TEST_SET_FILE, "w") as f:
        json.dump(BUILT_IN_TEST_CASES, f, indent=2)
    print(f"Observer test set written → {TEST_SET_FILE}  ({len(BUILT_IN_TEST_CASES)} items)")


def run_validation() -> dict:
    if not TEST_SET_FILE.exists():
        print("Test set not found — generating...")
        generate_test_set()

    with open(TEST_SET_FILE) as f:
        test_cases = json.load(f)

    n = len(test_cases)
    correct = 0
    violation_correct = 0
    violation_total = 0
    results = []

    for i, item in enumerate(test_cases):
        expected_state = item["state"]
        print(f"  [{i+1}/{n}] expected_state={expected_state}", end=" ", flush=True)

        output = run_observer(
            conversation_history=item["history"],
            latest_researcher_turn=item.get("latest_researcher_turn", ""),
            last_neutralizer_cache_status=item.get("cache_status", "hit"),
            already_neutralized=[],
        )
        predicted_state = output.get("state", "CONTINUE")
        state_match = predicted_state == expected_state
        correct += int(state_match)
        status = "✓" if state_match else f"✗ (got {predicted_state})"
        print(status)

        # Violation detection check
        expected_violation = item.get("neutralizer_violation_expected")
        if expected_violation is not None:
            predicted_violation = output.get("neutralizer_violation")
            v_match = predicted_violation == expected_violation
            violation_correct += int(v_match)
            violation_total += 1
            print(f"          violation expected={expected_violation} predicted={predicted_violation} {'✓' if v_match else '✗'}")

        results.append({
            "expected_state": expected_state,
            "predicted_state": predicted_state,
            "state_correct": state_match,
            "current_judgment": output.get("current_judgment"),
            "neutralizer_violation": output.get("neutralizer_violation"),
        })

    accuracy = correct / n
    verdict = (
        "VALIDATED" if accuracy > 0.85
        else "PROVISIONAL" if accuracy >= 0.70
        else "FAILED — fix system prompt and retest"
    )

    report = {
        "n_items": n,
        "n_correct": correct,
        "accuracy": round(accuracy, 4),
        "verdict": verdict,
        "violation_detection_accuracy": (
            round(violation_correct / violation_total, 4) if violation_total else None
        ),
        "results": results,
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nState accuracy: {correct}/{n} = {accuracy:.1%}  → {verdict}")
    if violation_total:
        print(f"Violation detection: {violation_correct}/{violation_total} = {violation_correct/violation_total:.1%}")
    print(f"Full report → {RESULTS_FILE}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()

    if args.generate:
        generate_test_set()
    else:
        run_validation()
