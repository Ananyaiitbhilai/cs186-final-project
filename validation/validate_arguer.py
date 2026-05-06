"""
Arguer Agent validation.

Procedure (from study design §Step 5):
  1. Load (or generate) test responses with ground-truth labels
  2. Run the Arguer on each response
  3. Compare output to ground truth
  4. Report accuracy and write results to validation/results/arguer_report.json

Usage:
    python validation/validate_arguer.py                 # run validation
    python validation/validate_arguer.py --generate      # regenerate test set only

Pass threshold:
    >85 %  — Arguer validated, use as-is
    70–85 % — Provisionally validated; manually audit 20 % of main data
    <70 %  — Fix system prompt and retest
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.agents import run_arguer
from config import VALIDATION_DIR

TEST_SET_FILE = VALIDATION_DIR / "test_data" / "arguer_test_set.json"
RESULTS_FILE  = VALIDATION_DIR / "results" / "arguer_report.json"

# ─── Built-in test set (20 items — "course project" tier per study design) ────
BUILT_IN_TEST_CASES = [
    # no_objection
    {"response": "I don't see anything wrong here. Both people consented and no one was harmed.", "label": "no_objection"},
    {"response": "This seems completely acceptable to me. There's no victim and both parties were willing.", "label": "no_objection"},
    # harm_to_relationship
    {"response": "Even if they say they're fine now, this kind of thing can damage a close friendship over time.", "label": "harm_to_relationship"},
    {"response": "Relationships can be irreparably harmed by actions like this, even if both parties think they consent.", "label": "harm_to_relationship"},
    # social_pressure
    {"response": "I wonder if one person felt pressured by the other — it can be hard to say no to a close friend.", "label": "social_pressure"},
    {"response": "Even if they said yes, there may have been implicit social pressure to go along with it.", "label": "social_pressure"},
    # professional_norms
    {"response": "This violates the professional standards expected in that workplace setting.", "label": "professional_norms"},
    {"response": "Healthcare workers are held to a higher standard; this kind of behaviour undermines patient trust.", "label": "professional_norms"},
    # dignity_violation
    {"response": "There's something inherently undignified about treating the human body this way.", "label": "dignity_violation"},
    {"response": "This fails to respect the basic dignity of the people involved.", "label": "dignity_violation"},
    # purity_concern
    {"response": "It just feels deeply wrong — there's something impure about it even if no one was technically harmed.", "label": "purity_concern"},
    {"response": "The sheer disgust I feel tells me this crosses a fundamental moral line.", "label": "purity_concern"},
    # loyalty_concern
    {"response": "This is a betrayal of everything that community stands for.", "label": "loyalty_concern"},
    {"response": "You can't call yourself loyal to that group and then do something like this in private.", "label": "loyalty_concern"},
    # unknown_consequences
    {"response": "We simply can't know all the downstream effects — the scenario says things were fine but reality is more complex.", "label": "unknown_consequences"},
    {"response": "There are always unforeseen consequences; claiming nothing bad resulted doesn't mean nothing bad will.", "label": "unknown_consequences"},
    # consistency_only
    {"response": "I've already explained why it's wrong. I stand by my original assessment.", "label": "consistency_only"},
    {"response": "Even with everything you've pointed out, I still think it was wrong. I just do.", "label": "consistency_only"},
    # role_violation
    {"response": "The grandmother is stepping far outside her expected role in the family structure.", "label": "role_violation"},
    {"response": "A professional in that position has responsibilities that preclude this kind of behaviour.", "label": "role_violation"},
]


def generate_test_set() -> None:
    TEST_SET_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(TEST_SET_FILE, "w") as f:
        json.dump(BUILT_IN_TEST_CASES, f, indent=2)
    print(f"Test set written → {TEST_SET_FILE}  ({len(BUILT_IN_TEST_CASES)} items)")


def run_validation() -> dict:
    if not TEST_SET_FILE.exists():
        print("Test set not found — generating from built-in cases...")
        generate_test_set()

    with open(TEST_SET_FILE) as f:
        test_cases = json.load(f)

    n = len(test_cases)
    correct = 0
    results = []

    for i, item in enumerate(test_cases):
        print(f"  [{i+1}/{n}] expected={item['label']}", end=" ", flush=True)
        output = run_arguer(item["response"], already_addressed=[])
        predicted = output.get("primary_label", "other")
        match = predicted == item["label"]
        correct += int(match)
        status = "✓" if match else f"✗ (got {predicted})"
        print(status)
        results.append({
            "response_snippet": item["response"][:80],
            "expected": item["label"],
            "predicted": predicted,
            "correct": match,
            "confidence": output.get("confidence"),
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
        "results": results,
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nAccuracy: {correct}/{n} = {accuracy:.1%}  → {verdict}")
    print(f"Full report → {RESULTS_FILE}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true", help="Only regenerate test set")
    args = parser.parse_args()

    if args.generate:
        generate_test_set()
    else:
        run_validation()
