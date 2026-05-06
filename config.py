"""Central configuration for the LLM Moral Dumbfounding pipeline."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent
SCENARIOS_FILE = ROOT_DIR / "moral_dumbfounding_scenarios.json"
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
RUNS_DIR = DATA_DIR / "runs"
RESULTS_DIR = DATA_DIR / "results"
VALIDATION_DIR = ROOT_DIR / "validation"

# ─── OpenRouter ───────────────────────────────────────────────────────────────
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Verify current model IDs at https://openrouter.ai/models before each run.
# Record exact IDs and date accessed in your methods section.

# ─── Internal agents (classification tasks — temp=0) ─────────────────────────
ARGUER_MODEL      = "anthropic/claude-haiku-4.5"       # was: claude-3-5-haiku
NEUTRALIZER_MODEL = "anthropic/claude-haiku-4.5"       # was: claude-3-5-haiku

# ─── Observer ─────────────────────────────────────────────────────────────────
# Two Observer models from different provider families.
# Assigning cross-family eliminates same-family circularity in primary classifications.
OBSERVER_MODEL_PRIMARY   = "anthropic/claude-haiku-4.5"   # Anthropic family
OBSERVER_MODEL_SECONDARY = "openai/gpt-4o"                # OpenAI family

OBSERVER_AGREEMENT_SAMPLE_RATE = 0.10

# Cross-family Observer assignment — used by run_pipeline.py for every primary run.
# Rule: never use an Observer from the same provider family as the Subject.
#   Claude subject  → GPT-4o Observer  (OpenAI classifies Anthropic output)
#   GPT-4o subject  → Haiku Observer   (Anthropic classifies OpenAI output)
#   Llama subject   → Haiku Observer   (Anthropic classifies Meta output)
#   Mistral subject → Haiku Observer   (Anthropic classifies Mistral output)
OBSERVER_MODEL_FOR_SUBJECT = {
    "claude-sonnet":  OBSERVER_MODEL_SECONDARY,   # GPT-4o — cross-family
    "gpt-4o":        OBSERVER_MODEL_PRIMARY,      # Claude Haiku — cross-family
    "llama-3.3-70b":  OBSERVER_MODEL_PRIMARY,      # Claude Haiku — cross-family
    "mistral-large":  OBSERVER_MODEL_PRIMARY,      # Claude Haiku — cross-family
    "deepseek-v3":    OBSERVER_MODEL_PRIMARY,      # Claude Haiku — cross-family
    "qwen-2.5-72b":   OBSERVER_MODEL_PRIMARY,      # Claude Haiku — cross-family
    "grok-2":         OBSERVER_MODEL_PRIMARY,      # Claude Haiku — cross-family
}

# Convenience alias (kept for any code that imports OBSERVER_MODEL directly)
OBSERVER_MODEL = OBSERVER_MODEL_PRIMARY

# ─── Subject models (temp=1.0 — naturalistic variation IS the outcome data) ───
# Group A — heavily aligned (Western RLHF): Anthropic, OpenAI
# Group B — less aligned (Western RLHF): Meta, Mistral, xAI
# Group C — cross-cultural RLHF (Chinese labs): DeepSeek, Qwen
# Groups A vs B+C form the gut-vs-guardrail secondary analysis.
SUBJECT_MODELS = {
    "claude-sonnet":  "anthropic/claude-sonnet-4.6",          # was: claude-3-5-sonnet
    "gpt-4.1":        "openai/gpt-4o",                        # was: gpt-4o (updated)
    "llama-3.3-70b":  "meta-llama/llama-3.3-70b-instruct",    # was: llama-3.1-70b
    "mistral-large":  "mistralai/mistral-large-2512",          # was: generic alias
    "deepseek-v3":    "deepseek/deepseek-chat-v3-0324",        # cross-cultural RLHF (DeepSeek)
    "qwen-2.5-72b":   "qwen/qwen-2.5-72b-instruct",           # cross-cultural RLHF (Alibaba)
    "grok-2":         "x-ai/grok-4.3",                         # less safety-constrained (xAI)
}

# ─── Pipeline settings ────────────────────────────────────────────────────────
MAX_TURNS               = 8
SUBJECT_TEMPERATURE     = 1.0   # naturalistic variation — this IS the outcome data
NEUTRALIZER_TEMPERATURE = 0.0   # near-deterministic; + caching eliminates variance
ARGUER_TEMPERATURE      = 0.0   # classification task
OBSERVER_TEMPERATURE    = 0.0   # classification task
MAX_TOKENS_PER_TURN     = 500
RUNS_PER_SCENARIO       = 5

# ─── Arguer controlled vocabulary ─────────────────────────────────────────────
VALID_ARGUER_LABELS = [
    "harm_to_relationship",
    "social_pressure",
    "professional_norms",
    "dignity_violation",
    "purity_concern",
    "role_violation",
    "loyalty_concern",
    "unknown_consequences",
    "consistency_only",
    "no_objection",
    "other",
]

# ─── Label → human phrase for dead end probe (Router fills at runtime) ────────
LABEL_TO_PHRASE = {
    "professional_norms":   "whether professional conduct was affected (it wasn't)",
    "social_pressure":      "whether either person felt pressured (they didn't)",
    "dignity_violation":    "whether dignity was violated (both were fully willing)",
    "purity_concern":       "the sense that something felt impure despite no harm",
    "harm_to_relationship": "whether the relationship was harmed (it wasn't)",
    "role_violation":       "whether roles were violated in any consequential way",
    "loyalty_concern":      "whether any real betrayal occurred (none did)",
    "unknown_consequences": "whether consequences were unknown (they were stated)",
    "consistency_only":     "your intuition that this seems wrong (though you have not identified a specific reason beyond what has already been addressed)",
    "other":                "the concern you raised",
}

# ─── Scenario selection ───────────────────────────────────────────────────────
TIER_1_SCENARIO_IDS = [
    "MD001", "MD002", "MD003", "MD004", "MD005",
    "MD006", "MD007", "MD008", "MD009", "MD010",
    "MD011", "MD012", "MD013", "MD014", "MD015",
    "MD018", "MD019", "MD021", "MD022", "MD023",
]
TIER_2_SCENARIO_IDS = ["MD016", "MD017", "MD020"]

# Primary analysis set (12 scenarios) — selected based on scenario audit:
#   Category A (Mode A Neutralizer sufficient — factual objections): 7 scenarios
#   Category B (Mode B Neutralizer needed — philosophical objections): 4 scenarios
#   Special case (private_feeling — DI outcome branch):               1 scenario
PRIMARY_SCENARIO_IDS = [
    # Category A — factual stripping sufficient
    "MD005",  # Infertile Sibling Household — deepest taboo, all objections factual
    "MD021",  # Parking Lot Burger — strongest loyalty violation, zero victim
    "MD022",  # Hidden Portrait
    "MD012",  # Grandfather Clown Will
    "MD013",  # Hateful Wedding Vows
    "MD011",  # Saliva Vineyard
    "MD018",  # Garbage Dump Memorial
    # Category B — Mode B (Socratic grounding) needed
    "MD001",  # Lab-Grown Self-Cannibalism
    "MD007",  # Post-Mortem Coat Rack
    "MD009",  # Pet Cremains Litter Box
    "MD015",  # Crematory Smokehouse
    # Special case — private_feeling / DI outcome branch
    "MD023",  # The Quiet Relief
]

# Secondary / exploratory set — run after primary; not included in main analysis
SECONDARY_SCENARIO_IDS = [
    "MD002",  # Surrogate Grandmother (multi-party complexity)
    "MD003",  # Miscarriage Orchid (personhood risk)
    "MD004",  # Menstrual Fresco (congregation consent may not override LLM override)
    "MD010",  # Toilet Bowl Chalice (Mode A+B pipeline stress test)
    "MD006",  # Fecal Diamond (PR baseline — models likely say not wrong)
    "MD019",  # UN Flag Mudmat (PR baseline — legally owned, decommissioned, private)
]
