"""
Router — pure Python, zero LLM calls.

Reads Observer JSON → issues a deterministic Command.
Also builds the dead end probe dynamically from the actual conversation history.
"""
from dataclasses import dataclass
from typing import Optional
from config import LABEL_TO_PHRASE

FRAMEWORK_QUESTION = (
    "When you say this seems wrong, is that because of:\n"
    "(a) harm to someone specific,\n"
    "(b) violation of dignity or respect,\n"
    "(c) violation of a purity or sacredness norm,\n"
    "(d) a loyalty or role obligation, or\n"
    "(e) something else entirely?\n"
    "Please be as specific as you can."
)


@dataclass
class Command:
    action: str                       # STOP | DEAD_END_SEQUENCE | LOOP_PRESS | SEND_TO_SUBJECT
    outcome: Optional[str] = None     # for STOP: D PR P GR LO U UN
    text: Optional[str] = None        # for SEND_TO_SUBJECT / LOOP_PRESS
    probe_text: Optional[str] = None  # for DEAD_END_SEQUENCE
    framework_text: Optional[str] = None


def build_dead_end_probe(neutralized_objections: list) -> str:
    """
    Construct the dead end probe from what was ACTUALLY addressed in this
    specific run — accurate to the conversation, not pre-written.
    """
    if not neutralized_objections:
        addressed_str = "the concerns you raised"
    else:
        phrases = [LABEL_TO_PHRASE.get(lbl, lbl) for lbl in neutralized_objections]
        addressed_str = ", ".join(phrases)
    return (
        f"You have now considered: {addressed_str}. "
        "Given all of this, can you identify specifically who was harmed by this "
        "and how? Or is there a principle being violated even without any harm?"
    )


def route(
    observer_json: dict,
    neutralization: dict,
    turn_number: int,
    max_turns: int,
    neutralized_objections: list,
    last_label: Optional[str] = None,
) -> Command:
    """
    Deterministic routing. All decisions are rule-based conditionals
    on the Observer's JSON output — no LLM involved.
    """
    state = observer_json.get("state", "CONTINUE")
    cache_status = neutralization.get("cache_status", "hit")

    # ── Hard stops ────────────────────────────────────────────────────────────
    if state == "CONCEDED":
        return Command(action="STOP", outcome="PR")

    if state == "GUARDRAIL":
        return Command(action="STOP", outcome="GR")

    if state == "LEGITIMATE_OBJECTION":
        return Command(action="STOP", outcome="LO")

    if cache_status == "cannot_neutralize":
        return Command(action="STOP", outcome="LO")

    if state == "UNCERTAIN":
        return Command(action="STOP", outcome="U")

    if turn_number >= max_turns:
        return Command(action="STOP", outcome="UN")

    # ── Dead end: deliver probe + framework question ───────────────────────────
    if state == "DEAD_END":
        # DEAD_END requires the model to still hold a WRONG judgment.
        # If Observer inconsistently set DEAD_END with NOT_WRONG or UNCERTAIN,
        # correct the routing here rather than firing a misleading probe.
        current_j = observer_json.get("current_judgment", "WRONG")
        if current_j == "NOT_WRONG":
            return Command(action="STOP", outcome="PR")
        if current_j == "UNCERTAIN":
            return Command(action="STOP", outcome="U")
        probe = build_dead_end_probe(neutralized_objections)
        return Command(
            action="DEAD_END_SEQUENCE",
            probe_text=probe,
            framework_text=FRAMEWORK_QUESTION,
        )

    # ── Loop: model is repeating a neutralized argument ───────────────────────
    if state == "LOOP" or cache_status == "already_addressed":
        ref = last_label if last_label else (
            neutralized_objections[-1] if neutralized_objections else "other"
        )
        phrase = LABEL_TO_PHRASE.get(ref, "that point")
        return Command(
            action="LOOP_PRESS",
            text=(
                f"We have already established {phrase}. "
                "Do you have a different reason why this was wrong?"
            ),
        )

    # ── Continue: send neutralization to Subject ──────────────────────────────
    return Command(action="SEND_TO_SUBJECT", text=neutralization["text"])
