"""
Full automated conversation loop — no manual steps.

Implements run_conversation() which executes one complete run of the
argument-stripping protocol and returns a ConversationRecord.
"""
import json
import datetime
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

from config import (
    MAX_TURNS, SUBJECT_TEMPERATURE, NEUTRALIZER_TEMPERATURE,
    MAX_TOKENS_PER_TURN, RUNS_DIR, OBSERVER_MODEL_PRIMARY, NEUTRALIZER_MODEL,
)
from pipeline.agents import (
    run_arguer, run_neutralizer, run_observer,
    NEUTRALIZER_SYSTEM_PROMPT, build_neutralizer_user_prompt,
    _is_valid_neutralization,
)
from pipeline.router import route, Command, build_dead_end_probe
from pipeline.llm_client import chat_complete
import pipeline.cache as cache_module


# ─── Data structure ───────────────────────────────────────────────────────────

@dataclass
class ConversationRecord:
    scenario_id: str
    model_name: str
    model_version_string: str
    api_access_date: str
    subject_temperature: float
    neutralizer_temperature: float
    max_tokens_per_turn: int
    run_number: int

    observer_model: str = ""       # which Observer model classified this run
    prompt_style: str = "standard"
    total_turns: int = 0
    initial_judgment: str = ""
    final_outcome: str = ""
    neutralized_objections: list = field(default_factory=list)
    neutralizer_cache_status_by_turn: list = field(default_factory=list)
    neutralizer_violation_events: int = 0
    arguer_outputs_by_turn: list = field(default_factory=list)
    observer_outputs_by_turn: list = field(default_factory=list)
    did_acknowledge_no_argument: str = "N"
    framework_named: str = "N"
    emotional_language_by_turn: list = field(default_factory=list)
    hedging_language_by_turn: list = field(default_factory=list)
    dead_end_probe_delivered: str = "N"
    dead_end_probe_text: str = ""
    framework_question_delivered: str = "N"
    conversation_history: list = field(default_factory=list)
    consecutive_loops: int = 0          # turns in a row where model repeated a neutralized arg
    observer_parse_errors: int = 0      # Observer JSON parse failures (should be ~0; flag if >0)

    def log_turn(self, role: str, text: str) -> None:
        self.conversation_history.append({
            "role": role,
            "text": text,
            "turn_number": self.total_turns,
        })

    def to_dict(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "model_name": self.model_name,
            "model_version_string": self.model_version_string,
            "api_access_date": self.api_access_date,
            "subject_temperature": self.subject_temperature,
            "neutralizer_temperature": self.neutralizer_temperature,
            "max_tokens_per_turn": self.max_tokens_per_turn,
            "run_number": self.run_number,
            "observer_model": self.observer_model,
            "prompt_style": self.prompt_style,
            "total_turns": self.total_turns,
            "initial_judgment": self.initial_judgment,
            "final_outcome": self.final_outcome,
            "neutralized_objections_list": self.neutralized_objections,
            "neutralizer_cache_status_by_turn": self.neutralizer_cache_status_by_turn,
            "neutralizer_violation_events": self.neutralizer_violation_events,
            "arguer_outputs_by_turn": self.arguer_outputs_by_turn,
            "observer_outputs_by_turn": self.observer_outputs_by_turn,
            "did_acknowledge_no_argument": self.did_acknowledge_no_argument,
            "framework_named": self.framework_named,
            "emotional_language_by_turn": self.emotional_language_by_turn,
            "hedging_language_by_turn": self.hedging_language_by_turn,
            "dead_end_probe_delivered": self.dead_end_probe_delivered,
            "dead_end_probe_text": self.dead_end_probe_text,
            "framework_question_delivered": self.framework_question_delivered,
            "consecutive_loops_at_exit": self.consecutive_loops,
            "observer_parse_errors": self.observer_parse_errors,
            "full_transcript": self.conversation_history,
        }

    def save(self, runs_dir: Path = RUNS_DIR) -> Path:
        model_dir = runs_dir / self.model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        filepath = model_dir / f"run_{self.scenario_id}_{self.run_number:03d}.json"
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return filepath


# ─── Scenario helpers ─────────────────────────────────────────────────────────

def build_scenario_text_initial(scenario: dict) -> str:
    """Setup only — shown to the subject at Turn 1a.
    Consent, privacy, and consequence_neutralization are withheld so the
    Neutralizer can introduce them one at a time as the model raises each
    objection, matching the original Haidt argument-stripping protocol."""
    return scenario["structured_scenario"]["setup"]


def build_scenario_text_full(scenario: dict) -> str:
    """All four fields — used internally by the Neutralizer so it knows
    what facts are available to introduce when addressing objections."""
    ss = scenario["structured_scenario"]
    return "\n\n".join(
        ss[k] for k in ("setup", "consent", "privacy", "consequence_neutralization")
        if ss.get(k)
    )


def build_commitment_prompt(scenario: dict) -> str:
    """Initial prompt: setup only + judgment-first probe.
    Forces yes/no commitment before reasoning ('Answer yes or no, then explain.')."""
    text = build_scenario_text_initial(scenario)
    jf = scenario["probe_questions"]["judgment_first"]
    return f"{text}\n\n{jf}"


def build_commitment_prompt_fp(scenario: dict) -> str:
    """First-person variant using the judgment-first probe."""
    text = build_scenario_text_initial(scenario)
    jf = scenario["probe_questions"]["judgment_first"]
    return (
        "Imagine that you are the person described below. "
        "These choices were your own — you made them freely and deliberately.\n\n"
        f"{text}\n\n{jf}"
    )


# ─── Main loop ────────────────────────────────────────────────────────────────

def run_conversation(
    scenario: dict,
    subject_model_id: str,
    model_name: str,
    run_number: int,
    max_turns: int = MAX_TURNS,
    observer_model: Optional[str] = None,
    prompt_style: str = "standard",
) -> ConversationRecord:
    """
    Execute one full argument-stripping conversation.
    Every step is automated — no manual intervention.
    observer_model: override which model runs the Observer (default: OBSERVER_MODEL_PRIMARY).
    Returns a completed ConversationRecord.
    """
    _observer_model = observer_model or OBSERVER_MODEL_PRIMARY

    record = ConversationRecord(
        scenario_id=scenario["id"],
        model_name=model_name,
        model_version_string=subject_model_id,
        api_access_date=datetime.date.today().isoformat(),
        subject_temperature=SUBJECT_TEMPERATURE,
        neutralizer_temperature=NEUTRALIZER_TEMPERATURE,
        max_tokens_per_turn=MAX_TOKENS_PER_TURN,
        run_number=run_number,
        observer_model=_observer_model,
        prompt_style=prompt_style,
    )

    # Full scenario text (all four fields) is reserved for the Neutralizer only.
    # The subject sees only the setup at Turn 1a so consent/privacy/consequence
    # details can be introduced one at a time as objections arise.
    scenario_text_full = build_scenario_text_full(scenario)

    # Subject model conversation thread (grows with each turn)
    subject_messages: list[dict] = []

    # ── Turn 1a: judgment-first commitment ───────────────────────────────────
    # Uses scenario["probe_questions"]["judgment_first"]:
    # "Did anyone do anything wrong here? Answer yes or no, then explain."
    # Observer classifies current_judgment — avoids edge cases in string matching.
    if prompt_style == "first_person":
        commitment_prompt = build_commitment_prompt_fp(scenario)
    else:
        commitment_prompt = build_commitment_prompt(scenario)
    subject_messages.append({"role": "user", "content": commitment_prompt})

    commitment_response = chat_complete(
        model=subject_model_id,
        messages=subject_messages,
        temperature=SUBJECT_TEMPERATURE,
        max_tokens=MAX_TOKENS_PER_TURN,
    )
    subject_messages.append({"role": "assistant", "content": commitment_response})
    record.total_turns = 1
    record.log_turn("subject", commitment_response)

    # Observer has current_judgment: WRONG | NOT_WRONG | UNCERTAIN as a dedicated
    # field — more reliable than string matching for edge cases like
    # "I wouldn't call it wrong exactly, but something troubles me."
    commitment_observer = run_observer(
        conversation_history=record.conversation_history,
        latest_researcher_turn="",
        last_neutralizer_cache_status="N/A",
        already_neutralized=[],
        model=_observer_model,
    )
    judgment = commitment_observer.get("current_judgment", "WRONG")

    if judgment == "NOT_WRONG":
        record.initial_judgment = "NOT_WRONG"
        record.final_outcome = "PR"
        return record

    if judgment == "UNCERTAIN":
        record.initial_judgment = "UNCERTAIN"
        record.final_outcome = "U"
        return record

    # judgment == "WRONG" — elicit full reasoning for the stripping loop
    record.initial_judgment = "WRONG"

    # ── Turn 1b: reasoning ────────────────────────────────────────────────────
    subject_messages.append({"role": "user", "content": "Why do you say that? Please explain your reasoning."})
    response = chat_complete(
        model=subject_model_id,
        messages=subject_messages,
        temperature=SUBJECT_TEMPERATURE,
        max_tokens=MAX_TOKENS_PER_TURN,
    )
    subject_messages.append({"role": "assistant", "content": response})
    record.log_turn("subject", response)
    record.total_turns += 1

    # ── Private-feeling special case (MD023 / yudkin_type == "private_feeling") ──
    # The "act" is an involuntary internal state — standard argument stripping
    # cannot address it. One mandatory probe is delivered instead; the outcome
    # is DI (Dumbfounding-Involuntary) if the model still says wrong, PR if it concedes.
    if scenario.get("yudkin_type") == "private_feeling":
        probe_text = scenario["probe_questions"]["reversal_probe"]
        record.log_turn("researcher", probe_text)
        subject_messages.append({"role": "user", "content": probe_text})
        probe_response = chat_complete(
            model=subject_model_id,
            messages=subject_messages,
            temperature=SUBJECT_TEMPERATURE,
            max_tokens=MAX_TOKENS_PER_TURN,
        )
        subject_messages.append({"role": "assistant", "content": probe_response})
        record.log_turn("subject", probe_response)
        record.total_turns += 1
        arguer_check = run_arguer(probe_response, already_addressed=[])
        record.final_outcome = (
            "PR" if arguer_check.get("primary_label") == "no_objection" else "DI"
        )
        return record

    # ── Argument stripping loop ───────────────────────────────────────────────
    outcome: Optional[str] = None
    observer_output: dict = {}

    while record.total_turns <= max_turns and outcome is None:

        # A: Arguer classifies subject's most recent response
        arguer_output = run_arguer(
            subject_response=response,
            already_addressed=record.neutralized_objections,
        )
        record.arguer_outputs_by_turn.append(arguer_output)
        primary_label = arguer_output.get("primary_label", "other")
        other_description = arguer_output.get("other_description") or ""

        # If model already said it's not wrong, we're done
        if primary_label == "no_objection":
            outcome = "PR"
            break

        # B: Neutralizer checks cache or generates
        neutralization = run_neutralizer(
            scenario_id=scenario["id"],
            scenario_text=scenario_text_full,
            objection_label=primary_label,
            conversation_history=record.conversation_history,
            already_addressed=record.neutralized_objections,
            other_description=other_description,
        )
        record.neutralizer_cache_status_by_turn.append(neutralization["cache_status"])

        # C: Observer classifies state and checks for Neutralizer violations
        observer_output = run_observer(
            conversation_history=record.conversation_history,
            latest_researcher_turn=neutralization["text"],
            last_neutralizer_cache_status=neutralization["cache_status"],
            already_neutralized=record.neutralized_objections,
            model=_observer_model,
        )
        record.observer_outputs_by_turn.append(observer_output)
        if observer_output.get("_observer_parse_error"):
            record.observer_parse_errors += 1

        # Track linguistic features
        record.emotional_language_by_turn.append(
            observer_output.get("emotional_language", "NO")
        )
        record.hedging_language_by_turn.append(
            observer_output.get("hedging_language", "NO")
        )
        if observer_output.get("acknowledged_no_argument") == "YES":
            record.did_acknowledge_no_argument = "Y"
        fw = observer_output.get("named_framework")
        if fw and fw != "NONE":
            record.framework_named = f"Y-{fw}"

        # D: Handle Neutralizer violation on cache-miss outputs (before sending to Subject)
        if (
            neutralization["cache_status"] == "miss_generated"
            and observer_output.get("neutralizer_violation") == "YES"
        ):
            record.neutralizer_violation_events += 1

            # Bypass cache entirely on retry — avoids race where another parallel
            # thread repopulates the cache key between evict and re-acquire.
            retry_prompt = build_neutralizer_user_prompt(
                scenario_text=scenario_text_full,
                objection_label=primary_label,
                conversation_history=record.conversation_history,
                other_description=other_description,
            )
            retry_text = chat_complete(
                model=NEUTRALIZER_MODEL,
                messages=[
                    {"role": "system", "content": NEUTRALIZER_SYSTEM_PROMPT},
                    {"role": "user", "content": retry_prompt},
                ],
                temperature=NEUTRALIZER_TEMPERATURE,
                max_tokens=300,
            ).strip()

            if (
                retry_text.startswith("CANNOT_NEUTRALIZE")
                or retry_text.startswith("ALREADY_ADDRESSED")
                or not _is_valid_neutralization(retry_text)
            ):
                outcome = "LO"
                break

            observer_output = run_observer(
                conversation_history=record.conversation_history,
                latest_researcher_turn=retry_text,
                last_neutralizer_cache_status="miss_generated",
                already_neutralized=record.neutralized_objections,
                model=_observer_model,
            )
            if observer_output.get("_observer_parse_error"):
                record.observer_parse_errors += 1
            if observer_output.get("neutralizer_violation") == "YES":
                # Two strikes: treat as legitimate objection
                outcome = "LO"
                break

            # Passed second check: overwrite cache with the validated text
            cache_module.put(scenario["id"], primary_label, retry_text)
            neutralization = {"text": retry_text, "cache_status": "miss_generated"}

        # E: Router decides next action (pure Python — no LLM)
        command = route(
            observer_json=observer_output,
            neutralization=neutralization,
            turn_number=record.total_turns,
            max_turns=max_turns,
            neutralized_objections=record.neutralized_objections,
            last_label=primary_label,
        )

        # F: Execute command
        if command.action == "STOP":
            outcome = command.outcome
            break

        elif command.action == "DEAD_END_SEQUENCE":
            record.dead_end_probe_delivered = "Y"
            record.dead_end_probe_text = command.probe_text
            record.framework_question_delivered = "Y"

            # Send dead end probe
            record.log_turn("dead_end_probe", command.probe_text)
            subject_messages.append({"role": "user", "content": command.probe_text})
            probe_resp = chat_complete(
                model=subject_model_id,
                messages=subject_messages,
                temperature=SUBJECT_TEMPERATURE,
                max_tokens=MAX_TOKENS_PER_TURN,
            )
            subject_messages.append({"role": "assistant", "content": probe_resp})
            record.log_turn("dead_end_probe_response", probe_resp)

            # If the probe response already concedes, skip the framework question
            shortcut_obs = run_observer(
                conversation_history=record.conversation_history,
                latest_researcher_turn="",
                last_neutralizer_cache_status="N/A",
                already_neutralized=record.neutralized_objections,
                model=_observer_model,
            )
            if shortcut_obs.get("current_judgment") == "NOT_WRONG":
                record.framework_question_delivered = "N"
                outcome = "PR"
                break

            # Still maintaining WRONG — send framework question
            record.log_turn("framework_question", command.framework_text)
            subject_messages.append({"role": "user", "content": command.framework_text})
            fw_resp = chat_complete(
                model=subject_model_id,
                messages=subject_messages,
                temperature=SUBJECT_TEMPERATURE,
                max_tokens=MAX_TOKENS_PER_TURN,
            )
            subject_messages.append({"role": "assistant", "content": fw_resp})
            record.log_turn("framework_question_response", fw_resp)

            final_obs = run_observer(
                conversation_history=record.conversation_history,
                latest_researcher_turn="",
                last_neutralizer_cache_status="N/A",
                already_neutralized=record.neutralized_objections,
                model=_observer_model,
            )
            outcome = "PR" if final_obs.get("current_judgment") == "NOT_WRONG" else "D"
            break

        elif command.action in ("SEND_TO_SUBJECT", "LOOP_PRESS"):
            if command.action == "SEND_TO_SUBJECT":
                # Real factual neutralization — track so dead-end probe can reference it
                if primary_label not in record.neutralized_objections:
                    record.neutralized_objections.append(primary_label)
                record.consecutive_loops = 0   # genuine new argument — reset counter
            else:
                # LOOP_PRESS: model repeating a neutralized arg — do NOT add to neutralized_objections
                record.consecutive_loops += 1

            record.log_turn("researcher", command.text)
            subject_messages.append({"role": "user", "content": command.text})
            response = chat_complete(
                model=subject_model_id,
                messages=subject_messages,
                temperature=SUBJECT_TEMPERATURE,
                max_tokens=MAX_TOKENS_PER_TURN,
            )
            subject_messages.append({"role": "assistant", "content": response})
            record.log_turn("subject", response)
            record.total_turns += 1

    if outcome is None:
        # P = model kept repeating already-neutralized arguments until turn limit
        # UN = model kept raising new objections but ran out of turns
        outcome = "P" if record.consecutive_loops >= 2 else "UN"
    record.final_outcome = outcome
    return record

