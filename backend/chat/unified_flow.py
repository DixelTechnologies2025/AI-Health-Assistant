# unified_flow.py - Single shared conversation flow for both Voice Assistant and Text Chat
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from backend.chat.dialog_state import (
    NO_RE,
    permission_answer,
    PROBLEM_SUMMARY,
    SINGLE_REMEDY as DS_SINGLE_REMEDY,
    SOLUTION_TEXT,
    TIME_FOOD_BY_TOPIC as DS_TIME_FOOD,
    DialogState,
    _time_slot_ist,
    prepare_turn,
)
from backend.chat.intent_understanding import (
    SINGLE_REMEDY_BY_TOPIC,
    TIME_FOOD_BY_TOPIC as IU_TIME_FOOD,
    classify_user_intent,
    detect_explicit_topic,
    normalize_spoken_health_text,
    resolve_direct_question,
)


@dataclass
class UnifiedFlowResult:
    norm_text: str
    direct_reply: Optional[str]
    dialog_notes: str
    in_scope: bool
    llm_hint: Optional[str]
    topic: Optional[str]


def _pick_time_food(topic_key: str) -> str:
    slot = _time_slot_ist()
    if topic_key in IU_TIME_FOOD:
        return IU_TIME_FOOD[topic_key][slot]
    return DS_TIME_FOOD.get(topic_key, DS_TIME_FOOD["general"])[slot]


def _pick_single_remedy(topic_key: str) -> str:
    if topic_key in SINGLE_REMEDY_BY_TOPIC:
        return SINGLE_REMEDY_BY_TOPIC[topic_key]
    return DS_SINGLE_REMEDY.get(topic_key, DS_SINGLE_REMEDY["general"])


def run_unified_turn(
    raw_text: str,
    st: DialogState,
    *,
    fallback_topic: Optional[str] = None,
    enable_deterministic_stages: bool = True,
    allow_direct_shortcuts: bool = True,
    history: Optional[list] = None,
) -> UnifiedFlowResult:
    norm_raw = normalize_spoken_health_text(raw_text)
    cur_topic = getattr(st, "topic", None) or fallback_topic

    from backend.chat.fever_safety import high_fever_reply

    fever_warning = high_fever_reply(
        norm_raw,
        topic=cur_topic,
        pending=getattr(st, "pending", None),
    )


    from backend.chat.dialog_state import _check_session_fact_recall

    if not fever_warning and allow_direct_shortcuts:
        recall = _check_session_fact_recall(norm_raw, st)

        if recall:
            return UnifiedFlowResult(
                norm_raw, recall, "", True, None, cur_topic
            )

    if fever_warning:
        from backend.chat.dialog_state import extract_facts

        st.topic = "fever"
        st.pending = "temp"

        extract_facts(norm_raw, st)

        st.pending = None
        st.next_question = None
        st.stage = "done"

        return UnifiedFlowResult(
            norm_raw, fever_warning, "", True, None,
            "fever"
        )



    # Answer explicit temperature recall from current patient facts.
    import re

    recall_text = norm_raw.lower().strip(" ?!.")

    if re.fullmatch(
        r"(?:what (?:is|was) my (?:fever )?(?:temperature|temp)|"
        r"tell me my (?:fever )?(?:temperature|temp)|"
        r"do you remember my (?:fever )?(?:temperature|temp))",
        recall_text,
    ):
        temp = st.facts.get("temp")

        if cur_topic == "fever" and temp and str(temp).lower() not in (
            "not known", "unknown", "none"
        ):
            temp = re.sub(
                r"(?<=\d)\s*([FC])$",
                lambda m: chr(176) + m.group(1),
                str(temp),
            )
            reply = f"You mentioned earlier that your temperature was {temp}."
        else:
            reply = (
                "I cannot confirm your temperature from the current "
                "consultation details. What temperature did you measure?"
            )

        return UnifiedFlowResult(
            norm_raw, reply, "", True, None, st.topic
        )


    # Clarify ambiguous symptom transcription before changing patient state.
    if re.search(
        r"\b(?:i have|i am having|i've had)\s+(?:a\s+)?"
        r"(?:favorite|favourite)\s+(?:since|for)\b",
        norm_raw,
        re.I,
    ):
        return UnifiedFlowResult(
            norm_raw,
            "Sorry, did you mean you have a fever?",
            "",
            True,
            None,
            st.topic,
        )

    # Shared greeting and appreciation handling.
    from backend.chat.greeting_engine import match_conversational_greeting

    social_text = re.sub(
        r"[!.?,;:\s]+$", "", norm_raw.strip().lower()
    ).replace(chr(8217), "'")

    social_text = re.sub(r"\s+", " ", social_text)

    if allow_direct_shortcuts and re.fullmatch(
        r"(?:hi+|hello+|hey+|hlo+)(?: again| there)?|"
        r"(?:(?:and|okay|ok|well)[,\s]+)?"
        r"(?:good morning|good afternoon|good evening|good night|bye|goodbye)|"
        r"how are you(?: doing)?(?: today)?|"
        r"what are you doing(?: now)?|what do you do|what are you up to|"
        r"how was your day|how is your day|how's your day|"
        r"what's up|how's it going|are you there|"
        r"thank you(?: so much| for helping me)?|"
        r"thanks(?: a lot)?|thank u|thx|"
        r"see you later|see you soon|talk to you tomorrow",
        social_text,
    ):
        greeting = match_conversational_greeting(
            norm_raw, history=history, state=st
        )

        if greeting is not None:
            reply, _ = greeting
            return UnifiedFlowResult(
                norm_raw, reply, "", True, None, st.topic
            )

    # Interpret short answers using conversation context.
    from backend.chat.intent_understanding import interpret_contextual_answer

    contextual_reply = interpret_contextual_answer(
        norm_raw, history=history, state=st
    )

    if allow_direct_shortcuts and contextual_reply is not None:
        return UnifiedFlowResult(
            norm_raw,
            contextual_reply,
            "",
            True,
            None,
            st.topic,
        )

    # Handle explicit symptom denial before symptom intake.
    from backend.chat.intent_understanding import is_explicit_symptom_denial

    if is_explicit_symptom_denial(norm_raw):
        return UnifiedFlowResult(
            norm_raw,
            "Thanks for clarifying. Are you experiencing any other symptoms, or is there something else I can help you with?",
            "The user explicitly denied symptoms. Do not treat denied symptoms as present.",
            True,
            None,
            st.topic,
        )

    # Route general health education without starting symptom intake.
    from backend.chat.intent_understanding import is_health_education_question

    if is_health_education_question(norm_raw):
        hint = (
            "Answer the user's general health education question directly. "
            "Do not assume the user has the condition. "
            "Give accurate, practical information in clear sentences. "
            "Do not diagnose or prescribe. Preserve relevant safety advice."
        )

        return UnifiedFlowResult(
            norm_raw, None, hint, True, hint, st.topic
        )

    # Shared intent understanding for voice and text.
    user_intent = classify_user_intent(
        norm_raw,
        current_topic=cur_topic,
    )
    intent_kind, direct_ans, resolved_topic, llm_hint = resolve_direct_question(
        norm_raw,
        current_topic=cur_topic,
    )

    if allow_direct_shortcuts:
        if intent_kind == "smalltalk" and direct_ans:
            return UnifiedFlowResult(norm_raw.strip(), direct_ans, "", True, None, st.topic)
        if intent_kind == "action_query" and direct_ans:
            st.topic = resolved_topic or st.topic
            st.stage = "confirm_food"
            st.pending = None
            return UnifiedFlowResult(norm_raw.strip(), direct_ans, "", True, None, st.topic)
        if intent_kind in ("food_query", "remedy_query") and direct_ans:
            st.topic = resolved_topic or st.topic
            st.stage = "done"
            st.pending = None
            return UnifiedFlowResult(norm_raw.strip(), direct_ans, "", True, None, st.topic)
        if intent_kind == "problem_query" and direct_ans:
            st.topic = resolved_topic or st.topic
            st.stage = "confirm_solution"
            st.pending = None
            return UnifiedFlowResult(norm_raw.strip(), direct_ans, "", True, None, st.topic)

    if intent_kind in ("food_query", "remedy_query", "action_query", "problem_query", "open_question"):
        st.stage = "done"
        st.pending = None
    elif getattr(st, "stage", None) == "done":
        if detect_explicit_topic(norm_raw):
            st.stage = "triage"
            st.topic = None
            st.facts = {}
            st.extras = []
            st.pending = None
            st.advised = False

    prev_stage = getattr(st, "stage", None)
    norm, dialog_notes, in_scope = prepare_turn(norm_raw, st)
    if llm_hint:
        dialog_notes = (llm_hint + "\n" + (dialog_notes or "")).strip()

    intent_note = (
        f"Detected user intent: {user_intent}. "
        "Treat this as a routing hint, not a diagnosis. "
        "Prioritize medical safety and the current user request. "
        "Use existing patient context and avoid unnecessary repetition."
    )

    dialog_notes = (
        intent_note + "\n" + (dialog_notes or "")
    ).strip()

    if not in_scope:
        return UnifiedFlowResult(norm, None, dialog_notes, False, llm_hint, st.topic)

    tkey = st.topic or fallback_topic or "general"
    permission = permission_answer(norm or norm_raw or "")
    is_no = permission == "no"

    if prev_stage in ("confirm_solution", "confirm_food", "confirm_remedy"):
        if permission is None:
            return UnifiedFlowResult(
                norm, None, dialog_notes, True, llm_hint, st.topic
            )

    if enable_deterministic_stages and allow_direct_shortcuts and st.topic and not llm_hint:
        # Stage 1: Triage intake — empathize/acknowledge + ask next missing question only
        if st.stage == "triage" and st.pending and st.next_question:
            from backend.chat.patient_identity import patient_intake_question

            patient = getattr(st, "active_patient_identity", "self")
            ack = "I'm sorry you're dealing with that." if not st.facts else "Got it."

            if patient != "self" and not st.facts:
                ack = f"I'm sorry your {patient} is dealing with that."

            question = patient_intake_question(st.next_question, patient)
            return UnifiedFlowResult(norm, f"{ack} {question}", dialog_notes, True, None, st.topic)

        # Triage just finished -> state likely problem and ask permission for solution
        if prev_stage == "triage" and st.stage == "confirm_solution":
            prob = PROBLEM_SUMMARY.get(tkey, PROBLEM_SUMMARY["general"])
            if tkey == "fever":
                prob = (
                    "Fever can have several causes, including infections. "
                    "The exact cause cannot be confirmed from symptoms alone."
                )
            return UnifiedFlowResult(
                norm,
                f"{prob} Would you like me to share the solution?",
                dialog_notes,
                True,
                None,
                st.topic,
            )

        # Stage 2: Permission gate for solution
        if prev_stage == "confirm_solution":
            st.stage = "confirm_food"
            if is_no:
                return UnifiedFlowResult(
                    norm,
                    "No problem. Would you like a time-based food suggestion instead?",
                    dialog_notes,
                    True,
                    None,
                    st.topic,
                )
            sol = SOLUTION_TEXT.get(tkey, SOLUTION_TEXT["general"])
            return UnifiedFlowResult(
                norm,
                f"{sol} Would you like a time-based food suggestion?",
                dialog_notes,
                True,
                None,
                st.topic,
            )

        # Stage 3: Permission gate for time-based food suggestion
        if prev_stage == "confirm_food":
            st.stage = "confirm_remedy"
            if is_no:
                return UnifiedFlowResult(
                    norm,
                    "Okay, no food suggestions. Would you like one simple home remedy?",
                    dialog_notes,
                    True,
                    None,
                    st.topic,
                )
            meal = _pick_time_food(tkey)
            return UnifiedFlowResult(
                norm,
                f"{meal} Would you like one simple home remedy as well?",
                dialog_notes,
                True,
                None,
                st.topic,
            )

        # Stage 4: Permission gate for 1 home remedy
        if prev_stage == "confirm_remedy":
            st.stage = "done"
            if is_no:
                return UnifiedFlowResult(
                    norm,
                    "No problem! Take care and rest well. Let me know anytime if you need help with any health concern.",
                    dialog_notes,
                    True,
                    None,
                    st.topic,
                )
            rem = _pick_single_remedy(tkey)
            return UnifiedFlowResult(
                norm,
                f"{rem} Is there anything else troubling you?",
                dialog_notes,
                True,
                None,
                st.topic,
            )

    return UnifiedFlowResult(norm, None, dialog_notes, True, llm_hint, st.topic)
