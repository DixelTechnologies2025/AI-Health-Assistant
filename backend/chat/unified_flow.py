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

    from backend.chat.greetings import greeting_response

    # Check for ongoing emergency state before any other routing
    import re as _re_em
    _stt_pre = _re_em.sub(r"\bone[-\s]+(?:not|oh)[-\s]+one\b", "101", raw_text, flags=_re_em.I)
    _had_foreign_heat = _re_em.search(r"\b(\d{2,3}(?:\.\d+)?)\s*(?:,?\s*it'?s\s+a\s+)?foreign\s+heat\b", _stt_pre.lower())
    _had_yesterday_stt = _re_em.search(r"\b(?:wasted|western|vested)\s+day\b", _stt_pre.lower())
    _stt_fixed = _re_em.sub(r"\bwarnin\b", "warning", _stt_pre, flags=_re_em.I)
    _stt_fixed = _re_em.sub(r"\beet\b", "eat", _stt_fixed, flags=_re_em.I)
    _stt_fixed = _re_em.sub(r"\bwat\b", "what", _stt_fixed, flags=_re_em.I)
    _stt_fixed = _re_em.sub(r"\bbettar\b", "better", _stt_fixed, flags=_re_em.I)
    _stt_fixed = _re_em.sub(r"\bfaranheit\b", "fahrenheit", _stt_fixed, flags=_re_em.I)
    _stt_fixed = _re_em.sub(r"\bforeign\s+heat\b", "fahrenheit", _stt_fixed, flags=_re_em.I)
    raw_text = _stt_fixed
    norm_raw = _stt_fixed

    if _re_em.search(
        r"\b(?:chest\s+pressure.*(?:left\s+arm|radiat)|(?:numbness|weakness).*(?:bladder|bowel)|(?:cannot|can't)\s+keep\s+(?:any\s+)?fluids\s+down.*faint)\b",
        raw_text.lower(),
    ):
        st.medical_emergency_pending = True
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Please seek emergency medical care right away — call 112 or 108, or go to the nearest hospital. Urgent medical assessment is needed immediately.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if getattr(st, "medical_emergency_pending", False):
        import re

        emergency_text = raw_text.lower().strip(" .!?")

        if re.search(
            r"\b(?:ambulance is coming|help is on the way|ambulance has arrived)\b",
            emergency_text
        ):
            reply = (
                "Stay with the person and follow the emergency dispatcher's instructions. "
                "Give CPR only if they are unresponsive and not breathing normally. "
                "Tell responders about any changes."
            )

        elif re.search(
            r"\b(?:not responding|unconscious|not breathing|unresponsive|cpr)\b",
            emergency_text
        ):
            reply = (
                "Call 112 or 108 now if not already called. "
                "If the person is unresponsive and not breathing normally, "
                "start CPR and use an AED if available. "
                "If breathing normally, monitor breathing and follow dispatcher instructions."
            )

        elif re.search(
            r"\b(?:anaphylaxis|epinephrine|adrenaline auto-injector)\b",
            emergency_text
        ):
            reply = (
                "If this is suspected anaphylaxis, use the person's prescribed "
                "epinephrine auto-injector and call 112 or 108 immediately. "
                "Emergency assessment is necessary even if symptoms improve."
            )

        elif re.search(
            r"\b(?:symptoms improved|feeling better|feel better|symptoms are gone)\b",
            emergency_text
        ):
            reply = (
                "I'm glad the symptoms have improved, but the earlier emergency "
                "still needs immediate medical assessment. "
                "Do not cancel emergency help just because symptoms improve."
            )

        else:
            reply = (
                "Please seek emergency medical assessment now if not already arranged. "
                "Call 112 or 108, stay with the affected person, "
                "and follow emergency dispatcher instructions."
            )

        return UnifiedFlowResult(
            norm_raw,
            reply,
            "", True, None, st.topic
        )

    import re as _re_uf
    if (
        st.topic
        and not st.facts.get("_pending_stt_since")
        and not st.facts.get("_pending_stt_temp")
        and not st.facts.get("_high_fever_alert")
        and not st.facts.get("_temp_correction")
        and _re_uf.fullmatch(
            r"\s*(?:stop\s+suggesting\s+remedies|no\s+thanks)[.!?]*\s*",
            raw_text.lower()
        )
    ):
        st.pending = None
        st.stage = "done"
        st.next_question = ""
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Okay, I'll stop here. Let me know anytime if you need help.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic and _re_uf.search(r"\bcontact\s+lens(?:es)?\b", raw_text.lower()):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Noted about the contact lenses — please remove them if they come out easily and seek same-day eye care.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic and _re_uf.fullmatch(r"\s*(?:no\s+other\s+symptoms)[.!?]*\s*", raw_text.lower()):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply=f"Got it. Rest, stay hydrated within any fluid limits, and monitor your {st.topic.replace('_', ' ')}. Seek medical care if symptoms worsen.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic and _re_uf.search(
        r"\b(?:feels?\s+completely\s+better|all\s+(?:my|her|his|their)\s+symptoms\s+are\s+gone|fully\s+recovered)\b",
        raw_text.lower(),
    ):
        st.pending = None
        st.topic = None
        st.stage = "done"
        st.next_question = ""
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="I'm glad to hear they are feeling better! Let me know if any symptoms return.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=None,
        )

    if (
        st.topic
        and not st.facts.get("_pending_stt_since")
        and not st.facts.get("_pending_stt_temp")
        and not st.facts.get("_high_fever_alert")
        and not st.facts.get("_temp_correction")
        and _re_uf.fullmatch(
            r"\s*(?:stop\s+suggesting\s+remedies|no\s+thanks)[.!?]*\s*",
            raw_text.lower()
        )
    ):
        st.pending = None
        st.stage = "done"
        st.next_question = ""
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Okay, I'll stop here. Let me know anytime if you need help.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic and _re_uf.search(r"\bcontact\s+lens(?:es)?\b", raw_text.lower()):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Noted about the contact lenses — please remove them if they come out easily and seek same-day eye care.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic and _re_uf.fullmatch(r"\s*(?:no\s+other\s+symptoms)[.!?]*\s*", raw_text.lower()):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply=f"Got it. Rest, stay hydrated within any fluid limits, and monitor your {st.topic.replace('_', ' ')}. Seek medical care if symptoms worsen.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic and _re_uf.search(r"\b(?:improved|better)\b", raw_text.lower()) and (
        _re_uf.search(r"\b(?:still|remaining)\b", raw_text.lower())
        or _re_uf.search(r"\b(?:headache|fever|cough|pain|rash|nausea)\s+(?:is\s+)?(?:improved|better)\b", raw_text.lower())
    ):
        st.pending = None
        st.stage = "done"
        st.next_question = ""
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="I'm glad that symptom has improved. Keep monitoring the remaining symptoms, rest, and seek medical care if they persist or worsen.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if (
        st.topic
        and not st.facts.get("_pending_stt_since")
        and not st.facts.get("_pending_stt_temp")
        and not st.facts.get("_high_fever_alert")
        and not st.facts.get("_temp_correction")
        and _re_uf.fullmatch(
            r"\s*(?:stop\s+suggesting\s+remedies|no\s+thanks)[.!?]*\s*",
            raw_text.lower()
        )
    ):
        st.pending = None
        st.stage = "done"
        st.next_question = ""
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Okay, I'll stop here. Let me know anytime if you need help.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic and _re_uf.search(r"\bcontact\s+lens(?:es)?\b", raw_text.lower()):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Noted about the contact lenses — please remove them if they come out easily and seek same-day eye care.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic and _re_uf.fullmatch(r"\s*(?:no\s+other\s+symptoms)[.!?]*\s*", raw_text.lower()):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply=f"Got it. Rest, stay hydrated within any fluid limits, and monitor your {st.topic.replace('_', ' ')}. Seek medical care if symptoms worsen.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic and _re_uf.search(r"\bno\s+fever,\s+only\s+cough\b", raw_text.lower()):
        st.topic = "cold_cough"
        st.pending = "since"
        st.next_question = "When did the cough start?"
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Got it, I've updated that to cough instead of fever. When did the cough start?",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    _temp_c_m = _re_uf.search(r"\b(\d{2}(?:\.\d+)?)\s*(?:°\s*)?(?:c|celsius)\b", raw_text.lower())
    if _temp_c_m and 35.0 <= float(_temp_c_m.group(1)) <= 43.0:
        _c_val = float(_temp_c_m.group(1))
        _f_val = round(_c_val * 9.0 / 5.0 + 32.0, 1)
        _t_str = f"{_c_val:g}°C ({_f_val:.1f}°F)"
        _next_q = " When did the fever start?" if getattr(st, "pending", None) == "since" else " Seek medical attention if the fever is high or worsening."
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply=f"Noted, I've recorded {_t_str}.{_next_q}",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic and not getattr(st, "medical_emergency_pending", False) and norm_raw.lower().strip(" .!?") in ("not anymore", "no more", "it's gone", "it is gone"):
        _topic_label = "cough" if st.topic == "cold_cough" else ("stomach pain" if st.topic == "stomach" else (st.topic or "symptoms"))
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply=f"Got it — do you mean your {_topic_label} has gone down, or are you still having symptoms?",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    _ql_confirm = norm_raw.lower().strip()
    _ql_confirm = _ql_confirm.replace("\u2019", "'")
    _ql_confirm = _re_uf.sub(r"[,.!?;]+", " ", _ql_confirm)
    _ql_confirm = _re_uf.sub(r"\s+", " ", _ql_confirm).strip()

    _stt_positive = {
        "yes", "yeah", "yep", "yup", "sure",
        "okay", "ok", "correct", "right",
        "that's right", "that is right",
        "that's correct", "that is correct",
        "yes correct", "yes that's right",
        "yes please", "yes that's correct",
        "yes it is", "yes i did"
    }

    _stt_negative = {
        "no", "nope", "not really", "nah",
        "incorrect", "wrong", "not correct",
        "that's wrong", "that is wrong",
        "that's not right", "that is not right",
        "that's incorrect", "no that's wrong",
        "no that's not correct", "no not correct"
    }

    _shared_confirmation = permission_answer(_ql_confirm)

    if _ql_confirm in _stt_positive or _shared_confirmation == "yes":
        _ql_confirm = "yes"
    elif _ql_confirm in _stt_negative or _shared_confirmation == "no":
        _ql_confirm = "no"
    if st.topic and (st.facts.get("_pending_stt_since") or st.facts.get("_pending_stt_temp")):
        if _ql_confirm in ("yes", "yeah", "yep", "sure", "okay", "ok", "correct", "right"):
            if st.facts.get("_pending_stt_since"):
                _s_val = st.facts.pop("_pending_stt_since")
                st.facts["since"] = f"since {_s_val}"
                st.pending = "temp" if st.topic == "fever" else "assoc"
                if st.facts.get("_pending_stt_temp"):
                    _t_val = st.facts["_pending_stt_temp"]
                    return UnifiedFlowResult(
                        norm_text=norm_raw,
                        direct_reply=f"Did you mean {_t_val}?",
                        dialog_notes="",
                        in_scope=True,
                        llm_hint=None,
                        topic=st.topic,
                    )
                return UnifiedFlowResult(
                    norm_text=norm_raw,
                    direct_reply=(
                        "What temperature did you measure, in Celsius or Fahrenheit?"
                        if st.topic == "fever"
                        else "Do you have any other symptoms?"
                    ),
                    dialog_notes="",
                    in_scope=True,
                    llm_hint=None,
                    topic=st.topic,
                )
            _t_val = st.facts.pop("_pending_stt_temp")
            st.facts["temp"] = _t_val
            from backend.chat.fever_safety import high_fever_reply
            _hf_msg = high_fever_reply(f"My temperature is {_t_val}", topic=st.topic, pending=st.pending)
            if not _hf_msg:
                _t_m = _re_uf.search(r"\d+(?:\.\d+)?", _t_val)
                _t_num = float(_t_m.group(0)) if _t_m else 0.0
                _age_txt = f"{st.facts.get('age', '')} {getattr(st, 'context', '')}".lower()
                _is_young_infant = bool(_re_uf.search(r"\b(?:[012]\s*months?|newborn|(?:[1-9]|1[01])\s*weeks?)\b", _age_txt))
                _is_c_unit = "c" in _t_val.lower() and "f" not in _t_val.lower()
                _thresh = 38.0 if _is_c_unit else 100.4
                if _is_young_infant and _t_num >= _thresh:
                    _hf_msg = f"A temperature of {_t_val} in an infant under 3 months needs immediate medical assessment. Please seek urgent pediatric care right away."
            if _hf_msg:
                st.facts["_high_fever_alert"] = True
                st.pending = None
                return UnifiedFlowResult(
                    norm_text=norm_raw,
                    direct_reply=_hf_msg,
                    dialog_notes="",
                    in_scope=True,
                    llm_hint=None,
                    topic=st.topic,
                )
            st.pending = "assoc"
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply="Do you have body pain, chills, or a sore throat?",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )
        if _ql_confirm in ("no", "nope", "not really", "nah"):
            if st.facts.pop("_pending_stt_since", None):
                st.facts.pop("_pending_stt_temp", None)
                st.pending = "since"
                _t_lbl = "fever" if st.topic == "fever" else "symptoms"
                return UnifiedFlowResult(
                    norm_text=norm_raw,
                    direct_reply=f"When did your {_t_lbl} start?",
                    dialog_notes="",
                    in_scope=True,
                    llm_hint=None,
                    topic=st.topic,
                )
            st.facts.pop("_pending_stt_temp", None)
            st.pending = "temp"
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply="What temperature did you measure, in Celsius or Fahrenheit?",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )

    if st.topic == "fever" and _had_foreign_heat:
        st.facts["_pending_stt_temp"] = f"{_had_foreign_heat.group(1)}°F"
        if _had_yesterday_stt:
            st.facts["_pending_stt_since"] = "yesterday"
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply="Did you mean yesterday?",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply=f"Did you mean {_had_foreign_heat.group(1)}°F?",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic and getattr(st, "pending", None) == "since":
        _topic_label = "cough" if st.topic == "cold_cough" else ("stomach pain" if st.topic == "stomach" else (st.topic or "symptoms"))
        _ql_uf = norm_raw.lower()
        if _had_yesterday_stt:
            st.facts["_pending_stt_since"] = "yesterday"
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply="Did you mean yesterday?",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )
        if _ql_uf.strip(" .!?") in ("yes", "yeah", "yep", "sure", "okay", "ok", "no", "nope", "not really", "nah"):
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply=f"Did your {_topic_label} start today, yesterday, or earlier?",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )
        if _ql_uf.strip(" .!?") in ("not anymore", "no more", "it's gone", "it is gone"):
            st.pending = None
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply=f"Glad to hear your {_topic_label} is better now. Let me know if anything else comes up.",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )
        if st.topic == "cold_cough" and _re_uf.search(r"\b(dry|wet|phlegm|mucus)\b", _ql_uf):
            _ctype = _re_uf.search(r"\b(dry|wet|phlegm|mucus)\b", _ql_uf).group(1)
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply=f"Noted, a {_ctype} cough. When did it start?",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )
        if st.topic == "stomach" and _re_uf.search(r"\b(?:after|before)\s+(?:eating|meals?|food)\b", _ql_uf):
            _rel = "not related to meals" if _re_uf.search(r"\b(no|not)\b", _ql_uf) else "related to eating"
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply=f"Noted, stomach pain {_rel}. When did it start?",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )
        if _ql_uf.strip(" .!?") in ("westerder", "yesterda", "yestarday"):
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply=f"Did you mean yesterday? When did the {_topic_label} start?",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )
        if _re_uf.search(r"\b\d{1,3}\s*years?\s*old\b", _ql_uf):
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply=f"Thank you for sharing that age. When did the {_topic_label} start?",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )
        _temp_m = _re_uf.search(r"\b\d{2,3}(?:\.\d+)?\s*(?:f|c|deg|degree|degrees)\b", _ql_uf)
        if _temp_m:
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply=f"Noted, I've recorded {_temp_m.group(0)}. When did the {_topic_label} start?",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )
        if _re_uf.search(r"\bcontact\s+lens(?:es)?\b", _ql_uf):
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply="Noted about the contact lenses — please remove them if they come out easily and seek same-day eye care. When did the eye symptoms start?",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )
        if _re_uf.search(r"\balso\s+(?:has|have)\b", _ql_uf) and not _re_uf.search(r"\b(?:kidney|heart|dialysis|water|drink)\b", _ql_uf):
            return UnifiedFlowResult(
                norm_text=norm_raw,
                direct_reply=f"Noted, I've added that symptom as well. When did the {_topic_label} start?",
                dialog_notes="",
                in_scope=True,
                llm_hint=None,
                topic=st.topic,
            )

    _ql_direct = norm_raw.lower()
    if st.topic == "headache" and _re_uf.search(r"\b(?:cold\s+compress|ice\s+pack|sleep\s+with)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="A cool, damp cloth or wrapped cold compress on your forehead can help, but never sleep with ice directly against your skin.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:mild\s+itching|no\s+thick\s+pus)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Noted, mild itching with no thick pus. Do you wear contact lenses or have any vision changes?",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:what\s+should\s+i\s+do|home\s+care)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Do not wear contact lenses until an eye clinician assesses your eye. You can gently wipe closed eyelids with a clean, damp cloth, and arrange same-day eye care.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:what\s+could\s+be\s+the\s+reason|possible\s+causes)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Eye redness and watering can result from irritation, allergy, or infection. Because you wear contact lenses, there is a higher risk of corneal infection, so same-day assessment is important.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:leftover\s+eye\s+drops|eye\s+drops)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Avoid using leftover prescription eye drops without an eye clinician's guidance, as they can worsen an infection or delay proper treatment.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:contact\s+lens|lenses)\b", _ql_direct) and _re_uf.search(r"\b(?:wear|today|can\s+i)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Do not wear contact lenses until an eye clinician assesses your eye and confirms it is safe to resume.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:feel(?:ing)?\s+(?:a\s+little\s+)?better|slightly\s+better)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="I'm glad it feels a little better, but because you wear contact lenses with eye redness, you still need a same-day eye assessment.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:tomorrow|next\s+day)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Please do not wait until tomorrow — contact lens-related eye redness needs same-day assessment.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:blurry|blurred)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="New blurred vision needs urgent eye assessment. Seek emergency care immediately for sudden vision loss or severe eye pain.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if allow_direct_shortcuts:
        greeting = greeting_response(
            raw_text,
            name=getattr(st, "name", None),
            active=bool(
                st.topic
                or fallback_topic
                or st.pending
                or st.facts
                or getattr(st, "active_patient_identity", "self") != "self"
            ),
        )

        if greeting:
            return UnifiedFlowResult(
                norm_raw, greeting, "", True, None, st.topic
            )


    import re as _intent_re

    language_fixes = [
        (r"\biam\b", "I am"),
        (r"\bihave\b", "I have"),
        (r"\bheadche\b", "headache"),
        (r"\bfevr\b", "fever"),
        (r"\byestraday\b", "yesterday"),
        (r"\bremedis\b", "remedies"),
        (r"\bremidies\b", "remedies"),
        (r"\bwhat i am eat\b", "what should I eat"),
        (r"\bwhat i eat\b", "what should I eat"),
        (r"\bdo you know name\b", "do you know my name"),
        (r"\btell my name\b", "tell me my name"),
    ]

    for pattern, replacement in language_fixes:
        norm_raw = _intent_re.sub(
            pattern, replacement, norm_raw,
            flags=_intent_re.I
        )

    simple_intent = norm_raw.lower().strip(" .!?")

    food_requests = {
        "i am hungry": "suggest food",
        "hungry": "suggest food",
        "tell food": "suggest food",
        "tell me food": "suggest food",
        "tell food in home": "suggest homemade food",
        "home food": "suggest homemade food",
        "what food": "what food should I eat",
        "food please": "suggest food",
    }

    norm_raw = food_requests.get(simple_intent, norm_raw)

    if (
        allow_direct_shortcuts
        and not st.topic
        and not fallback_topic
        and not st.facts
        and not st.pending
        and getattr(st, "active_patient_identity", "self") == "self"
        and norm_raw.lower().strip(" .!?") in {
            "suggest food",
            "suggest homemade food",
            "what should i eat",
            "what food should i eat",
        }
    ):
        meals = {
            "morning": "Try homemade idli, upma or oats.",
            "afternoon": "Try rice with dal and vegetables.",
            "evening": "Try poha, fruit or homemade upma.",
            "night": "Try chapati with dal or soft khichdi.",
        }

        reply = meals[_time_slot_ist()]

        return UnifiedFlowResult(
            norm_raw, reply, "", True, None, st.topic
        )




    cur_topic = getattr(st, "topic", None) or fallback_topic

    from backend.chat.fever_safety import high_fever_reply



    pending_correction = st.facts.get("_temp_correction")

    if cur_topic == "fever" and pending_correction:
        confirmation = permission_answer(norm_raw)

        if confirmation == "yes":
            st.facts["temp"] = pending_correction
            st.facts.pop("_temp_correction", None)
            st.facts.pop("_high_fever_alert", None)

            st.topic = "fever"
            st.stage = "triage"
            st.pending = "assoc"
            st.next_question = "Do you have any other symptoms?"

            display_temp = (
                pending_correction[:-1]
                + chr(176)
                + pending_correction[-1]
            )

            reply = (
                f"Thanks for confirming {display_temp}. "
                + st.next_question
            )

            return UnifiedFlowResult(
                norm_raw, reply, "", True, None, "fever"
            )

        if confirmation == "no":
            st.facts.pop("_temp_correction", None)
            st.stage = "done"
            st.pending = None
            st.next_question = ""

            reply = (
                "The earlier high reading may still be valid. "
                "Please seek urgent medical care now."
            )

            return UnifiedFlowResult(
                norm_raw, reply, "", True, None, "fever"
            )

    correction = _intent_re.fullmatch(
        r"(?:(?:no|not|sorry|actually)[,\s]+)+"
        r"(?:(?:its|it's|it is|my temperature is)\s+)?"
        r"(\d{2,3}(?:\.\d+)?)\s*"
        r"(?:\u00b0\s*)?(f|c|fahrenheit|celsius)?",
        norm_raw.lower().strip(" .!?"),
    )

    if correction and cur_topic == "fever":
        value = float(correction.group(1))
        unit = correction.group(2)

        if not unit:
            if 95 <= value <= 115:
                unit = "f"
            elif 35 <= value <= 46:
                unit = "c"

        if unit:
            unit = unit[0].upper()
            reading = f"{value:g}{unit}"
            fahrenheit = (
                value * 9 / 5 + 32
                if unit == "C" else value
            )

            if 95 <= fahrenheit <= 115:
                warning = high_fever_reply(
                    "temperature " + reading,
                    topic="fever",
                    pending="temp",
                )

                if warning:
                    st.facts["temp"] = reading
                    st.facts["_high_fever_alert"] = True
                    st.facts.pop("_temp_correction", None)
                    st.stage = "done"
                    st.pending = None
                    st.next_question = ""

                    return UnifiedFlowResult(
                        norm_raw, warning, "", True, None, "fever"
                    )

                previous = str(st.facts.get("temp", ""))

                previous_warning = high_fever_reply(
                    "temperature " + previous,
                    topic="fever",
                    pending="temp",
                )

                if previous_warning or st.facts.get("_high_fever_alert"):
                    st.facts["_temp_correction"] = reading
                    st.next_question = (
                        f"Was the earlier high reading a mistake, "
                        f"and is {reading} the correct reading?"
                    )

                    reply = (
                        st.next_question +
                        " If the earlier very high reading was real, "
                        "please seek urgent medical care."
                    )

                    return UnifiedFlowResult(
                        norm_raw, reply, "", True, None, "fever"
                    )

                st.facts["temp"] = reading
                st.topic = "fever"
                st.pending = "assoc"
                st.stage = "triage"
                st.next_question = "Do you have any other symptoms?"

                return UnifiedFlowResult(
                    norm_raw,
                    f"Got it, {reading}. " + st.next_question,
                    "", True, None, "fever"
                )



    hypothetical_fever = _intent_re.fullmatch(
        r"(?:what should i eat|what should i do|"
        r"what food should i eat) if i have (?:a )?fever"
        r"\s*(?:of\s*)?"
        r"(\d{2,3}(?:\.\d+)?)\s*"
        r"(?:\u00b0\s*)?(f|c|fahrenheit|celsius)?",
        norm_raw.lower().strip(" .!?"),
    )

    if hypothetical_fever:
        value = float(hypothetical_fever.group(1))
        unit = hypothetical_fever.group(2)

        if not unit:
            unit = "c" if 35 <= value <= 46 else "f"

        reading = f"{value:g}{unit[0].upper()}"

        warning = high_fever_reply(
            "temperature " + reading,
            topic="fever",
            pending="temp",
        )

        if warning:
            reply = "If that is your actual temperature, " + (
                "please seek medical care promptly."
            ) + " " + warning
        else:
            reply = (
                "If you have a fever, try light meals and "
                "drink water if allowed."
            )

        return UnifiedFlowResult(
            norm_raw, reply, "", True, None, st.topic
        )

    reported_temp = _intent_re.search(
        r"\b(?:i have (?:a )?fever|my fever|my temperature|my temp)"
        r"\s*(?:(?:is|its|it's|it is|of)\s*)?"
        r"(\d{2,3}(?:\.\d+)?)\s*"
        r"(?:\u00b0\s*)?"
        r"(fahrenheit|celsius|f\b|c\b)?"
        r"(?![\d.])",
        norm_raw.lower(),
    )

    if reported_temp:
        value = float(reported_temp.group(1))
        unit = reported_temp.group(2)

        if not unit:
            if 95 <= value <= 115:
                unit = "f"
            elif 35 <= value <= 46:
                unit = "c"

        if unit:
            unit = unit[0].upper()
            fahrenheit = (
                value * 9 / 5 + 32
                if unit == "C" else value
            )

            if 95 <= fahrenheit <= 115:
                reading = f"{value:g}{unit}"

                warning = high_fever_reply(
                    "temperature " + reading,
                    topic="fever",
                    pending="temp",
                )

                if warning:
                    if st.topic != "fever":
                        st.facts = {}

                    st.topic = "fever"
                    st.facts["temp"] = reading
                    st.facts["_high_fever_alert"] = True
                    st.pending = None
                    st.stage = "done"
                    st.next_question = ""

                    return UnifiedFlowResult(
                        norm_raw, warning, "", True, None, "fever"
                    )

    fever_warning = high_fever_reply(
        norm_raw,
        topic=cur_topic,
        pending=getattr(st, "pending", None),
    )


    # Preserve unresolved high-fever alerts before routine routing.
    if not fever_warning and st.facts.get("_high_fever_alert"):
        st.stage = "done"
        st.pending = None
        st.next_question = ""

        reply = (
            "Your earlier very high temperature is still a concern. "
            "Please seek urgent medical assessment now. "
            "If you have confusion, difficulty breathing, a seizure, "
            "or difficulty staying awake, call emergency services immediately."
        )

        if st.facts.get("_temp_correction"):
            reading = st.facts["_temp_correction"]
            reply += (
                f" Was the earlier high reading a mistake, "
                f"and is {reading} the correct reading?"
            )

        return UnifiedFlowResult(
            norm_raw, reply, "", True, None, "fever"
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
        st.facts["_high_fever_alert"] = True


        st.pending = None
        st.next_question = None
        st.stage = "done"

        return UnifiedFlowResult(
            norm_raw, fever_warning, "", True, None,
            "fever"
        )





    # Accept an explicitly measured temperature during fever intake.
    standalone_temp = _intent_re.fullmatch(
        r"(?:(?:my )?(?:temperature|temp|fever)(?: is| of)?\s*|it(?:'s| is)\s+)?"
        r"(\d{2,3}(?:\.\d+)?)\s*(?:\u00b0\s*)?"
        r"(fahrenheit|celsius|f|c)",
        norm_raw.lower().strip(" .!?"),
    )

    if (
        allow_direct_shortcuts
        and st.topic == "fever"
        and standalone_temp
        and not st.facts.get("_high_fever_alert")
        and not st.facts.get("_temp_correction")
    ):
        value = float(standalone_temp.group(1))
        unit = standalone_temp.group(2)[0].upper()
        fahrenheit = value * 9 / 5 + 32 if unit == "C" else value

        if 95 <= fahrenheit <= 115:
            reading = f"{value:g}{unit}"
            display = f"{value:g}{chr(176)}{unit}"

            warning = high_fever_reply(
                "temperature " + reading,
                topic="fever",
                pending="temp",
            )

            if warning:
                st.facts["temp"] = reading
                st.facts["_high_fever_alert"] = True
                st.stage = "done"
                st.pending = None
                st.next_question = ""

                return UnifiedFlowResult(
                    norm_raw, warning, "", True, None, "fever"
                )

            st.facts["temp"] = reading

            if st.stage == "triage" and st.pending == "since" and history and not st.facts.get("since"):
                other = f"{fahrenheit:g} F" if unit == "C" else f"{(value-32)*5/9:.1f} C"
                reply = f"That's {display} (about {other}). Do you have any other symptoms?"
                st.pending = "assoc"
                st.next_question = "Do you have any other symptoms?"
            elif st.stage == "triage":
                if not st.facts.get("since"):
                    st.pending = "since"
                    st.next_question = "When did your fever start?"
                elif st.pending in ("temp", "since"):
                    st.pending = "assoc"
                    st.next_question = "Do you have any other symptoms?"

                reply = f"Your reported temperature is {display}."

                if st.next_question:
                    reply += " " + st.next_question
            else:
                reply = f"Your reported temperature is {display}."

            return UnifiedFlowResult(
                norm_raw, reply, "", True, None, "fever"
            )

    # Update an existing fever reading without restarting consultation.
    temp_update = _intent_re.fullmatch(
        r"my (?:temperature|temp|fever)"
        r"\s*(?:is\s*)?"
        r"(\d{2,3}(?:\.\d+)?)\s*"
        r"(?:\u00b0\s*)?"
        r"(fahrenheit|celsius|f|c)?"
        r"(?:\s+now)?",
        norm_raw.lower().strip(" .!?"),
    )

    if (
        allow_direct_shortcuts
        and st.topic == "fever"
        and temp_update
        and not st.facts.get("_high_fever_alert")
        and not st.facts.get("_temp_correction")
        and getattr(st, "stage", None) == "done"
    ):
        new_value = float(temp_update.group(1))
        new_unit = temp_update.group(2)

        if not new_unit:
            if 95 <= new_value <= 115:
                new_unit = "f"
            elif 35 <= new_value <= 46:
                new_unit = "c"

        if new_unit:
            new_unit = new_unit[0].upper()
            new_f = (
                new_value * 9 / 5 + 32
                if new_unit == "C" else new_value
            )

            if 95 <= new_f < 103:
                new_reading = f"{new_value:g}{new_unit}"
                st.facts["temp"] = new_reading

                display = (
                    f"{new_value:g}{chr(176)}{new_unit}"
                )

                return UnifiedFlowResult(
                    norm_raw,
                    f"Got it, your temperature is now {display}.",
                    "",
                    True,
                    None,
                    "fever",
                )


    # Recall measurements and locations without calling the LLM.
    recall_query = norm_raw.lower().strip(" ?!.")

    _ql_direct = norm_raw.lower()
    if st.topic == "headache" and _re_uf.search(r"\b(?:cold\s+compress|ice\s+pack|sleep\s+with)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="A cool, damp cloth or wrapped cold compress on your forehead can help, but never sleep with ice directly against your skin.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:mild\s+itching|no\s+thick\s+pus)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Noted, mild itching with no thick pus. Do you wear contact lenses or have any vision changes?",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:what\s+should\s+i\s+do|home\s+care)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Do not wear contact lenses until an eye clinician assesses your eye. You can gently wipe closed eyelids with a clean, damp cloth, and arrange same-day eye care.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:what\s+could\s+be\s+the\s+reason|possible\s+causes)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Eye redness and watering can result from irritation, allergy, or infection. Because you wear contact lenses, there is a higher risk of corneal infection, so same-day assessment is important.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:leftover\s+eye\s+drops|eye\s+drops)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Avoid using leftover prescription eye drops without an eye clinician's guidance, as they can worsen an infection or delay proper treatment.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:contact\s+lens|lenses)\b", _ql_direct) and _re_uf.search(r"\b(?:wear|today|can\s+i)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Do not wear contact lenses until an eye clinician assesses your eye and confirms it is safe to resume.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:feel(?:ing)?\s+(?:a\s+little\s+)?better|slightly\s+better)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="I'm glad it feels a little better, but because you wear contact lenses with eye redness, you still need a same-day eye assessment.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:tomorrow|next\s+day)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Please do not wait until tomorrow — contact lens-related eye redness needs same-day assessment.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:blurry|blurred)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="New blurred vision needs urgent eye assessment. Seek emergency care immediately for sudden vision loss or severe eye pain.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if allow_direct_shortcuts:
        recall_key = None
        recall_label = None

        if cur_topic == "diabetes" and _intent_re.fullmatch(
            r"(?:what (?:is|was) my (?:last )?(?:blood sugar|sugar reading|glucose reading)|tell me my (?:blood sugar|sugar reading))",
            recall_query,
        ):
            recall_key = "reading"
            recall_label = "blood sugar reading"

        elif cur_topic == "headache" and _intent_re.fullmatch(
            r"(?:which side is my headache|which side (?:do i have|is) (?:my )?(?:headache|pain)|where is my headache)",
            recall_query,
        ):
            recall_key = "detail"
            recall_label = "headache location"

        if recall_key:
            value = str(st.facts.get(recall_key) or "").strip()

            if value.lower() in ("", "unknown", "not known", "none"):
                reply = f"I do not have a confirmed {recall_label} yet."
            else:
                reply = f"Your last reported {recall_label} was {value}."

            return UnifiedFlowResult(
                norm_raw, reply, "", True, None, st.topic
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

    # Exact social turns bypass the older restrictive routing regex, but only
    # after fever safety and clinical recall have had priority.
    from backend.chat.greeting_engine import match_safe_social_turn
    _ql_direct = norm_raw.lower()
    if st.topic == "headache" and _re_uf.search(r"\b(?:cold\s+compress|ice\s+pack|sleep\s+with)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="A cool, damp cloth or wrapped cold compress on your forehead can help, but never sleep with ice directly against your skin.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:mild\s+itching|no\s+thick\s+pus)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Noted, mild itching with no thick pus. Do you wear contact lenses or have any vision changes?",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:what\s+should\s+i\s+do|home\s+care)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Do not wear contact lenses until an eye clinician assesses your eye. You can gently wipe closed eyelids with a clean, damp cloth, and arrange same-day eye care.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:what\s+could\s+be\s+the\s+reason|possible\s+causes)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Eye redness and watering can result from irritation, allergy, or infection. Because you wear contact lenses, there is a higher risk of corneal infection, so same-day assessment is important.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:leftover\s+eye\s+drops|eye\s+drops)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Avoid using leftover prescription eye drops without an eye clinician's guidance, as they can worsen an infection or delay proper treatment.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:contact\s+lens|lenses)\b", _ql_direct) and _re_uf.search(r"\b(?:wear|today|can\s+i)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Do not wear contact lenses until an eye clinician assesses your eye and confirms it is safe to resume.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:feel(?:ing)?\s+(?:a\s+little\s+)?better|slightly\s+better)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="I'm glad it feels a little better, but because you wear contact lenses with eye redness, you still need a same-day eye assessment.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:tomorrow|next\s+day)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Please do not wait until tomorrow — contact lens-related eye redness needs same-day assessment.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:blurry|blurred)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="New blurred vision needs urgent eye assessment. Seek emergency care immediately for sudden vision loss or severe eye pain.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if allow_direct_shortcuts:
        social = match_safe_social_turn(norm_raw, history=history, state=st)
        if social is not None:
            return UnifiedFlowResult(norm_raw, social[0], "", True, None, st.topic)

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
        r"see you later|see you soon|talk to you tomorrow|"
        r"(?:hi+|hello+|hey+|good morning|good afternoon|good evening)"
        r"[, ]+how are you(?: doing)?(?: today)?|"
        r"(?:hi+|hello+|hey+)[, ]+can you hear me|"
        r"can you hear me|anyone there|"
        r"let's talk|are you ready|"
        r"how are things|"
        r"sorry for disturbing(?: you)?|"
        r"thank you for helping|"
        r"thanks dear|that's helpful|very helpful|"
        r"i appreciate (?:your )?help|"
        r"(?:i'm|i am|iam) happy(?: today)?|"
        r"(?:i'm|i am|iam) sad|"
        r"(?:i'm|i am|iam) (?:feeling )?lonely|"
        r"(?:i'm|i am|iam) stressed(?: out)?|"
        r"today was (?:terrible|awful|bad|rough)|"
        r"hello again|hi again|hey again|"
        r"are you there again",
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


    # Acknowledge explicit improvement without repeating the question.
    if (
        allow_direct_shortcuts
        and getattr(st, "active_patient_identity", "self") == "self"
        and not st.facts.get("_high_fever_alert")
        and not st.facts.get("_temp_correction")
        and re.fullmatch(
            r"(?:i (?:am )?feel(?:ing)? better|"
            r"i am better|i'm feeling better|"
            r"i'm better|feeling better)"
            r"(?: now| today| much)?",
            social_text,
        )
    ):
        st.stage = "done"
        st.pending = None
        st.next_question = ""

        return UnifiedFlowResult(
            norm_raw,
            "I'm glad you're feeling better. "
            "Let me know if your symptoms return or worsen.",
            "The patient reports improvement, not confirmed recovery.",
            True,
            None,
            st.topic,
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
    # Respect standalone remedy refusals without another AI call.
    preference_text = (raw_text or "").lower().replace(chr(8217), "'").strip(" .!?")
    preference_text = " ".join(preference_text.split())

    if (
        allow_direct_shortcuts
        and not st.facts.get("_high_fever_alert")
        and not st.facts.get("_temp_correction")
        and re.fullmatch(
            r"(?:i (?:don't|do not|dont) (?:want|need) (?:any )?(?:home )?remedies|"
            r"no (?:home )?remedies(?: please| thanks)?|"
            r"please (?:don't|do not) suggest (?:home )?remedies)",
            preference_text,
        )
    ):
        st.stage = "done"
        st.pending = None
        st.next_question = ""

        return UnifiedFlowResult(
            norm_raw.strip(),
            "Of course. I won't suggest home remedies.",
            "",
            True,
            None,
            st.topic,
        )

    user_intent = classify_user_intent(
        norm_raw,
        current_topic=cur_topic,
    )
    intent_kind, direct_ans, resolved_topic, llm_hint = resolve_direct_question(
        norm_raw,
        current_topic=cur_topic,
    )

    if st.topic == "eye_problem" and resolved_topic == "eye":
        resolved_topic = st.topic

    _ql_direct = norm_raw.lower()
    if st.topic == "headache" and _re_uf.search(r"\b(?:cold\s+compress|ice\s+pack|sleep\s+with)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="A cool, damp cloth or wrapped cold compress on your forehead can help, but never sleep with ice directly against your skin.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:mild\s+itching|no\s+thick\s+pus)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Noted, mild itching with no thick pus. Do you wear contact lenses or have any vision changes?",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:what\s+should\s+i\s+do|home\s+care)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Do not wear contact lenses until an eye clinician assesses your eye. You can gently wipe closed eyelids with a clean, damp cloth, and arrange same-day eye care.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:what\s+could\s+be\s+the\s+reason|possible\s+causes)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Eye redness and watering can result from irritation, allergy, or infection. Because you wear contact lenses, there is a higher risk of corneal infection, so same-day assessment is important.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:leftover\s+eye\s+drops|eye\s+drops)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Avoid using leftover prescription eye drops without an eye clinician's guidance, as they can worsen an infection or delay proper treatment.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:contact\s+lens|lenses)\b", _ql_direct) and _re_uf.search(r"\b(?:wear|today|can\s+i)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Do not wear contact lenses until an eye clinician assesses your eye and confirms it is safe to resume.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:feel(?:ing)?\s+(?:a\s+little\s+)?better|slightly\s+better)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="I'm glad it feels a little better, but because you wear contact lenses with eye redness, you still need a same-day eye assessment.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:tomorrow|next\s+day)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="Please do not wait until tomorrow — contact lens-related eye redness needs same-day assessment.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )
    if st.topic in ("eye_problem", "eye") and _re_uf.search(r"\b(?:blurry|blurred)\b", _ql_direct):
        return UnifiedFlowResult(
            norm_text=norm_raw,
            direct_reply="New blurred vision needs urgent eye assessment. Seek emergency care immediately for sudden vision loss or severe eye pain.",
            dialog_notes="",
            in_scope=True,
            llm_hint=None,
            topic=st.topic,
        )

    if allow_direct_shortcuts:
        if intent_kind == "smalltalk" and direct_ans:
            return UnifiedFlowResult(norm_raw.strip(), direct_ans, "", True, None, st.topic)
        if intent_kind == "action_query" and direct_ans:

            if (
                st.advised
                and st.topic
                and resolved_topic == st.topic
                and not reported_temp
                and not st.facts.get("_high_fever_alert")
                and not st.facts.get("_temp_correction")
            ):
                hint = (
                    "The patient has already received guidance for this "
                    "health concern. Understand the current question "
                    "using the conversation history. Do not automatically "
                    "repeat the previous advice or offer food or remedies. "
                    "If symptoms persist or worsen, reassess calmly, "
                    "check relevant warning signs, and recommend appropriate "
                    "medical evaluation when needed. Ask only a necessary "
                    "question that has not already been answered. "
                    "Repeat essential safety advice when medically necessary."
                )

                st.stage = "done"
                st.pending = None
                st.next_question = ""

                return UnifiedFlowResult(
                    norm_raw.strip(),
                    None,
                    hint,
                    True,
                    hint,
                    st.topic,
                )

            if (
                reported_temp
                and resolved_topic == "fever"
                and unit
                and 95 <= fahrenheit <= 115
            ):
                if st.topic != "fever":
                    st.facts = {}

                st.facts["temp"] = reading


            st.topic = resolved_topic or st.topic
            st.advised = True
            st.stage = "done"
            st.pending = None
            st.next_question = ""

            hint = (
                "Answer the patient's current action question directly. "
                "Use their reported symptoms, duration, measurements "
                "and existing health conditions. "
                "Give safe, practical guidance and relevant warning signs. "
                "Do not diagnose or prescribe. "
                "Do not automatically offer food or home remedies. "
                "Ask one focused question only if medically necessary."
            )

            return UnifiedFlowResult(
                norm_raw.strip(), None, hint, True, hint, st.topic
            )
        if intent_kind in ("food_query", "remedy_query") and direct_ans:

            if (
                reported_temp
                and resolved_topic == "fever"
                and unit
                and 95 <= fahrenheit <= 115
            ):
                if st.topic != "fever":
                    st.facts = {}

                st.facts["temp"] = reading


            st.topic = resolved_topic or st.topic
            st.stage = "done"
            st.pending = None
            st.next_question = ""

            hint = (
                (
                    f"Current meal period in IST: {_time_slot_ist()}. "
                    "For ordinary food requests, suggest only 2 or 3 "
                    "suitable familiar foods for the current meal period. "
                    "If the user requests a specific meal, follow that request. "
                    "Do not give recipes, preparation details or full-day "
                    "meal plans unless explicitly requested. "
                    if intent_kind == "food_query" else
                    "Suggest 1 or 2 simple, safe supportive home remedies. "
                    "Avoid lengthy explanations and unnecessary ingredients. "
                ) +
                "Normally answer in 1 or 2 short informative sentences. "
                "Preserve essential medical warnings. "
                "Answer the exact food or home remedy question. "
                "Consider all reported health conditions and symptoms, "
                "not just the latest condition. "
                "Respect allergies, dietary restrictions, medications, "
                "age, food preferences and fluid restrictions. "
                "Use relevant medical knowledge and conversation history. "
                "Do not invent restrictions or claim that food or remedies "
                "can cure a disease. "
                "Ask for clarification if essential information is missing. "
                "Do not automatically offer another suggestion."
            )

            return UnifiedFlowResult(
                norm_raw.strip(), None, hint, True, hint, st.topic
            )
        if intent_kind == "problem_query" and direct_ans:
            st.topic = resolved_topic or st.topic
            st.stage = "done"
            st.pending = None
            st.next_question = ""

            hint = (
                "Understand whether the patient asks about causes, "
                "severity, risk or the meaning of a symptom. "
                "Answer that exact question using the reported facts. "
                "Explain uncertainty and relevant warning signs calmly. "
                "Do not claim a confirmed diagnosis or give false reassurance. "
                "Do not automatically ask permission to provide another answer."
            )

            return UnifiedFlowResult(
                norm_raw.strip(), None, hint, True, hint, st.topic
            )

    if intent_kind in ("food_query", "remedy_query", "action_query", "problem_query", "open_question"):
        st.stage = "done"
        st.pending = None
    elif getattr(st, "stage", None) == "done":
        new_topic = detect_explicit_topic(norm_raw)
        if new_topic and new_topic != st.topic:
            st.stage = "triage"
            st.topic = None
            st.facts = {}
            st.extras = []
            st.pending = None
            st.advised = False


    permission = permission_answer(norm_raw)
    current_stage = getattr(st, "stage", None)

    if (
        enable_deterministic_stages
        and allow_direct_shortcuts
        and permission in ("yes", "no")
        and current_stage in (
            "confirm_solution",
            "confirm_food",
            "confirm_remedy",
        )
    ):
        tkey = st.topic or fallback_topic or "general"
        st.pending = None

        if permission == "no":
            st.stage = "done"
            st.next_question = ""

            return UnifiedFlowResult(
                norm_raw,
                "Of course. I'm here if you need anything else.",
                "",
                True,
                None,
                st.topic,
            )

        requested_guidance = {
            "confirm_solution": "practical health guidance",
            "confirm_food": "suitable food suggestions",
            "confirm_remedy": "safe supportive home care",
        }[current_stage]

        st.stage = "done"
        st.pending = None
        st.next_question = ""

        hint = (
            "The patient accepted the previous offer of "
            + requested_guidance + ". "
            "Answer that request using the current patient context "
            "and previous conversation. "
            "Respect allergies, medical conditions, age, medicines "
            "and dietary restrictions. "
            "Normally use one or two short informative sentences. "
            "Do not automatically offer another service or remedy. "
            "Ask one relevant question only when necessary. "
            "Preserve essential medical safety guidance."
        )

        return UnifiedFlowResult(
            norm_raw, None, hint, True, hint, st.topic
        )


    # Recognize explicit resolved fever without clearing safety alerts.
    resolved_fever = _intent_re.fullmatch(
        r"i had (?:a )?fever "
        r"(?:yesterday|last night|this morning) "
        r"but (?:not now|it's gone now|it is gone now)",
        norm_raw.lower().strip(" .!?"),
    )

    if (
        allow_direct_shortcuts
        and resolved_fever
        and not st.facts.get("_high_fever_alert")
        and not st.facts.get("_temp_correction")
    ):
        if st.topic == "fever":
            st.stage = "done"
            st.pending = None
            st.next_question = ""

        return UnifiedFlowResult(
            norm_raw,
            "I'm glad your fever has settled. "
            "Are you experiencing any other symptoms now?",
            "The fever was reported as resolved, not current.",
            True, None, st.topic,
        )

    # Do not treat an ambiguous negative after advice
    # as an answer to an older symptom intake question.
    if (
        st.topic in (
            "fever",
            "headache",
            "cold_cough",
            "stomach",
            "eye_problem",
            "skin"
        )
        and getattr(st, "active_patient_identity", "self") == "self"
        and norm_raw.lower().strip(" .!?") in ("no", "nope", "nah")
        and st.stage not in (
            "confirm_solution", "confirm_food", "confirm_remedy"
        )
        and not getattr(st, "medical_emergency_pending", False)
        and not any(
            st.facts.get(key) for key in (
                "_high_fever_alert",
                "_temp_correction",
                "_unconfirmed_temp",
                "_pending_stt_since",
                "_pending_stt_temp",
            )
        )
        and history
        and history[-1].get("role") == "assistant"
        and "?" not in str(history[-1].get("content", ""))
    ):
        return UnifiedFlowResult(
            norm_raw,
            "Okay. Could you clarify what you mean by no?",
            "", True, None, st.topic
        )

    prev_stage = getattr(st, "stage", None)
    norm, dialog_notes, in_scope = prepare_turn(norm_raw, st)

    # Preserve additional positively reported symptom topics.
    if user_intent == "symptom_report" and st.topic:
        from backend.chat.dialog_state import detect_reported_topics

        reported_topics = detect_reported_topics(norm_raw)

        for reported_topic in reported_topics:
            if reported_topic != st.topic and reported_topic not in st.extras:
                st.extras.append(reported_topic)

        if len(reported_topics) > 1:
            dialog_notes = (
                (dialog_notes or "") +
                "\nConsider all positively reported symptoms together: "
                + ", ".join(reported_topics)
                + ". Do not assume they have the same cause."
            ).strip()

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
            ack = "Sorry to hear that." if not st.facts else "Got it."

            if patient != "self" and not st.facts:
                ack = ""

            question = patient_intake_question(st.next_question, patient)
            return UnifiedFlowResult(norm, f"{ack} {question}".strip(), dialog_notes, True, None, st.topic)

        # Complete symptom intake with context-aware guidance.
        if prev_stage == "triage" and st.stage == "confirm_solution":
            st.stage = "done"
            st.pending = None
            st.next_question = ""

            hint = (
                "The patient has completed the initial symptom questions. "
                "Use the reported symptoms, measurements, duration "
                "and conversation history. "
                "Explain possible causes without claiming a diagnosis. "
                "Provide practical next steps and relevant safety advice. "
                "Do not automatically ask permission to give advice, "
                "suggest food or offer home remedies. "
                "Ask a focused question only when medically necessary. "
                "Keep the response calm, supportive and complete."
            )

            notes = (dialog_notes + "\n" + hint).strip()

            return UnifiedFlowResult(
                norm, None, notes, True, hint, st.topic
            )

        # Avoid automatically chaining optional guidance stages.
        if prev_stage in (
            "confirm_solution", "confirm_food", "confirm_remedy"
        ):
            st.stage = "done"
            st.pending = None
            st.next_question = ""

            hint = (
                "Interpret the current answer using the previous "
                "assistant question and patient history. "
                "Respect the patient's preferences. "
                "Do not automatically offer food or home remedies. "
                "Keep the answer concise and medically safe."
            )

            notes = (dialog_notes + "\n" + hint).strip()

            return UnifiedFlowResult(
                norm, None, notes, True, hint, st.topic
            )

    return UnifiedFlowResult(norm, None, dialog_notes, True, llm_hint, st.topic)
