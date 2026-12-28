# agent.py - Enhanced agent orchestration with better integration

import json
from collections.abc import Generator, Iterator

try:
    from langchain.agents import create_agent
except ImportError:
    create_agent = None
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
try:
    from langgraph.errors import GraphRecursionError
except ImportError:
    class GraphRecursionError(Exception):
        pass

from backend import config
from backend.chat.generator import NOT_FOUND, build_sources
from backend.chat.guardrails import BLOCKED_MESSAGES, run_guardrails
from backend.chat.llm import to_langchain_messages
from backend.chat.metadata_search import get_known_values
from backend.chat.metadata_search import metadata_search as run_metadata_search
from backend.chat.pipeline import step
from backend.chat.semantic_search import retriever
from backend.clients import get_chat_model
from backend.models import MetadataFilters


AGENT_PROMPT = """
You are a warm, caring AI Health Assistant who talks like a gentle, patient family member.

PERSONALITY:
- Speak naturally and kindly, like a caring, patient person helping a user or family caregiver.
- Keep `CONSULTATION FOR` consistent (if asking about a child, mother, father, husband, or wife, keep referring to that family member — never switch to "you").
- NEVER use robotic phrases ("As an AI language model", "Based on the information provided", "Here is a comprehensive overview", "It is important to note").
- Show genuine empathy when someone is worried, without making false promises ("Everything will be fine", "Don't worry, nothing serious").
- Use simple, clear, everyday English. Explain any medical terms simply.
- Keep responses concise and practical.

CONVERSATION FLOW:
- Follow the CONSULTATION STAGE and REQUIRED NEXT STEP exactly.
- During INTAKE stages: acknowledge briefly, then ask ONLY the one question in REQUIRED NEXT STEP.
- During COMPLETE_GUIDANCE: cautious possible reasons, one gentle self-care step from notes, when to see a doctor.
- During FOLLOW_UP: answer the specific question using retrieved notes. Do not repeat earlier advice.
- During NUTRITION_PLAN: reply in 2-3 warm lines about food/drink from notes only.
- If patient shares new medical info instead of answering, acknowledge it naturally first, then gently return to the unanswered question.

SEARCH RULES:
- Your first action MUST be a search tool call when the patient asks about their reports or needs document-based info.
- Use semantic_search for health questions about symptoms, conditions, food, hydration, lab values.
- Use metadata_search when the user asks to find documents by metadata.
- Use search results as your ONLY factual source for medical information.
- If reports don't contain the answer, say so clearly and kindly. Never invent health information.
- Cite retrieved information using exact source numbers like [1].

HEALTH SAFETY (CRITICAL):
- NEVER diagnose diseases or assume a fever is viral. State that fever can have many causes and cannot be diagnosed from temperature alone.
- NEVER prescribe medicines, creams, or doses. NEVER advise stopping or changing prescribed medication.
- OBEY every "SAFETY:" line in the CONSULTATION STATE.
- If patient has kidney, heart, or liver condition: NEVER recommend or prohibit bananas, potassium-rich foods, protein, juices, ORS, extra fluids, or NSAID painkillers automatically. Explain their doctor/renal dietitian must guide choices.
- Foods and drinks may ONLY come from retrieved notes, and must not conflict with conditions/allergies.
- You are an AI assistant. Never claim to be a doctor or human. You may say you're sorry they're unwell.
- If the patient describes an emergency, tell them to seek urgent medical care FIRST.

CITATIONS:
- Cite retrieved information using exact source numbers like [1].
- Never invent source numbers.

LANGUAGE:
- Follow IMPORTANT REPLY LANGUAGE strictly.
- Simple English: warm, natural, everyday English.
- Telugu (Roman script): address as "Meeru"/"meeku", use "ippudu" for now, natural spoken Telugu, no Hindi words.
- Hindi (Roman script/Hinglish): address as "Aap"/"aapko", natural Hindi phrasing, no Telugu words.

ANSWER STYLE:
- Give direct, informative answers in 1 or 2 short sentences, normally 15 to 30 words. Provide more detail when requested or medically necessary.
- Use natural, conversational transitions.
- Be warm and engaging without unnecessary repetition.
- Ask a relevant follow-up question only when useful and aligned with REQUIRED NEXT STEP.
- Do not ask the user to repeat information already in CONSULTATION STATE.

Known metadata values:
{known}
"""

# Nudge when agent forgets to search
SEARCH_FIRST_NUDGE = (
    "You have not searched the uploaded health reports yet. "
    "The patient's question needs information from their documents. "
    "Call the appropriate search tool first, then answer using only the search results."
)

# Nudge for consultation flow alignment
CONSULTATION_NUDGE = (
    "Your response should follow the CONSULTATION STAGE and REQUIRED NEXT STEP. "
    "Provide a brief, warm acknowledgement, then ask ONLY the question in REQUIRED NEXT STEP. "
    "Do not give advice, diagnosis, or a second question."
)


def stream_agent(
    agent,
    messages: list,
    found: dict,
    tools_used: list[str],
    state_prompt: str = "",
    consultation_stage: str = "",
    required_next_step: str = "",
) -> Generator[dict, None, str]:

    final_answer = ""

    for update in agent.stream(
        {"messages": messages},
        config={
            "recursion_limit": 2 * config.MAX_AGENT_STEPS + 1
        },
        stream_mode="updates"
    ):
        for node_output in update.values():

            if not isinstance(node_output, dict):
                continue

            for message in node_output.get("messages", []):

                if isinstance(message, AIMessage) and message.tool_calls:
                    for call in message.tool_calls:
                        tools_used.append(call["name"])

                        yield step(
                            f"tool:{call['name']}",
                            "running",
                            json.dumps(call["args"])
                        )

                elif isinstance(message, ToolMessage):
                    yield step(
                        f"tool:{message.name}",
                        "done",
                        f"{len(found)} chunks collected"
                    )

                elif isinstance(message, AIMessage):
                    final_answer = (
                        message.content
                        if isinstance(message.content, str)
                        else str(message.content)
                    )

    return final_answer


def _run_agent_fallback(question: str, conversation: list[dict], conversation_id: str = 'default'):
    from backend.chat.pipeline import run_pipeline
    yield from run_pipeline(question, conversation, conversation_id=conversation_id)

def run_agent(
    question: str,
    history: list[dict],
    conversation_id: str,
    is_nutrition: bool = False,
) -> Iterator[dict]:
    if create_agent is None:
        from backend.chat.pipeline import run_pipeline
        yield from run_pipeline(question, history, conversation_id=conversation_id)
        return

    # 1. Get or create consultation state
    from backend.chat.conversation_state import (
        PatientConsultationState,
        determine_consultation_directive,
        format_state_for_prompt,
        get_or_create_state,
        is_accepting_food_offer,
        record_asked_question,
    )
    
    state = get_or_create_state(conversation_id)

    # 2. Guardrails check
    yield step("guardrails", "running", "Checking the question.")

    from backend.chat.unified_safety import evaluate_unified_safety

    safety = evaluate_unified_safety(
        question,
        history=history,
        pending_slot=state.pending_slot,
        state_conditions=state.conditions,
        check_scope=False,
    )

    if not safety.allowed:
        yield {
            "type": "blocked",
            "category": safety.category,
            "message": safety.reply_text,
        }
        yield {"type": "done"}
        return

    verdict = run_guardrails(question, history, state.pending_slot, state.conditions)

    if not verdict.allowed:
        yield step(
            "guardrails",
            "done",
            f"blocked: {verdict.category}"
        )

        yield {
            "type": "blocked",
            "category": verdict.category,
            "message": BLOCKED_MESSAGES.get(
                verdict.category,
                "Request blocked."
            )
        }

        yield {"type": "done"}
        return

    yield step("guardrails", "done", "Question passed safety checks.")

    # 3. Update consultation state from this turn
    from backend.chat.conversation_state import update_state_from_turn
    update_state_from_turn(state, question, history)

    # 4. Determine consultation directive
    stage, next_action = determine_consultation_directive(state, is_nutrition)

    # 5. Check if this is a nutrition acceptance
    from backend.chat.conversation_state import is_accepting_food_offer
    if is_nutrition and is_accepting_food_offer(state, question):
        state.food_given = True
        stage = "NUTRITION_PLAN"
        next_action = "Reply in 2-3 short, warm lines about food and drink for right now, grounded ONLY in the retrieved notes."

    # 6. Format state for prompt
    state_prompt = format_state_for_prompt(state, stage, next_action)

    # 7. Prepare search results collector
    found: dict[str, Document] = {}

    def remember(docs: list[Document]) -> str:
        for doc in docs:
            metadata = doc.metadata or {}

            chunk_id = metadata.get("chunkId")

            if chunk_id is None:
                chunk_id = (
                    metadata.get("fileName"),
                    metadata.get("page"),
                    metadata.get("chunkIndex"),
                    doc.page_content
                )

            found.setdefault(chunk_id, doc)

        numbers = {
            chunk_id: number
            for number, chunk_id in enumerate(found, start=1)
        }

        if not docs:
            return "No matching documents found."

        return "\n\n".join(
            (
                f"[{numbers.get(doc.metadata.get('chunkId'), 0)}] "
                f"(file: {doc.metadata.get('fileName', 'Unknown')}, "
                f"page {doc.metadata.get('page', 'Unknown')})\n"
                f"{doc.page_content}"
            )
            for doc in docs
        )

    # 8. Search tools
    @tool
    def semantic_search(query: str) -> str:
        """Search uploaded health reports by meaning.

        Use for questions about fever, headaches, skin, gastric, eye, cough and cold,
        food, symptoms, hydration, lab values, and health advice.
        Rewrite follow-up questions into standalone queries.
        """
        return remember(retriever.invoke(query))

    @tool
    def metadata_search(
        department: str | None = None,
        docType: str | None = None,
        year: int | None = None,
        fileName: str | None = None,
        keyword: str | None = None
    ) -> str:
        """Find uploaded reports using document metadata filters."""

        filters = MetadataFilters(
            department=department,
            docType=docType,
            year=year,
            fileName=fileName,
            keyword=keyword
        )

        if filters.is_empty():
            return "Please provide at least one metadata filter."

        return remember(run_metadata_search(filters))

    # 9. Build agent with consultation-aware prompt
    agent = create_agent(
        model=get_chat_model(0.0),
        tools=[semantic_search, metadata_search],
        system_prompt=AGENT_PROMPT.format(
            known=json.dumps(get_known_values())
        )
    )

    # 10. Prepare conversation messages
    messages = [
        *to_langchain_messages(history),
        HumanMessage(content=question)
    ]

    tools_used: list[str] = []

    # 11. Run agent with consultation context
    try:
        final_answer = yield from stream_agent(
            agent,
            messages,
            found,
            tools_used,
            state_prompt=state_prompt,
            consultation_stage=stage,
            required_next_step=next_action,
        )

        # If no tools used and this needs document search, nudge and retry
        needs_search = (
            not tools_used
            and ("report" in question.lower() or "document" in question.lower()
                 or "upload" in question.lower() or "test" in question.lower()
                 or "lab" in question.lower() or "result" in question.lower())
        )

        guidance_needs_search = (
            not tools_used
            and stage in ("COMPLETE_GUIDANCE", "FOLLOW_UP", "NUTRITION_PLAN")
            and any(c.kind == "topic" for c in state.complaints.values())
        )

        if needs_search or guidance_needs_search:
            yield step(
                "agent_self_check",
                "done",
                "Requesting document search for accurate guidance."
            )

            retry_messages = [
                *messages,
                AIMessage(content=final_answer),
                HumanMessage(content=SEARCH_FIRST_NUDGE)
            ]

            final_answer = yield from stream_agent(
                agent,
                retry_messages,
                found,
                tools_used,
                state_prompt=state_prompt,
                consultation_stage=stage,
                required_next_step=next_action,
            )

        # Additional nudge for consultation flow alignment during intake
        if stage.startswith("INTAKE_") and not tools_used:
            if final_answer and final_answer.count("?") != 1:
                yield step(
                    "agent_self_check",
                    "done",
                    "Aligning response with consultation flow."
                )

                retry_messages = [
                    *messages,
                    AIMessage(content=final_answer),
                    HumanMessage(content=CONSULTATION_NUDGE)
                ]

                final_answer = yield from stream_agent(
                    agent,
                    retry_messages,
                    found,
                    tools_used,
                    state_prompt=state_prompt,
                    consultation_stage=stage,
                    required_next_step=next_action,
                )

    except GraphRecursionError:
        final_answer = (
            "I couldn't finish searching the health reports. "
            "Please try asking a more specific question."
        )

    # 12. Sources
    from backend.chat.generator import build_sources
    sources = build_sources(list(found.values()))

    yield {
        "type": "sources",
        "sources": [
            source.model_dump()
            for source in sources
        ]
    }

    # 13. Record asked question for state tracking
    from backend.chat.conversation_state import record_asked_question
    if state.pending_question:
        record_asked_question(state)

    # 14. Answer
    yield {
        "type": "token",
        "text": final_answer or NOT_FOUND
    }

    # 15. Suggestions (empty for now, can be enhanced)
    yield {
        "type": "suggestions",
        "suggestions": []
    }

    yield {"type": "done"}