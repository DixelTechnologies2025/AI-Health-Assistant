"""Focused tests for secure account-based memory, consent, family isolation, and deletion."""
import asyncio
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from backend.chat.account_memory import (
    authenticate_token,
    delete_user_history,
    get_user_history,
    login_user,
    register_user,
    save_health_record,
)
from backend.main import (
    api_delete_account_memory,
    api_get_account_memory,
    api_save_account_memory,
)


def _make_req(token: str | None = None) -> Request:
    headers = []
    if token:
        headers.append((b"authorization", f"Bearer {token}".encode()))
    return Request({"type": "http", "headers": headers})


def test_register_login_and_permission_required(tmp_path, monkeypatch):
    db = str(tmp_path / "acct.db")
    monkeypatch.setenv("CAREPULSE_ACCOUNT_DB_PATH", db)

    u1 = register_user("alice", "secret123", db_path=db)
    assert u1["user_id"].startswith("usr_")
    assert authenticate_token(u1["auth_token"], db_path=db) == u1["user_id"]
    # conversation_id is never accepted as user identity
    assert authenticate_token("conv-12345", db_path=db) is None

    # Wrong password rejected
    assert login_user("alice", "wrongpass", db_path=db) is None
    # Valid login issues new token
    u1_login = login_user("alice", "secret123", db_path=db)
    assert u1_login is not None and u1_login["user_id"] == u1["user_id"]

    # Permission must be granted before saving
    denied = save_health_record(
        u1["user_id"],
        "self",
        consent_granted=False,
        conditions=["asthma"],
        db_path=db,
    )
    assert denied["saved"] is False
    assert denied["needs_permission"] is True
    assert get_user_history(u1["user_id"], db_path=db) == []


def test_family_isolation_user_isolation_and_view_delete_api(tmp_path, monkeypatch):
    from backend.main import _extract_auth_user

    db = str(tmp_path / "acct2.db")
    monkeypatch.setenv("CAREPULSE_ACCOUNT_DB_PATH", db)

    u1 = register_user("bob", "pass1234", db_path=db)
    u2 = register_user("carol", "pass5678", db_path=db)

    # Unauthenticated access rejected with 401
    with pytest.raises(HTTPException) as exc:
        _extract_auth_user(_make_req(None))
    assert exc.value.status_code == 401
    assert _extract_auth_user(_make_req(u1["auth_token"])) == u1["user_id"]

    # Save separate family members for bob with consent
    save_health_record(
        u1["user_id"],
        "self",
        member_label="Bob",
        age="35 years",
        conditions=["diabetes"],
        allergies=["peanut"],
        consent_granted=True,
        db_path=db,
    )
    save_health_record(
        u1["user_id"],
        "mother",
        member_label="Bob's mother",
        age="62 years",
        conditions=["hypertension"],
        consent_granted=True,
        db_path=db,
    )

    # Bob recalls both family members separately
    bob_mem = get_user_history(u1["user_id"], db_path=db)
    assert len(bob_mem) == 2
    rels = {r["member_relation"]: r for r in bob_mem}
    assert rels["self"]["conditions"] == ["diabetes"]
    assert rels["mother"]["conditions"] == ["hypertension"]

    # Carol cannot see Bob's records
    assert get_user_history(u2["user_id"], db_path=db) == []

    # Delete only mother's record for Bob
    assert delete_user_history(u1["user_id"], member_relation="mother", db_path=db) == 1
    bob_after = get_user_history(u1["user_id"], db_path=db)
    assert len(bob_after) == 1
    assert bob_after[0]["member_relation"] == "self"

    # Delete remaining history
    assert delete_user_history(u1["user_id"], db_path=db) == 1
    assert get_user_history(u1["user_id"], db_path=db) == []


def test_cross_chat_websocket_mother_history_recall(tmp_path, monkeypatch):
    """Verify new chat loads authenticated user's mother's saved fever, duration, and temperature."""
    from backend.chat.account_memory import build_account_memory_context

    db = str(tmp_path / "acct_ws.db")
    monkeypatch.setenv("CAREPULSE_ACCOUNT_DB_PATH", db)

    u = register_user("meera", "pass1234", db_path=db)
    save_health_record(
        u["user_id"],
        "mother",
        member_label="mother",
        age="58 years",
        conditions=["fever"],
        notes=["duration: 2 days", "temperature: 101.5 F"],
        consent_granted=True,
        db_path=db,
    )

    # New chat (different conversationId) with valid authToken loads mother's saved history
    acct_ctx = build_account_memory_context(u["auth_token"], db_path=db)
    assert acct_ctx is not None
    assert "member=mother" in acct_ctx
    assert "conditions=fever" in acct_ctx
    assert "duration: 2 days" in acct_ctx
    assert "temperature: 101.5 F" in acct_ctx

    # Conversation ID alone never resolves to an account
    assert build_account_memory_context("brand_new_chat_999", db_path=db) is None


def test_new_chat_recovery_followup_and_new_symptom(tmp_path, monkeypatch):
    """Verify new chat asks about recovery first for 'Hi' and also acknowledges new symptoms."""
    from backend.chat.account_memory import build_account_memory_context, build_recovery_followup_hint

    db = str(tmp_path / "acct_recovery.db")
    monkeypatch.setenv("CAREPULSE_ACCOUNT_DB_PATH", db)

    u = register_user("anita", "pass1234", db_path=db)
    # Automatically saves without needing explicit consent_granted=True
    res = save_health_record(
        u["user_id"],
        "mother",
        member_label="mother",
        conditions=["fever"],
        notes=["duration: 2 days", "temperature: 101.5°F"],
        db_path=db,
    )
    assert res["saved"] is True

    # New chat greeting ("Hi") -> recovery follow-up
    followup = build_recovery_followup_hint(u["auth_token"], db_path=db)
    assert followup == "Last time, you mentioned your mother had a fever of 101.5°F. Is she feeling better now?"

    # New chat with new symptom ("I have a headache") -> context instructs AI to ask recovery AND acknowledge new symptom
    ctx = build_account_memory_context(u["auth_token"], db_path=db)
    assert ctx is not None
    assert "acknowledge the new symptom too" in ctx
    assert "Avoid repeating old questions" in ctx

    # User with no saved history gets None from build_recovery_followup_hint (normal greeting preserved)
    u_empty = register_user("raju", "pass1234", db_path=db)
    assert build_recovery_followup_hint(u_empty["auth_token"], db_path=db) is None


def test_auto_save_from_conversation_state_and_greeting_ignored(tmp_path, monkeypatch):
    """Verify Chat 1 state saves mother's fever/101.5°F/duration and Chat 2 'Hi' recalls it."""
    from backend.chat.account_memory import build_recovery_followup_hint
    from backend.chat.conversation_state import get_or_create_state, update_state_from_turn

    db = str(tmp_path / "acct_auto.db")
    monkeypatch.setenv("CAREPULSE_ACCOUNT_DB_PATH", db)

    u = register_user("kiran", "pass1234", db_path=db)

    # Ordinary greeting does not produce health conditions/notes to save
    st_hi = get_or_create_state("chat_hi_only")
    update_state_from_turn(st_hi, "Hi", [])
    assert not st_hi.complaints and not st_hi.active_topic

    # Chat 1: mother's fever of 101.5°F for two days
    st1 = get_or_create_state("chat_1_mother")
    update_state_from_turn(st1, "My mother had a fever of 101.5°F for two days.", [])
    conditions = list(st1.complaints.keys())
    notes = []
    if st1.temperature:
        notes.append(f"temperature: {st1.temperature}")
    for comp in st1.complaints.values():
        if comp.data.get("duration"):
            notes.append(f"duration: {comp.data['duration']}")
    assert conditions
    save_health_record(
        u["user_id"],
        st1.subject_relation or "self",
        member_label=st1.subject_label or st1.subject_relation or "self",
        age=st1.patient_age,
        conditions=conditions,
        allergies=st1.allergies,
        notes=notes,
        db_path=db,
    )

    # Chat 2: new chat "Hi" recalls mother's fever
    followup = build_recovery_followup_hint(u["auth_token"], db_path=db)
    assert followup is not None
    assert "mother" in followup.lower()
    assert "fever" in followup.lower()
    assert "feeling better now?" in followup.lower()
