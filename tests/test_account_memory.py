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
    db = str(tmp_path / "acct2.db")
    monkeypatch.setenv("CAREPULSE_ACCOUNT_DB_PATH", db)

    u1 = register_user("bob", "pass1234", db_path=db)
    u2 = register_user("carol", "pass5678", db_path=db)

    async def _run():
        # Unauthenticated API access rejected with 401
        with pytest.raises(HTTPException) as exc:
            await api_get_account_memory(_make_req(None))
        assert exc.value.status_code == 401

        # Save separate family members for bob with consent
        await api_save_account_memory(
            _make_req(u1["auth_token"]),
            {
                "member_relation": "self",
                "member_label": "Bob",
                "age": "35 years",
                "conditions": ["diabetes"],
                "allergies": ["peanut"],
                "consent_granted": True,
            },
        )
        await api_save_account_memory(
            _make_req(u1["auth_token"]),
            {
                "member_relation": "mother",
                "member_label": "Bob's mother",
                "age": "62 years",
                "conditions": ["hypertension"],
                "consent_granted": True,
            },
        )

        # Bob recalls both family members separately
        bob_mem = await api_get_account_memory(_make_req(u1["auth_token"]))
        assert len(bob_mem["records"]) == 2
        rels = {r["member_relation"]: r for r in bob_mem["records"]}
        assert rels["self"]["conditions"] == ["diabetes"]
        assert rels["mother"]["conditions"] == ["hypertension"]

        # Carol cannot see Bob's records
        carol_mem = await api_get_account_memory(_make_req(u2["auth_token"]))
        assert carol_mem["records"] == []

        # Delete only mother's record for Bob
        del_mother = await api_delete_account_memory(_make_req(u1["auth_token"]), member_relation="mother")
        assert del_mother == {"deleted": True, "count": 1}
        bob_after = await api_get_account_memory(_make_req(u1["auth_token"]))
        assert len(bob_after["records"]) == 1
        assert bob_after["records"][0]["member_relation"] == "self"

        # Delete remaining history
        del_all = await api_delete_account_memory(_make_req(u1["auth_token"]))
        assert del_all == {"deleted": True, "count": 1}

    asyncio.run(_run())
    assert get_user_history(u1["user_id"], db_path=db) == []
