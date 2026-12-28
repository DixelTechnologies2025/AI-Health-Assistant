"""Account-based health memory with per-family-member isolation and explicit consent."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any



from threading import RLock

_POSTGRES_POOLS = {}
_POOL_LOCK = RLock()
_SCHEMA_LOCK = RLock()
_INITIALIZED_SCHEMAS = set()


def _get_postgres_pool(url):
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    with _POOL_LOCK:
        pool = _POSTGRES_POOLS.get(url)

        if pool is None:
            pool = ConnectionPool(
                conninfo=url,
                min_size=1,
                max_size=3,
                timeout=20,
                max_idle=300,
                max_lifetime=1800,
                kwargs={
                    "sslmode": "require",
                    "connect_timeout": 15,
                    "row_factory": dict_row,
                },
                open=False,
            )
            pool.open()
            _POSTGRES_POOLS[url] = pool

        return pool


class _PostgresConnection:
    def __init__(self, url):
        self.pool = _get_postgres_pool(url)
        self.conn = self.pool.getconn()
        self._released = False

    def execute(self, sql, params=()):
        import psycopg

        sql = sql.replace("?", "%s")
        sql = sql.replace(" REAL ", " DOUBLE PRECISION ")

        try:
            return self.conn.execute(sql, params)
        except psycopg.errors.UniqueViolation as exc:
            raise sqlite3.IntegrityError(
                "Duplicate database record"
            ) from exc

    def commit(self):
        self.conn.commit()

    def rollback(self):
        self.conn.rollback()

    def close(self):
        if not self._released:
            self._released = True
            self.pool.putconn(self.conn)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.conn.commit()
            else:
                self.conn.rollback()
        finally:
            self.close()


def _default_db_path() -> str:
    return os.getenv("CAREPULSE_ACCOUNT_DB_PATH", "data/account_memory.db")



class _ClosingSQLiteConnection(sqlite3.Connection):
    """Commit or rollback transactions and always close the connection."""

    def __exit__(self, exc_type, exc, tb):
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            self.close()


def _connect(db_path: str | None = None):
    database_url = os.getenv("CAREPULSE_DATABASE_URL", "").strip()

    if database_url and db_path is None:
        conn = _PostgresConnection(database_url)

        try:
            with _SCHEMA_LOCK:
                if database_url not in _INITIALIZED_SCHEMAS:
                    _initialize_account_tables(conn)
                    _INITIALIZED_SCHEMAS.add(database_url)
            return conn
        except Exception:
            conn.close()
            raise
    else:
        path = db_path or _default_db_path()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            path,
            factory=_ClosingSQLiteConnection,
        )
        conn.row_factory = sqlite3.Row

    _initialize_account_tables(conn)
    return conn


def _initialize_account_tables(conn):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_salt TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS auth_tokens (
            token TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            created_at REAL NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS health_records (
            user_id TEXT NOT NULL,
            member_relation TEXT NOT NULL,
            member_label TEXT NOT NULL,
            age TEXT,
            conditions_json TEXT NOT NULL DEFAULT '[]',
            allergies_json TEXT NOT NULL DEFAULT '[]',
            notes_json TEXT NOT NULL DEFAULT '[]',
            updated_at REAL NOT NULL,
            PRIMARY KEY (user_id, member_relation),
            FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS voice_preferences (
            user_id TEXT PRIMARY KEY,
            voice_id TEXT NOT NULL,
            updated_at REAL NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
        )
        """
    )
    conn.commit()


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()


def register_user(username: str, password: str, db_path: str | None = None) -> dict[str, str]:
    """Register a new user and return {user_id, auth_token}."""
    uname = (username or "").strip().lower()
    if not uname or not password or len(password) < 6:
        raise ValueError("Username and password (min 6 chars) are required")
    user_id = f"usr_{secrets.token_hex(12)}"
    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)
    token = secrets.token_urlsafe(32)
    now = time.time()
    with _connect(db_path) as conn:
        try:
            conn.execute(
                "INSERT INTO users (user_id, username, password_salt, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, uname, salt, pw_hash, now),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("Username already exists") from exc
        conn.execute(
            "INSERT INTO auth_tokens (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, user_id, now),
        )
        conn.commit()
    return {"user_id": user_id, "auth_token": token}


def login_user(username: str, password: str, db_path: str | None = None) -> dict[str, str] | None:
    """Authenticate username/password and return {user_id, auth_token}, or None."""
    uname = (username or "").strip().lower()
    if not uname or not password:
        return None
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT user_id, password_salt, password_hash FROM users WHERE username = ?",
            (uname,),
        ).fetchone()
        if not row:
            return None
        candidate = _hash_password(password, row["password_salt"])
        if not hmac.compare_digest(candidate, row["password_hash"]):
            return None
        token = secrets.token_urlsafe(32)
        conn.execute(
            "INSERT INTO auth_tokens (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, row["user_id"], time.time()),
        )
        conn.commit()
        return {"user_id": row["user_id"], "auth_token": token}


def authenticate_token(token: str | None, db_path: str | None = None) -> str | None:
    """Resolve an auth_token to an authenticated user_id (never a conversation_id)."""
    if not token or not token.strip():
        return None
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT user_id FROM auth_tokens WHERE token = ? AND created_at >= ?",
            (token.strip(), time.time() - 30 * 24 * 60 * 60),
        ).fetchone()
        return str(row["user_id"]) if row else None



def get_account_username(
    user_id: str,
    db_path: str | None = None,
) -> str:
    """Retrieve username for an authenticated account."""
    if not user_id:
        return ""

    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT username FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()

    return str(row["username"] or "").strip() if row else ""




def get_authenticated_patient_profile(
    user_id: str,
    db_path: str | None = None,
) -> dict:
    """Load server-side profile for an already authenticated account."""

    profile = {
        "user_id": "",
        "name": "",
        "age": None,
    }

    if not user_id:
        return profile

    with _connect(db_path) as conn:
        account = conn.execute(
            "SELECT user_id, username FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()

        if not account:
            return profile

        profile["user_id"] = str(account["user_id"])
        profile["name"] = str(account["username"] or "").strip()

        record = conn.execute(
            """
            SELECT age
            FROM health_records
            WHERE user_id = ?
              AND member_relation = ?
            """,
            (user_id, "self"),
        ).fetchone()

        if record and record["age"] is not None:
            try:
                age = int(str(record["age"]).strip())

                if 0 <= age <= 120:
                    profile["age"] = age

            except (ValueError, TypeError):
                pass

    return profile


def revoke_auth_token(token: str | None, db_path: str | None = None) -> bool:
    if not token or not token.strip():
        return False

    with _connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM auth_tokens WHERE token = ?",
            (token.strip(),),
        )
        conn.commit()
        return cur.rowcount > 0


def save_health_record(
    user_id: str,
    member_relation: str,
    *,
    consent_granted: bool = True,
    member_label: str = "",
    age: str | None = None,
    conditions: list[str] | None = None,
    allergies: list[str] | None = None,
    notes: list[str] | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Save a family member's health record only when explicit consent_granted=True."""
    if not consent_granted:
        return {
            "saved": False,
            "needs_permission": True,
            "prompt": "May I save these health details to your account for future chats?",
        }
    rel = (member_relation or "self").strip().lower()
    label = (member_label or rel).strip()
    now = time.time()
    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT age, conditions_json, allergies_json, notes_json FROM health_records WHERE user_id = ? AND member_relation = ?",
            (user_id, rel),
        ).fetchone()
        merged_age = age if age is not None else (existing["age"] if existing else None)
        merged_conds = sorted(set((json.loads(existing["conditions_json"]) if existing else []) + (conditions or [])))
        merged_allergies = sorted(set((json.loads(existing["allergies_json"]) if existing else []) + (allergies or [])))
        merged_notes = list(dict.fromkeys((json.loads(existing["notes_json"]) if existing else []) + (notes or [])))
        conn.execute(
            """
            INSERT INTO health_records (user_id, member_relation, member_label, age, conditions_json, allergies_json, notes_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, member_relation) DO UPDATE SET
                member_label = excluded.member_label,
                age = excluded.age,
                conditions_json = excluded.conditions_json,
                allergies_json = excluded.allergies_json,
                notes_json = excluded.notes_json,
                updated_at = excluded.updated_at
            """,
            (
                user_id,
                rel,
                label,
                merged_age,
                json.dumps(merged_conds),
                json.dumps(merged_allergies),
                json.dumps(merged_notes),
                now,
            ),
        )
        conn.commit()
    return {"saved": True, "member_relation": rel}


def get_user_history(
    user_id: str,
    member_relation: str | None = None,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    """Return saved health records for an authenticated user (optionally filtered by family member)."""
    with _connect(db_path) as conn:
        if member_relation:
            rows = conn.execute(
                "SELECT * FROM health_records WHERE user_id = ? AND member_relation = ? ORDER BY updated_at DESC",
                (user_id, member_relation.strip().lower()),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM health_records WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
    return [
        {
            "member_relation": r["member_relation"],
            "member_label": r["member_label"],
            "age": r["age"],
            "conditions": json.loads(r["conditions_json"]),
            "allergies": json.loads(r["allergies_json"]),
            "notes": json.loads(r["notes_json"]),
            "updated_at": r["updated_at"],
        }
        for r in rows
    ]


def delete_user_history(
    user_id: str,
    member_relation: str | None = None,
    db_path: str | None = None,
) -> int:
    """Delete saved health records for an authenticated user (all or one family member)."""
    with _connect(db_path) as conn:
        if member_relation:
            cur = conn.execute(
                "DELETE FROM health_records WHERE user_id = ? AND member_relation = ?",
                (user_id, member_relation.strip().lower()),
            )
        else:
            cur = conn.execute("DELETE FROM health_records WHERE user_id = ?", (user_id,))
        conn.commit()
        return cur.rowcount


def build_account_memory_context(auth_token: str | None, db_path: str | None = None) -> str | None:
    """Resolve auth_token to user_id and format saved family-member history for the AI."""
    user_id = authenticate_token(auth_token, db_path=db_path)
    if not user_id:
        return None
    records = get_user_history(user_id, db_path=db_path)
    if not records:
        return None
    lines = ["SAVED ACCOUNT HISTORY (for authenticated user only):"]
    for r in records:
        parts = [f"member={r['member_relation']}"]
        if r.get("age"):
            parts.append(f"age={r['age']}")
        if r.get("conditions"):
            parts.append(f"conditions={', '.join(r['conditions'])}")
        if r.get("allergies"):
            parts.append(f"allergies={', '.join(r['allergies'])}")
        if r.get("notes"):
            parts.append(f"notes={'; '.join(r['notes'])}")
        lines.append("- " + " | ".join(parts))
    lines.append(
        "INSTRUCTION: On the first turn of a new chat, naturally ask about recovery from the most recent saved issue first "
        "(e.g., 'Last time, you mentioned your mother had a fever of 101.5°F. Is she feeling better now?'). "
        "If the user also reports a new symptom, acknowledge the new symptom too and do not ignore it. Avoid repeating old questions."
    )
    return "\n".join(lines)


def build_recovery_followup_hint(auth_token: str | None, db_path: str | None = None) -> str | None:
    """Return a natural recovery check-in question for the most recent saved record, if any."""
    user_id = authenticate_token(auth_token, db_path=db_path)
    if not user_id:
        return None
    records = get_user_history(user_id, db_path=db_path)
    if not records:
        return None
    latest = records[0]
    rel = latest.get("member_relation", "self")
    subj = "you" if rel == "self" else f"your {rel}"
    pron = "Are you" if rel == "self" else ("Is she" if rel in {"mother", "wife", "daughter", "sister"} else "Is he")
    cond = (latest.get("conditions") or ["health issue"])[0]
    temp_note = next((n for n in (latest.get("notes") or []) if "temperature:" in n.lower()), "")
    if temp_note:
        temp_val = temp_note.split(":", 1)[1].strip()
        return f"Last time, you mentioned {subj} had a {cond} of {temp_val}. {pron} feeling better now?"
    return f"Last time, you mentioned {subj} had {cond}. {pron} feeling better now?"


def get_user_voice_preference(user_id: str, default: str = "in_en_female") -> str:
    """Return the user's saved voice_id from the account database."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT voice_id FROM voice_preferences WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        return str(row["voice_id"]) if row else default


def set_user_voice_preference(user_id: str, voice_id: str) -> None:
    """Persist the user's voice_id in the account database."""
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO voice_preferences (user_id, voice_id, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                voice_id = excluded.voice_id,
                updated_at = excluded.updated_at
            """,
            (user_id, voice_id, time.time()),
        )
        conn.commit()


def _ensure_session_tables(conn) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_sessions (
            session_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT 'Health Consultation',
            topic TEXT NOT NULL DEFAULT '',
            facts_json TEXT NOT NULL DEFAULT '{}',
            turns_json TEXT NOT NULL DEFAULT '[]',
            tokens_used INTEGER NOT NULL DEFAULT 0,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_updated ON chat_sessions(user_id, updated_at DESC)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_token_usage (
            user_id TEXT PRIMARY KEY,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            total_tokens INTEGER NOT NULL DEFAULT 0,
            updated_at REAL NOT NULL
        )
        """
    )


def save_chat_session_turn(
    user_id: str,
    session_id: str,
    topic: str,
    facts: dict,
    turns: list[dict[str, str]],
    turn_tokens: int = 0,
    db_path: str | None = None,
) -> int:
    """Persist session turns/facts and increment cumulative tokens_used in SQLite."""
    uid = (user_id or "web_guest").strip() or "web_guest"
    sid = (session_id or "default_session").strip() or "default_session"
    first_user = next((t.get("text", "") for t in turns if t.get("role") == "user" and t.get("text")), "")
    title = (first_user[:48] + ("..." if len(first_user) > 48 else "")) or (topic.replace("_", " ").title() if topic else "Health Consultation")
    now = time.time()
    with _connect(db_path) as conn:
        _ensure_session_tables(conn)
        prev = conn.execute(
            "SELECT tokens_used FROM chat_sessions WHERE session_id = ?", (sid,)
        ).fetchone()
        session_tokens = (int(prev["tokens_used"]) if prev else 0) + max(0, int(turn_tokens))
        conn.execute(
            """
            INSERT INTO chat_sessions (session_id, user_id, title, topic, facts_json, turns_json, tokens_used, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                user_id = excluded.user_id,
                title = CASE WHEN chat_sessions.title = 'Health Consultation' THEN excluded.title ELSE chat_sessions.title END,
                topic = COALESCE(NULLIF(excluded.topic, ''), chat_sessions.topic),
                facts_json = excluded.facts_json,
                turns_json = excluded.turns_json,
                tokens_used = excluded.tokens_used,
                updated_at = excluded.updated_at
            """,
            (
                sid,
                uid,
                title,
                topic or "",
                json.dumps(facts or {}, ensure_ascii=False),
                json.dumps(turns[-24:], ensure_ascii=False),
                session_tokens,
                now,
            ),
        )
        conn.commit()
        return session_tokens


def record_user_tokens(
    user_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    db_path: str | None = None,
) -> dict[str, int]:
    """Increment and return cumulative token usage for a user."""
    uid = (user_id or "web_guest").strip() or "web_guest"
    now = time.time()
    with _connect(db_path) as conn:
        _ensure_session_tables(conn)
        conn.execute(
            """
            INSERT INTO user_token_usage (user_id, prompt_tokens, completion_tokens, total_tokens, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                prompt_tokens = user_token_usage.prompt_tokens + excluded.prompt_tokens,
                completion_tokens = user_token_usage.completion_tokens + excluded.completion_tokens,
                total_tokens = user_token_usage.total_tokens + excluded.total_tokens,
                updated_at = excluded.updated_at
            """,
            (uid, max(0, prompt_tokens), max(0, completion_tokens), max(0, total_tokens), now),
        )
        conn.commit()
        row = conn.execute(
            "SELECT prompt_tokens, completion_tokens, total_tokens FROM user_token_usage WHERE user_id = ?",
            (uid,),
        ).fetchone()
        return {
            "prompt_tokens": int(row["prompt_tokens"]) if row else 0,
            "completion_tokens": int(row["completion_tokens"]) if row else 0,
            "total_tokens": int(row["total_tokens"]) if row else 0,
        }


def get_user_token_totals(user_id: str, db_path: str | None = None) -> dict[str, int]:
    uid = (user_id or "web_guest").strip() or "web_guest"
    with _connect(db_path) as conn:
        _ensure_session_tables(conn)
        row = conn.execute(
            "SELECT prompt_tokens, completion_tokens, total_tokens FROM user_token_usage WHERE user_id = ?",
            (uid,),
        ).fetchone()
        return {
            "prompt_tokens": int(row["prompt_tokens"]) if row else 0,
            "completion_tokens": int(row["completion_tokens"]) if row else 0,
            "total_tokens": int(row["total_tokens"]) if row else 0,
        }


def get_recent_chat_session(
    user_id: str,
    exclude_session_id: str | None = None,
    target_session_id: str | None = None,
    db_path: str | None = None,
) -> dict | None:
    """Load a specific saved session or the user's most recent previous session."""
    uid = (user_id or "web_guest").strip() or "web_guest"
    with _connect(db_path) as conn:
        _ensure_session_tables(conn)
        if target_session_id:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE session_id = ? AND user_id = ?",
                (target_session_id, uid),
            ).fetchone()
        elif exclude_session_id:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE user_id = ? AND session_id != ? ORDER BY updated_at DESC LIMIT 1",
                (uid, exclude_session_id),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE user_id = ? ORDER BY updated_at DESC LIMIT 1",
                (uid,),
            ).fetchone()
        if not row:
            return None
        return {
            "session_id": row["session_id"],
            "user_id": row["user_id"],
            "title": row["title"],
            "topic": row["topic"],
            "facts": json.loads(row["facts_json"] or "{}"),
            "turns": json.loads(row["turns_json"] or "[]"),
            "tokens_used": int(row["tokens_used"] or 0),
            "updated_at": row["updated_at"],
        }


def list_user_chat_sessions(user_id: str, limit: int = 20, db_path: str | None = None) -> list[dict]:
    uid = (user_id or "web_guest").strip() or "web_guest"
    with _connect(db_path) as conn:
        _ensure_session_tables(conn)
        rows = conn.execute(
            "SELECT session_id, title, topic, facts_json, turns_json, tokens_used, updated_at "
            "FROM chat_sessions WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
            (uid, limit),
        ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "title": r["title"],
                "topic": r["topic"],
                "facts": json.loads(r["facts_json"] or "{}"),
                "turns": json.loads(r["turns_json"] or "[]"),
                "tokens_used": int(r["tokens_used"] or 0),
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]


def _ensure_recovery_preferences(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS recovery_preferences (
            user_id TEXT PRIMARY KEY,
            enabled INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (user_id)
                REFERENCES users(user_id) ON DELETE CASCADE
        )
    """)


def set_recovery_preference(
    auth_token, enabled, db_path=None
):
    uid = authenticate_token(auth_token, db_path=db_path)

    if not uid:
        raise PermissionError("Authentication required")

    if not isinstance(enabled, bool):
        raise ValueError("Boolean preference required")

    with _connect(db_path) as conn:
        _ensure_recovery_preferences(conn)

        conn.execute("""
            INSERT INTO recovery_preferences (user_id, enabled)
            VALUES (?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                enabled = excluded.enabled
        """, (uid, int(enabled)))

        conn.commit()

    return enabled


def get_recovery_preference(auth_token, db_path=None):
    uid = authenticate_token(auth_token, db_path=db_path)

    if not uid:
        return False

    with _connect(db_path) as conn:
        _ensure_recovery_preferences(conn)

        row = conn.execute(
            "SELECT enabled FROM recovery_preferences WHERE user_id = ?",
            (uid,),
        ).fetchone()

        return bool(row["enabled"]) if row else False
