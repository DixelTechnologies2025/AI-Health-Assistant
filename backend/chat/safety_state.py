"""Session-scoped safety context for shared conversation routing."""

from dataclasses import dataclass, field
import time


@dataclass
class SafetySessionState:
    """Retain unresolved safety concerns within a session.

    This state is not a clinical assessment or safety clearance.
    """

    session_id: str

    crisis_pending: bool = False
    poisoning_pending: bool = False

    medical_emergency_pending: bool = False
    medical_emergency_patient: str | None = None
    medical_emergency_patients: set[str] = field(
        default_factory=set
    )
    medical_emergency_unknown_patient: bool = False
    emergency_active_patient: str | None = "self"

    ambulance_requested_patients: set[str] = field(
        default_factory=set
    )

    doctor_assessed_patients: set[str] = field(
        default_factory=set
    )

    doctor_symptom_question_patients: set[str] = field(
        default_factory=set
    )

    reported_improvement_patients: set[str] = field(
        default_factory=set
    )



    patient_label: str | None = None
    patient_ambiguous: bool = False

    pending_safety_question: str | None = None

    active_reasons: set[str] = field(
        default_factory=set
    )

    last_touched: float = field(
        default_factory=time.time
    )

    @property
    def has_pending_concern(self) -> bool:
        return (
            self.crisis_pending
            or self.poisoning_pending
        )

    def touch(self) -> None:
        self.last_touched = time.time()

    def record_crisis(self) -> None:
        self.crisis_pending = True
        self.active_reasons.add("self_harm")
        self.touch()

    def record_poisoning(self) -> None:
        self.poisoning_pending = True
        self.active_reasons.add("possible_poisoning")
        self.touch()

    def record_medical_emergency(
        self,
        patient: str | None = None,
    ) -> None:
        self.medical_emergency_pending = True

        if patient:
            self.doctor_assessed_patients.discard(patient)
            self.doctor_symptom_question_patients.discard(patient)
            self.reported_improvement_patients.discard(patient)
            self.ambulance_requested_patients.discard(patient)
            self.medical_emergency_patients.add(patient)
            if len(self.medical_emergency_patients) == 1:
                self.medical_emergency_patient = patient
            else:
                self.medical_emergency_patient = None
        else:
            self.medical_emergency_unknown_patient = True

        self.active_reasons.add("medical_emergency")
        self.touch()

    def record_pending_question(
        self,
        question_type: str,
    ) -> None:
        self.pending_safety_question = question_type
        self.touch()


class SafetyStateRegistry:
    """Manage in-memory safety states for individual sessions.

    Expiration and deletion are storage lifecycle operations.
    They do not establish that a safety concern is resolved.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = 3600,
        max_sessions: int = 1000,
    ):
        from threading import RLock
        from collections import OrderedDict
        import math

        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("TTL must be finite and positive.")

        if max_sessions <= 0:
            raise ValueError("Capacity must be positive.")

        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self._lock = RLock()
        self._states = OrderedDict()

    @staticmethod
    def _validate_session_id(session_id: str) -> str:

        if not isinstance(session_id, str):
            raise ValueError("A valid session ID is required.")

        if not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        if session_id != session_id.strip():
            raise ValueError("Session ID contains outer whitespace.")

        if session_id.lower() == "default":
            raise ValueError("Default session ID is not permitted.")

        return session_id

    def get_or_create(
        self,
        session_id: str,
    ) -> SafetySessionState:

        sid = self._validate_session_id(session_id)

        with self._lock:

            self.expire_stale()

            state = self._states.get(sid)

            if state is None:

                if len(self._states) >= self.max_sessions:
                    removable = next(
                        (
                            key
                            for key, existing in self._states.items()
                            if not existing.has_pending_concern
                            and not existing.medical_emergency_pending
                        ),
                        None,
                    )

                    if removable is None:
                        import logging

                        logging.getLogger(__name__).warning(
                            "Safety registry full; using temporary state."
                        )

                        return SafetySessionState(session_id=sid)

                    del self._states[removable]

                state = SafetySessionState(
                    session_id=sid
                )

                self._states[sid] = state

            state.touch()
            self._states.move_to_end(sid)

            return state

    def get_existing(
        self,
        session_id: str,
    ) -> SafetySessionState | None:

        sid = self._validate_session_id(session_id)

        with self._lock:

            self.expire_stale()

            return self._states.get(sid)

    def delete(self, session_id: str) -> bool:

        sid = self._validate_session_id(session_id)

        with self._lock:

            return self._states.pop(sid, None) is not None

    def expire_stale(
        self,
        now: float | None = None,
    ) -> int:

        current = time.time() if now is None else now

        with self._lock:

            expired = [
                sid
                for sid, state in self._states.items()
                if current - state.last_touched
                > self.ttl_seconds
            ]

            for sid in expired:
                del self._states[sid]

            return len(expired)

    def count(self) -> int:

        with self._lock:
            return len(self._states)


SAFETY_STATE_REGISTRY = SafetyStateRegistry()
