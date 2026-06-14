"""
StateMachine — Explicit, deterministic, logged state machine for the simulator.

States  : IDLE → ATTACK → DETECTION → MITIGATION → SCORING → END
               ↑__________________________________|  (next round loop)

Every transition is validated against TRANSITION_TABLE.
Every transition is recorded as an immutable TransitionRecord.
Illegal transitions raise StateMachineError immediately (fail-fast).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class SimState(Enum):
    IDLE       = "IDLE"
    ATTACK     = "ATTACK"
    DETECTION  = "DETECTION"
    MITIGATION = "MITIGATION"
    SCORING    = "SCORING"
    END        = "END"


class Trigger(Enum):
    START_SIM       = "start_simulation"
    LAUNCH_ATTACK   = "launch_attack"
    RUN_MITIGATION  = "run_mitigation"
    SKIP_MITIGATION = "skip_mitigation"
    SCORE_ROUND     = "score_round"
    NEXT_ROUND      = "next_round"
    END_SIM         = "end_simulation"


# ─────────────────────────────────────────────────────────────────────────────
# Deterministic transition table  (current_state, trigger) → next_state
# ─────────────────────────────────────────────────────────────────────────────

TRANSITION_TABLE: dict[tuple[SimState, Trigger], SimState] = {
    (SimState.IDLE,       Trigger.START_SIM):       SimState.ATTACK,
    (SimState.ATTACK,     Trigger.LAUNCH_ATTACK):   SimState.DETECTION,
    (SimState.DETECTION,  Trigger.RUN_MITIGATION):  SimState.MITIGATION,
    (SimState.DETECTION,  Trigger.SKIP_MITIGATION): SimState.SCORING,
    (SimState.MITIGATION, Trigger.SCORE_ROUND):     SimState.SCORING,
    (SimState.SCORING,    Trigger.NEXT_ROUND):      SimState.ATTACK,
    (SimState.SCORING,    Trigger.END_SIM):         SimState.END,
}


# ─────────────────────────────────────────────────────────────────────────────
# TransitionRecord — immutable log entry for a single transition
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TransitionRecord:
    seq:        int          # monotonically increasing sequence number
    round:      int          # simulation round number (0 = pre-game)
    from_state: SimState
    trigger:    Trigger
    to_state:   SimState
    reason:     str          # human-readable explanation
    timestamp:  str          # ISO-8601 UTC

    def to_dict(self) -> dict:
        return {
            "seq":       self.seq,
            "round":     self.round,
            "from":      self.from_state.value,
            "trigger":   self.trigger.value,
            "to":        self.to_state.value,
            "reason":    self.reason,
            "timestamp": self.timestamp,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Exception
# ─────────────────────────────────────────────────────────────────────────────

class StateMachineError(RuntimeError):
    """Raised when an illegal state transition is attempted."""


# ─────────────────────────────────────────────────────────────────────────────
# StateMachine
# ─────────────────────────────────────────────────────────────────────────────

class StateMachine:
    """
    Explicit, deterministic, logged state machine.

    Usage:
        sm = StateMachine(initial=SimState.IDLE)
        record = sm.fire(Trigger.START_SIM, round_number=0, reason="Starting sim")
        print(sm.state)   # SimState.ATTACK
    """

    def __init__(self, initial: SimState = SimState.IDLE):
        self._state: SimState = initial
        self._history: list[TransitionRecord] = []
        self._seq: int = 0

    @property
    def state(self) -> SimState:
        return self._state

    @property
    def history(self) -> list[TransitionRecord]:
        return list(self._history)   # defensive copy

    @property
    def history_dicts(self) -> list[dict]:
        return [r.to_dict() for r in self._history]

    def fire(
        self,
        trigger: Trigger,
        round_number: int = 0,
        reason: str = "",
    ) -> TransitionRecord:
        """
        Advance the state machine by firing a trigger.
        Raises StateMachineError for illegal transitions.
        Returns the TransitionRecord for this transition.
        """
        key = (self._state, trigger)
        next_state = TRANSITION_TABLE.get(key)

        if next_state is None:
            raise StateMachineError(
                f"Illegal transition: state={self._state.value} trigger={trigger.value}. "
                f"Valid triggers from this state: "
                f"{[t.value for (s, t) in TRANSITION_TABLE if s == self._state]}"
            )

        self._seq += 1
        record = TransitionRecord(
            seq=self._seq,
            round=round_number,
            from_state=self._state,
            trigger=trigger,
            to_state=next_state,
            reason=reason,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self._history.append(record)
        self._state = next_state
        return record

    def can_fire(self, trigger: Trigger) -> bool:
        """Return True if the given trigger is valid from the current state."""
        return (self._state, trigger) in TRANSITION_TABLE

    def valid_triggers(self) -> list[Trigger]:
        """Return all triggers that can be fired from the current state."""
        return [t for (s, t) in TRANSITION_TABLE if s == self._state]

    def reset(self, initial: Optional[SimState] = None) -> None:
        """Reset to the initial state (optionally to a specific state)."""
        self._state = initial or SimState.IDLE
        self._history.clear()
        self._seq = 0
