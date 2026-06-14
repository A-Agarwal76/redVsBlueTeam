"""
LoggerAgent — Full Observability Logger
Responsibilities:
  - Assign a unique Run ID to every simulation
  - Log every agent invocation with: inputs, outputs, duration_ms, round, timestamp
  - Log structured state-machine events (as before)
  - Store run config for deterministic replay
  - Export a self-contained "Run Bundle" JSON that can be replayed exactly
"""

import json
import time
import uuid
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LogEvent:
    """Structured state-machine / system event."""
    run_id: str
    round_number: int
    state: str
    agent: str
    event: str
    details: dict = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InvocationRecord:
    """Full record of a single agent method call."""
    run_id: str
    invocation_id: str          # unique per call
    seq: int                    # global sequence within this run
    round_number: int
    agent: str
    method: str
    inputs: dict                # sanitised copy of arguments
    outputs: dict               # sanitised copy of return value
    duration_ms: float          # wall-clock time for the call
    success: bool
    error: str                  # empty string if success
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RunConfig:
    """Everything needed to replay a run deterministically."""
    run_id: str
    started_at: str
    total_rounds: int
    ids_sensitivity: float
    firewall_speed: float
    seed: int | None            # None = random (non-replayable)
    replayable: bool            # True only when seed is set

    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# LoggerAgent
# ─────────────────────────────────────────────────────────────────────────────

class LoggerAgent:
    """
    Full-observability logger for the simulation.

    Usage:
        logger = LoggerAgent(config=RunConfig(...))
        # Log an event
        logger.log(round_number=1, state="ATTACK", agent="AttackAgent",
                   event="attack_launched", details={...})
        # Log an invocation (use as context manager)
        with logger.invocation(round_number=1, agent="DetectionAgent", method="analyze",
                               inputs={"attack_type": "DDoS"}) as inv:
            result = detection_agent.analyze(attack)
            inv.set_output({"detected": True, "latency_ms": 62.4})
        # Export everything
        bundle = logger.export_bundle()
    """

    def __init__(self, config: RunConfig | None = None):
        self.name = "LoggerAgent"
        self._config: RunConfig = config or RunConfig(
            run_id=self._new_run_id(),
            started_at=datetime.now(timezone.utc).isoformat(),
            total_rounds=10,
            ids_sensitivity=0.75,
            firewall_speed=0.80,
            seed=None,
            replayable=False,
        )
        self._events: list[LogEvent] = []
        self._invocations: list[InvocationRecord] = []
        self._inv_seq: int = 0

    # ── Run ID ────────────────────────────────────────────────────────────────

    @staticmethod
    def _new_run_id() -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        short = str(uuid.uuid4())[:8].upper()
        return f"RUN-{ts}-{short}"

    @property
    def run_id(self) -> str:
        return self._config.run_id

    @property
    def config(self) -> RunConfig:
        return self._config

    # ── Event log (state-machine events) ─────────────────────────────────────

    def log(
        self,
        round_number: int,
        state: str,
        agent: str,
        event: str,
        details: dict[str, Any] | None = None,
    ) -> LogEvent:
        entry = LogEvent(
            run_id=self.run_id,
            round_number=round_number,
            state=state,
            agent=agent,
            event=event,
            details=details or {},
        )
        self._events.append(entry)
        return entry

    def get_events(self) -> list[dict]:
        return [e.to_dict() for e in self._events]

    def get_events_for_round(self, round_number: int) -> list[dict]:
        return [e.to_dict() for e in self._events if e.round_number == round_number]

    # ── Invocation logger (every agent call) ──────────────────────────────────

    def record_invocation(
        self,
        round_number: int,
        agent: str,
        method: str,
        inputs: dict,
        outputs: dict,
        duration_ms: float,
        success: bool = True,
        error: str = "",
    ) -> InvocationRecord:
        self._inv_seq += 1
        record = InvocationRecord(
            run_id=self.run_id,
            invocation_id=str(uuid.uuid4())[:12].upper(),
            seq=self._inv_seq,
            round_number=round_number,
            agent=agent,
            method=method,
            inputs=inputs,
            outputs=outputs,
            duration_ms=round(duration_ms, 3),
            success=success,
            error=error,
        )
        self._invocations.append(record)
        return record

    def get_invocations(self) -> list[dict]:
        return [r.to_dict() for r in self._invocations]

    def get_invocations_for_agent(self, agent: str) -> list[dict]:
        return [r.to_dict() for r in self._invocations if r.agent == agent]

    def get_invocations_for_round(self, round_number: int) -> list[dict]:
        return [r.to_dict() for r in self._invocations if r.round_number == round_number]

    # ── Convenience: timed invocation helper ─────────────────────────────────

    class _InvocationCtx:
        """Context manager that times the call and records it."""
        def __init__(self, logger: "LoggerAgent", round_number: int,
                     agent: str, method: str, inputs: dict):
            self._logger = logger
            self._round = round_number
            self._agent = agent
            self._method = method
            self._inputs = inputs
            self._outputs: dict = {}
            self._t0: float = 0.0

        def set_output(self, outputs: dict):
            self._outputs = outputs

        def __enter__(self):
            self._t0 = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            duration_ms = (time.perf_counter() - self._t0) * 1000
            self._logger.record_invocation(
                round_number=self._round,
                agent=self._agent,
                method=self._method,
                inputs=self._inputs,
                outputs=self._outputs,
                duration_ms=duration_ms,
                success=exc_type is None,
                error=str(exc_val) if exc_val else "",
            )
            return False  # don't suppress exceptions

    def invocation(self, round_number: int, agent: str,
                   method: str, inputs: dict) -> "_InvocationCtx":
        """Use as: `with logger.invocation(...) as inv: inv.set_output({...})`"""
        return self._InvocationCtx(self, round_number, agent, method, inputs)

    # ── Run Bundle (full export for replay) ───────────────────────────────────

    def export_bundle(self, summary: dict | None = None) -> dict:
        """
        Export a self-contained run bundle that can replayed.
        Contains: run_config, summary, events log, invocation log.
        """
        return {
            "schema_version": "2.0",
            "run_config":     self._config.to_dict(),
            "summary":        summary or {},
            "events":         self.get_events(),
            "invocations":    self.get_invocations(),
            "replay_instructions": (
                "Set all sidebar sliders to the values in run_config and upload "
                "this file with the 'Replay Run' uploader to reproduce this run exactly."
                if self._config.replayable else
                "This run used a random seed and cannot be replayed exactly. "
                "Set seed != 0 to enable deterministic replay."
            ),
        }

    def export_bundle_json(self, indent: int = 2) -> str:
        return json.dumps(self.export_bundle(), indent=indent)

    # ── Backward-compat shim ──────────────────────────────────────────────────

    def to_json(self, indent: int = 2) -> str:
        """Alias kept for backward compatibility — exports just events."""
        return json.dumps(self.get_events(), indent=indent)

    def get_all(self) -> list[dict]:
        return self.get_events()

    def clear(self):
        self._events.clear()
        self._invocations.clear()
        self._inv_seq = 0

    @property
    def count(self) -> int:
        return len(self._events)

    @property
    def invocation_count(self) -> int:
        return len(self._invocations)
