"""
RefereeAgent — Orchestrator using the explicit StateMachine + full observability logging.
Every state change goes through StateMachine.fire() — validated, logged, deterministic.
Every agent invocation is timed and recorded via LoggerAgent.record_invocation().
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from .attack_agent import AttackAgent, AttackEvent
from .detection_agent import DetectionAgent, DetectionResult
from .mitigation_agent import MitigationAgent, MitigationResult
from .logger_agent import LoggerAgent, RunConfig
from .state_machine import StateMachine, SimState, Trigger, TransitionRecord


# ─────────────────────────────────────────────────────────────────────────────
# Result data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RoundResult:
    round_number: int
    state_path: list[str]           # ordered list of states visited this round
    attack: AttackEvent
    detection: DetectionResult
    mitigation: Optional[MitigationResult]
    red_points: float
    blue_points: float
    outcome: str                    # BREACH | PARTIAL_BREACH | DEFENDED | MISSED
    detection_latency_ms: float
    breach_score: float


@dataclass
class SimulationSummary:
    total_rounds: int
    red_total_score: float
    blue_total_score: float
    total_breaches: int
    total_defenses: int
    total_partial: int
    total_missed: int
    avg_detection_latency_ms: float
    rounds: list[RoundResult] = field(default_factory=list)
    winner: str = ""
    transition_history: list[dict] = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Deterministic scoring table (pure function — no randomness)
# ─────────────────────────────────────────────────────────────────────────────

def compute_score(
    breach_value: int,
    outcome: str,
    residual_risk: float = 0.0,
) -> tuple[float, float, float]:
    """
    Deterministic scoring — given outcome + residual_risk the result is always the same.
    Returns: (red_pts, blue_pts, breach_score)
    """
    bv = breach_value
    if outcome == "DEFENDED":
        return 0.0, float(bv), 0.0
    elif outcome == "PARTIAL_BREACH":
        r = residual_risk
        red  = round(bv * r, 2)
        blue = round(bv * (1.0 - r), 2)
        return red, blue, round(red * 1.25, 2)
    elif outcome == "MISSED":
        red = round(bv * 1.5, 2)
        return red, 0.0, round(red * 1.5, 2)
    else:  # BREACH — mitigation failed
        return float(bv), round(bv * 0.1, 2), round(bv * 1.2, 2)


# ─────────────────────────────────────────────────────────────────────────────
# RefereeAgent
# ─────────────────────────────────────────────────────────────────────────────

class RefereeAgent:
    """
    Referee Agent — state machine orchestrator with full invocation observability.
    - All state changes: via StateMachine.fire()
    - All agent calls: timed and recorded via LoggerAgent
    - Run ID assigned at init; run config stored for replay
    """

    def __init__(
        self,
        total_rounds: int = 10,
        ids_sensitivity: float = 0.75,
        firewall_speed: float = 0.80,
        seed: Optional[int] = None,
    ):
        self.total_rounds    = total_rounds
        self.name            = "RefereeAgent"

        # Build RunConfig — this is the full replay envelope
        from datetime import datetime, timezone
        run_config = RunConfig(
            run_id=LoggerAgent._new_run_id(),
            started_at=datetime.now(timezone.utc).isoformat(),
            total_rounds=total_rounds,
            ids_sensitivity=ids_sensitivity,
            firewall_speed=firewall_speed,
            seed=seed,
            replayable=seed is not None,
        )

        # Sub-agents (all seeded from the same seed for reproducibility)
        self.attack_agent     = AttackAgent(seed=seed)
        self.detection_agent  = DetectionAgent(sensitivity=ids_sensitivity, seed=seed)
        self.mitigation_agent = MitigationAgent(response_speed=firewall_speed, seed=seed)
        self.logger           = LoggerAgent(config=run_config)

        # Formal state machine — single source of truth for current state
        self.sm = StateMachine(initial=SimState.IDLE)

        self._red_score      = 0.0
        self._blue_score     = 0.0
        self._round_results: list[RoundResult] = []

    # ── convenience passthroughs ──────────────────────────────────────────────

    @property
    def run_id(self) -> str:
        return self.logger.run_id

    @property
    def state(self) -> SimState:
        return self.sm.state

    @property
    def transition_history(self) -> list[TransitionRecord]:
        return self.sm.history

    # ── internal: fire + log state transition ─────────────────────────────────

    def _fire(self, trigger: Trigger, round_number: int, reason: str) -> TransitionRecord:
        """Fire a state-machine trigger and mirror to structured logger."""
        t0 = time.perf_counter()
        record = self.sm.fire(trigger, round_number=round_number, reason=reason)
        dur = (time.perf_counter() - t0) * 1000
        self.logger.log(
            round_number=round_number,
            state=record.to_state.value,
            agent=self.name,
            event="state_transition",
            details=record.to_dict(),
        )
        # Also record the SM transition as an invocation for full observability
        self.logger.record_invocation(
            round_number=round_number,
            agent="StateMachine",
            method="fire",
            inputs={"trigger": trigger.value, "from_state": record.from_state.value, "reason": reason},
            outputs={"to_state": record.to_state.value, "seq": record.seq},
            duration_ms=dur,
            success=True,
        )
        return record

    # ── main simulation loop ──────────────────────────────────────────────────

    def run(self) -> SimulationSummary:
        """Execute the full multi-round simulation, logging every agent invocation."""
        # Log simulation start
        self.logger.log(0, SimState.IDLE.value, self.name, "simulation_start", {
            "total_rounds": self.total_rounds,
            "run_id": self.run_id,
            "replayable": self.logger.config.replayable,
        })

        # IDLE → ATTACK
        self._fire(Trigger.START_SIM, round_number=0,
                   reason="Simulation initialised; starting first round.")

        for rnd in range(1, self.total_rounds + 1):
            result = self._run_round(rnd)
            self._round_results.append(result)

            # After scoring: advance to next round OR end
            if rnd < self.total_rounds:
                self._fire(Trigger.NEXT_ROUND, round_number=rnd,
                           reason=f"Round {rnd} complete; starting round {rnd + 1}.")
            else:
                self._fire(Trigger.END_SIM, round_number=rnd,
                           reason=f"All {self.total_rounds} rounds complete.")

        self.logger.log(self.total_rounds, SimState.END.value, self.name, "simulation_end", {
            "red_score": self._red_score,
            "blue_score": self._blue_score,
            "total_invocations": self.logger.invocation_count,
            "total_events": self.logger.count,
        })
        return self._build_summary()

    def _run_round(self, rnd: int) -> RoundResult:
        state_path: list[str] = [self.sm.state.value]

        # ── ATTACK PHASE ──────────────────────────────────────────────────────
        # Log AttackAgent.generate_attack invocation
        t0 = time.perf_counter()
        attack = self.attack_agent.generate_attack(rnd)
        dur = (time.perf_counter() - t0) * 1000

        self.logger.record_invocation(
            round_number=rnd,
            agent=self.attack_agent.name,
            method="generate_attack",
            inputs={"round_number": rnd, "stealth_bonus": self.attack_agent._stealth_bonus},
            outputs={
                "attack_id":    attack.attack_id,
                "attack_type":  attack.attack_type,
                "severity":     attack.severity,
                "stealth":      round(attack.stealth, 4),
                "breach_value": attack.breach_value,
                "payload":      attack.payload[:80],
            },
            duration_ms=dur,
        )
        self.logger.log(rnd, SimState.ATTACK.value, self.attack_agent.name, "attack_launched", {
            "attack_id":  attack.attack_id,
            "type":       attack.attack_type,
            "severity":   attack.severity,
            "stealth":    attack.stealth,
            "payload":    attack.payload,
            "breach_val": attack.breach_value,
        })

        # ATTACK → DETECTION
        self._fire(Trigger.LAUNCH_ATTACK, round_number=rnd,
                   reason=f"Attack [{attack.attack_id}] launched; routing to IDS.")
        state_path.append(self.sm.state.value)

        # ── DETECTION PHASE ───────────────────────────────────────────────────
        t0 = time.perf_counter()
        detection = self.detection_agent.analyze(attack)
        dur = (time.perf_counter() - t0) * 1000

        self.logger.record_invocation(
            round_number=rnd,
            agent=self.detection_agent.name,
            method="analyze",
            inputs={
                "attack_id":   attack.attack_id,
                "attack_type": attack.attack_type,
                "stealth":     round(attack.stealth, 4),
                "severity":    attack.severity,
                "ids_sensitivity": self.detection_agent.sensitivity,
            },
            outputs={
                "detected":    detection.detected,
                "confidence":  round(detection.confidence, 4),
                "latency_ms":  round(detection.latency_ms, 2),
                "alert_level": detection.alert_level,
                "method":      detection.method,
            },
            duration_ms=dur,
        )
        self.logger.log(
            rnd, SimState.DETECTION.value, self.detection_agent.name,
            "attack_detected" if detection.detected else "attack_missed",
            {
                "attack_id":   attack.attack_id,
                "detected":    detection.detected,
                "confidence":  detection.confidence,
                "latency_ms":  detection.latency_ms,
                "alert_level": detection.alert_level,
                "method":      detection.method,
            },
        )

        mitigation: Optional[MitigationResult] = None
        outcome: str

        if detection.detected:
            # DETECTION → MITIGATION
            self._fire(
                Trigger.RUN_MITIGATION, round_number=rnd,
                reason=f"IDS detected [{attack.attack_id}] with {detection.confidence:.0%} confidence; "
                       f"escalating to firewall.",
            )
            state_path.append(self.sm.state.value)

            # ── MITIGATION PHASE ──────────────────────────────────────────────
            t0 = time.perf_counter()
            mitigation = self.mitigation_agent.respond(attack, detection)
            dur = (time.perf_counter() - t0) * 1000

            self.logger.record_invocation(
                round_number=rnd,
                agent=self.mitigation_agent.name,
                method="respond",
                inputs={
                    "attack_id":    attack.attack_id,
                    "attack_type":  attack.attack_type,
                    "severity":     attack.severity,
                    "confidence":   round(detection.confidence, 4),
                    "firewall_speed": self.mitigation_agent.response_speed,
                },
                outputs={
                    "countermeasure":   mitigation.countermeasure,
                    "mitigated":        mitigation.mitigated,
                    "partial_breach":   mitigation.partial_breach,
                    "response_time_ms": round(mitigation.response_time_ms, 2),
                    "residual_risk":    round(mitigation.residual_risk, 4),
                },
                duration_ms=dur,
            )
            self.logger.log(
                rnd, SimState.MITIGATION.value, self.mitigation_agent.name,
                "mitigation_applied" if mitigation.mitigated else "mitigation_failed",
                {
                    "attack_id":        attack.attack_id,
                    "countermeasure":   mitigation.countermeasure,
                    "mitigated":        mitigation.mitigated,
                    "response_time_ms": mitigation.response_time_ms,
                    "residual_risk":    mitigation.residual_risk,
                },
            )
            self.attack_agent.notify_detected()

            # Outcome: check mitigated FIRST, then partial_breach within success path
            if mitigation.mitigated:
                if not mitigation.partial_breach:
                    outcome = "DEFENDED"
                else:
                    outcome = "PARTIAL_BREACH"
            else:
                outcome = "BREACH"

            # MITIGATION → SCORING
            self._fire(
                Trigger.SCORE_ROUND, round_number=rnd,
                reason=f"Mitigation outcome={outcome}; proceeding to scoring.",
            )

        else:
            # DETECTION → SCORING (skip mitigation — attack evaded IDS)
            outcome = "MISSED"
            self.attack_agent.notify_evaded()
            self._fire(
                Trigger.SKIP_MITIGATION, round_number=rnd,
                reason=f"IDS missed [{attack.attack_id}]; attack evaded — no mitigation possible.",
            )

        state_path.append(self.sm.state.value)   # SCORING

        # ── SCORING PHASE (deterministic) ─────────────────────────────────────
        residual = mitigation.residual_risk if mitigation else 0.0

        t0 = time.perf_counter()
        red_pts, blue_pts, breach_score = compute_score(
            breach_value=attack.breach_value,
            outcome=outcome,
            residual_risk=residual,
        )
        dur = (time.perf_counter() - t0) * 1000

        self.logger.record_invocation(
            round_number=rnd,
            agent=self.name,
            method="compute_score",
            inputs={
                "breach_value": attack.breach_value,
                "outcome":      outcome,
                "residual_risk": round(residual, 4),
            },
            outputs={
                "red_pts":      red_pts,
                "blue_pts":     blue_pts,
                "breach_score": breach_score,
            },
            duration_ms=dur,
        )

        self._red_score  += red_pts
        self._blue_score += blue_pts

        self.logger.log(rnd, SimState.SCORING.value, self.name, "round_scored", {
            "attack_id":       attack.attack_id,
            "outcome":         outcome,
            "red_points":      red_pts,
            "blue_points":     blue_pts,
            "breach_score":    breach_score,
            "cumulative_red":  round(self._red_score, 2),
            "cumulative_blue": round(self._blue_score, 2),
        })

        return RoundResult(
            round_number=rnd,
            state_path=state_path,
            attack=attack,
            detection=detection,
            mitigation=mitigation,
            red_points=red_pts,
            blue_points=blue_pts,
            outcome=outcome,
            detection_latency_ms=detection.latency_ms if detection.detected else 0.0,
            breach_score=breach_score,
        )

    # ── summary ───────────────────────────────────────────────────────────────

    def _build_summary(self) -> SimulationSummary:
        breaches = sum(1 for r in self._round_results if r.outcome in ("BREACH", "MISSED", "PARTIAL_BREACH"))
        defenses = sum(1 for r in self._round_results if r.outcome == "DEFENDED")
        partials = sum(1 for r in self._round_results if r.outcome == "PARTIAL_BREACH")
        missed   = sum(1 for r in self._round_results if r.outcome == "MISSED")

        latencies = [r.detection_latency_ms for r in self._round_results if r.detection_latency_ms > 0]
        avg_lat   = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

        winner = "RED TEAM 🔴" if self._red_score > self._blue_score else "BLUE TEAM 🔵"
        return SimulationSummary(
            total_rounds=self.total_rounds,
            red_total_score=round(self._red_score, 2),
            blue_total_score=round(self._blue_score, 2),
            total_breaches=breaches,
            total_defenses=defenses,
            total_partial=partials,
            total_missed=missed,
            avg_detection_latency_ms=avg_lat,
            rounds=self._round_results,
            winner=winner,
            transition_history=self.sm.history_dicts,
        )

    @property
    def agent_stats(self) -> dict:
        return {
            "AttackAgent":     self.attack_agent.stats,
            "DetectionAgent":  self.detection_agent.stats,
            "MitigationAgent": self.mitigation_agent.stats,
        }

    # ── scoring module (callable externally for tests) ────────────────────────

    @staticmethod
    def score(breach_value: int, outcome: str, residual_risk: float = 0.0):
        return compute_score(breach_value, outcome, residual_risk)
