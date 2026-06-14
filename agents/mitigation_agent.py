"""
MitigationAgent — Blue Team Firewall / Incident Responder
Applies countermeasures when DetectionAgent raises an alert.
"""

import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from .attack_agent import AttackEvent
from .detection_agent import DetectionResult


COUNTERMEASURE_MATRIX = {
    "SQL_INJECTION":  {
        "actions": ["WAF Rule Applied", "Parameterised Query Enforced", "DB User Privilege Revoked"],
        "base_success": 0.92,
    },
    "DDOS":           {
        "actions": ["Rate Limiting Engaged", "Traffic Scrubbing Activated", "CDN Shield Deployed"],
        "base_success": 0.85,
    },
    "PHISHING":       {
        "actions": ["Malicious URL Blocked", "User Account Quarantined", "Email Gateway Rule Added"],
        "base_success": 0.78,
    },
    "XSS":            {
        "actions": ["Content-Security-Policy Hardened", "Input Sanitization Patched", "Session Invalidated"],
        "base_success": 0.90,
    },
    "RCE":            {
        "actions": ["Process Sandboxed", "Endpoint Isolated", "Patch Deployed (Emergency)"],
        "base_success": 0.75,
    },
    "BRUTE_FORCE":    {
        "actions": ["Account Locked Out", "MFA Enforced", "IP Blocked via Geo-fence"],
        "base_success": 0.95,
    },
    "MITM":           {
        "actions": ["Certificate Pinning Enabled", "Network Segment Isolated", "ARP Table Flushed"],
        "base_success": 0.80,
    },
    "ZERO_DAY":       {
        "actions": ["Virtual Patch Applied", "Honeypot Triggered", "Threat Hunt Initiated"],
        "base_success": 0.60,
    },
}

SEVERITY_PENALTY = {"LOW": 0.0, "MEDIUM": -0.03, "HIGH": -0.07, "CRITICAL": -0.15}


@dataclass
class MitigationResult:
    attack_id: str
    round_number: int
    mitigated: bool
    countermeasure: str
    response_time_ms: float    # time taken to apply countermeasure (after detection)
    residual_risk: float       # 0.0 = fully mitigated, 1.0 = not mitigated at all
    partial_breach: bool       # attack partially succeeded even if mitigated
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class MitigationAgent:
    """
    Blue Team Firewall / Incident Response Agent.
    Applies countermeasures to detected attacks; calculates residual risk.
    """

    def __init__(self, response_speed: float = 0.8, seed: Optional[int] = None):
        """
        response_speed: 0.0–1.0. Higher = faster countermeasure deployment.
        """
        self.rng = random.Random(seed)
        self.name = "MitigationAgent"
        self.team = "BLUE"
        self.response_speed = response_speed
        self._fully_defended   = 0   # mitigated=True AND partial_breach=False  → DEFENDED
        self._partially_mitigated = 0  # mitigated=True AND partial_breach=True → PARTIAL_BREACH
        self._total_failed     = 0   # mitigated=False → BREACH

    def respond(self, attack: AttackEvent, detection: DetectionResult) -> MitigationResult:
        """Apply a countermeasure to the given detected attack."""
        matrix = COUNTERMEASURE_MATRIX.get(
            attack.attack_type,
            {"actions": ["Generic Firewall Block"], "base_success": 0.75},
        )

        action = self.rng.choice(matrix["actions"])

        # Success probability: base - severity penalty + confidence boost
        sev_mod = SEVERITY_PENALTY.get(attack.severity, 0.0)
        conf_boost = (detection.confidence - 0.5) * 0.10
        probability = matrix["base_success"] + sev_mod + conf_boost
        probability = max(0.15, min(0.98, probability))

        roll = self.rng.random()
        mitigated = roll < probability

        # Response time: slower for complex / high-severity attacks
        sev_multiplier = {"LOW": 0.8, "MEDIUM": 1.0, "HIGH": 1.4, "CRITICAL": 2.0}
        base_resp = 200 + (1 - self.response_speed) * 400
        resp_time = base_resp * sev_multiplier.get(attack.severity, 1.0)
        resp_jitter = self.rng.uniform(-0.1, 0.15) * resp_time
        resp_time = max(50.0, resp_time + resp_jitter)

        if mitigated:
            residual_risk = round(self.rng.uniform(0.0, 0.20), 3)
            partial_breach = residual_risk > 0.10
            if partial_breach:
                self._partially_mitigated += 1
            else:
                self._fully_defended += 1
        else:
            residual_risk = round(self.rng.uniform(0.65, 1.0), 3)
            partial_breach = True
            self._total_failed += 1

        return MitigationResult(
            attack_id=attack.attack_id,
            round_number=attack.round_number,
            mitigated=mitigated,
            countermeasure=action,
            response_time_ms=round(resp_time, 1),
            residual_risk=residual_risk,
            partial_breach=partial_breach,
        )

    @property
    def stats(self) -> dict:
        total = self._fully_defended + self._partially_mitigated + self._total_failed
        fully_stopped = self._fully_defended
        return {
            "total_responded":      total,
            "outcome_DEFENDED":     self._fully_defended,         # mitigated cleanly → DEFENDED
            "outcome_PARTIAL":      self._partially_mitigated,    # mitigated but residual risk → PARTIAL_BREACH
            "outcome_BREACH":       self._total_failed,           # mitigation failed → BREACH
            "full_defense_rate":    round(fully_stopped / total, 3) if total else 0.0,
            "any_mitigation_rate": round((self._fully_defended + self._partially_mitigated) / total, 3) if total else 0.0,
        }
