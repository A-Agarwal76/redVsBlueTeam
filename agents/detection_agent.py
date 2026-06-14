"""
DetectionAgent — Blue Team IDS (Intrusion Detection System)
Analyses incoming AttackEvents and determines whether the attack was detected.
"""

import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from .attack_agent import AttackEvent


DETECTION_METHODS = [
    "Signature Match",
    "Anomaly Baseline",
    "Heuristic Scan",
    "Deep-Packet Inspection",
    "Behavioral Analysis",
    "Threat-Intel Feed",
]

# Base detection probability per attack type (before stealth/sensitivity modifiers)
BASE_DETECTION = {
    "SQL_INJECTION":  0.85,
    "DDOS":           0.90,
    "PHISHING":       0.70,
    "XSS":            0.80,
    "RCE":            0.75,
    "BRUTE_FORCE":    0.92,
    "MITM":           0.65,
    "ZERO_DAY":       0.50,
}

ALERT_LEVELS = ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]


@dataclass
class DetectionResult:
    attack_id: str
    round_number: int
    detected: bool
    confidence: float           # 0.0–1.0
    latency_ms: float           # simulated detection latency
    alert_level: str            # INFO | LOW | MEDIUM | HIGH | CRITICAL
    method: str                 # detection technique used
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DetectionAgent:
    """
    Blue Team IDS Agent.
    Analyses attack events and probabilistically determines detection.
    Sensitivity parameter acts as an overall multiplier on detection probability.
    """

    def __init__(self, sensitivity: float = 0.75, seed: Optional[int] = None):
        """
        sensitivity: 0.0–1.0. Higher = better detection rate.
        """
        self.rng         = random.Random(seed)
        self.name        = "DetectionAgent"
        self.team        = "BLUE"
        self.sensitivity = sensitivity
        self._total_analyzed = 0
        self._total_detected = 0
        self._total_missed   = 0

    def analyze(self, attack: AttackEvent) -> DetectionResult:
        """Analyse an incoming attack and return a DetectionResult."""
        base = BASE_DETECTION.get(attack.attack_type, 0.70)

        # Stealth reduces detection probability
        stealth_penalty = attack.stealth * 0.35

        # Sensitivity boosts detection
        sens_bonus = (self.sensitivity - 0.5) * 0.25

        prob = base - stealth_penalty + sens_bonus
        prob = max(0.05, min(0.99, prob))

        roll      = self.rng.random()
        detected  = roll < prob
        confidence = min(0.99, prob - self.rng.uniform(-0.08, 0.08)) if detected else max(0.01, prob * 0.3)

        # Detection latency (ms): faster for obvious attacks, slower for stealthy ones
        base_lat = 80 + attack.stealth * 600
        lat_jitter = self.rng.uniform(-0.15, 0.25) * base_lat
        latency_ms = max(20.0, base_lat + lat_jitter)

        # Alert level based on confidence × severity
        sev_idx = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}.get(attack.severity, 1)
        conf_idx = int(confidence * 2)  # 0 or 1
        alert_idx = min(4, sev_idx + conf_idx + (1 if detected else 0))
        alert_level = ALERT_LEVELS[alert_idx]

        method = self.rng.choice(DETECTION_METHODS)

        self._total_analyzed += 1
        if detected:
            self._total_detected += 1
        else:
            self._total_missed += 1

        return DetectionResult(
            attack_id=attack.attack_id,
            round_number=attack.round_number,
            detected=detected,
            confidence=round(confidence, 4),
            latency_ms=round(latency_ms, 2),
            alert_level=alert_level,
            method=method,
        )

    @property
    def stats(self) -> dict:
        total = self._total_analyzed
        return {
            "total_analyzed": total,
            "detected":       self._total_detected,
            "missed":         self._total_missed,
            "detection_rate": round(self._total_detected / total, 3) if total else 0.0,
        }
