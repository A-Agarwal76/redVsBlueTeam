"""
Evaluation Framework for the Red Team vs Blue Team Simulator
============================================================
Provides:
  • 10 reproducible test scenarios (all with fixed seeds)
  • 3 baseline modes: NO_DEFENSE, IDS_ONLY, FULL_SYSTEM
  • 8 quantitative metrics per scenario
  • EvaluationSuite.run_all() → full comparison DataFrame
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Literal

# ──────────────────────────────────────────────────────────────────────────────
# Scenario definitions — 10 scenarios, every one reproducible via fixed seed
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Scenario:
    id:              int
    name:            str
    description:     str
    total_rounds:    int
    ids_sensitivity: float
    firewall_speed:  float
    seed:            int           # ALWAYS fixed — 100% reproducible


SCENARIOS: list[Scenario] = [
    Scenario(1,  "Balanced Default",
             "Standard config — IDS 0.75, FW 0.80. Reference baseline for all comparisons.",
             10, 0.75, 0.80, 42),
    Scenario(2,  "Blind IDS",
             "IDS sensitivity at minimum (0.30) — many attacks evade detection entirely.",
             10, 0.30, 0.80, 101),
    Scenario(3,  "Sharp IDS",
             "IDS sensitivity at 0.95 — near-perfect threat visibility.",
             10, 0.95, 0.80, 102),
    Scenario(4,  "Slow Firewall",
             "Firewall response speed 0.10 — mitigation success is very low.",
             10, 0.75, 0.10, 103),
    Scenario(5,  "Fast Firewall",
             "Firewall response speed 0.99 — nearly all detected threats mitigated.",
             10, 0.75, 0.99, 104),
    Scenario(6,  "Maximum Defense",
             "Both IDS (0.95) and FW (0.99) at peak — best possible configuration.",
             10, 0.95, 0.99, 105),
    Scenario(7,  "Minimal Defense",
             "Both IDS (0.30) and FW (0.10) at minimum — near worst case.",
             10, 0.30, 0.10, 106),
    Scenario(8,  "Extended Campaign",
             "20-round simulation to observe metric trends over a longer campaign.",
             20, 0.75, 0.80, 107),
    Scenario(9,  "Quick Skirmish",
             "5-round high-pressure sprint. Variance is high; fewer correction chances.",
             5,  0.75, 0.80, 108),
    Scenario(10, "Contested Midpoint",
             "Evenly matched IDS and FW at 0.50/0.50 — neither side dominates.",
             10, 0.50, 0.50, 109),
]

# ──────────────────────────────────────────────────────────────────────────────
# Baseline modes
# ──────────────────────────────────────────────────────────────────────────────

BaselineMode = Literal["NO_DEFENSE", "IDS_ONLY", "FULL_SYSTEM"]

BASELINE_LABELS = {
    "NO_DEFENSE":  "🔴 No Defense (all attacks succeed)",
    "IDS_ONLY":    "🟡 IDS Only (no firewall — all detected = BREACH)",
    "FULL_SYSTEM": "🔵 Full System (IDS + Firewall)",
}

# ──────────────────────────────────────────────────────────────────────────────
# Metric definitions (8 quantitative metrics)
# ──────────────────────────────────────────────────────────────────────────────

METRIC_DEFS = [
    # (key, label, unit, higher_is_better)
    ("detection_rate",        "Detection Rate",          "%",   True),
    ("mitigation_rate",       "Mitigation Rate",         "%",   True),
    ("defense_rate",          "Full Defense Rate",       "%",   True),
    ("breach_rate",           "Breach Rate",             "%",   False),
    ("avg_latency_ms",        "Avg Detection Latency",   "ms",  False),
    ("blue_score",            "Blue Team Score",         "pts", True),
    ("red_score",             "Red Team Score",          "pts", False),
    ("defense_efficiency",    "Defense Efficiency",      "%",   True),
]

# ──────────────────────────────────────────────────────────────────────────────
# Attack library (duplicated here so evaluator is self-contained, no dep on app)
# ──────────────────────────────────────────────────────────────────────────────

_ATTACK_TYPES = [
    ("SQL_INJECTION", "HIGH",     5, 0.55, 0.85),
    ("DDOS",          "CRITICAL", 8, 0.05, 0.90),
    ("PHISHING",      "MEDIUM",   3, 0.80, 0.70),
    ("XSS",           "MEDIUM",   3, 0.65, 0.80),
    ("RCE",           "CRITICAL", 8, 0.70, 0.75),
    ("BRUTE_FORCE",   "MEDIUM",   3, 0.35, 0.92),
    ("MITM",          "HIGH",     5, 0.75, 0.65),
    ("ZERO_DAY",      "CRITICAL", 8, 0.92, 0.50),
]
# (type, severity, breach_value, base_stealth, base_detection_prob)

_SEV_PENALTY = {"LOW": 0.0, "MEDIUM": -0.03, "HIGH": -0.07, "CRITICAL": -0.15}
_MITIG_BASE  = {  # base mitigation success per attack type
    "SQL_INJECTION": 0.92, "DDOS": 0.85, "PHISHING": 0.78,
    "XSS": 0.90,  "RCE": 0.75, "BRUTE_FORCE": 0.95,
    "MITM": 0.80, "ZERO_DAY": 0.60,
}


# ──────────────────────────────────────────────────────────────────────────────
# Simulation kernel
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RoundMetrics:
    """Raw per-round numbers used to aggregate scenario metrics."""
    breach_value:  int
    detected:      bool
    latency_ms:    float
    mitigated:     bool
    partial:       bool
    outcome:       str
    red_pts:       float
    blue_pts:      float


def _simulate_round(
    rng: random.Random,
    ids_sensitivity: float,
    firewall_speed: float,
    mode: BaselineMode,
    stealth_bonus: float,
) -> RoundMetrics:
    """Run one simulation round for a given baseline mode."""
    # Pick random attack
    (atype, severity, breach_value, base_stealth, base_det) = rng.choice(_ATTACK_TYPES)
    stealth = min(base_stealth + stealth_bonus, 0.97)

    # ── Detection ────────────────────────────────────────────────────────────
    if mode == "NO_DEFENSE":
        detected   = False
        latency_ms = 0.0
    else:
        det_prob   = max(0.05, min(0.99, base_det - stealth * 0.35 + (ids_sensitivity - 0.5) * 0.25))
        detected   = rng.random() < det_prob
        conf       = min(0.99, det_prob + rng.uniform(-0.08, 0.08)) if detected else 0.0
        latency_ms = max(20.0, 80 + stealth * 600 + rng.uniform(-0.15, 0.25) * (80 + stealth * 600))

    # ── Mitigation ───────────────────────────────────────────────────────────
    mitigated = False
    partial   = False
    residual  = 0.0

    if detected and mode == "FULL_SYSTEM":
        sev_mod   = _SEV_PENALTY.get(severity, 0.0)
        conf_mod  = (min(0.99, det_prob + rng.uniform(-0.08, 0.08)) - 0.5) * 0.10
        mit_prob  = max(0.15, min(0.98, _MITIG_BASE[atype] + sev_mod + conf_mod
                                   + (firewall_speed - 0.5) * 0.15))
        mitigated = rng.random() < mit_prob
        if mitigated:
            residual  = round(rng.uniform(0.0, 0.20), 3)
            partial   = residual > 0.10
        else:
            residual  = round(rng.uniform(0.65, 1.0), 3)
            partial   = True
    elif detected and mode == "IDS_ONLY":
        mitigated = False
        partial   = True
        residual  = round(rng.uniform(0.65, 1.0), 3)

    # ── Outcome ──────────────────────────────────────────────────────────────
    if not detected:
        outcome = "MISSED"
    elif mitigated and not partial:
        outcome = "DEFENDED"
    elif mitigated and partial:
        outcome = "PARTIAL_BREACH"
    else:
        outcome = "BREACH"

    # ── Scoring ──────────────────────────────────────────────────────────────
    bv = breach_value
    if outcome == "DEFENDED":
        red_pts, blue_pts = 0.0, float(bv)
    elif outcome == "PARTIAL_BREACH":
        red_pts  = round(bv * residual, 2)
        blue_pts = round(bv * (1.0 - residual), 2)
    elif outcome == "MISSED":
        red_pts  = round(bv * 1.5, 2)
        blue_pts = 0.0
    else:  # BREACH
        red_pts  = float(bv)
        blue_pts = round(bv * 0.1, 2)

    return RoundMetrics(
        breach_value=bv, detected=detected, latency_ms=latency_ms,
        mitigated=mitigated, partial=partial, outcome=outcome,
        red_pts=red_pts, blue_pts=blue_pts,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Scenario runner
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ScenarioResult:
    scenario:          Scenario
    mode:              BaselineMode
    rounds:            list[RoundMetrics] = field(default_factory=list)

    # Aggregate metrics (computed once via compute())
    detection_rate:    float = 0.0
    mitigation_rate:   float = 0.0
    defense_rate:      float = 0.0
    breach_rate:       float = 0.0
    avg_latency_ms:    float = 0.0
    blue_score:        float = 0.0
    red_score:         float = 0.0
    defense_efficiency:float = 0.0

    def compute(self) -> "ScenarioResult":
        n = len(self.rounds)
        if n == 0:
            return self
        detected  = [r for r in self.rounds if r.detected]
        mitigated = [r for r in self.rounds if r.mitigated and not r.partial]

        self.detection_rate    = round(len(detected) / n * 100, 1)
        self.mitigation_rate   = round(len(mitigated) / len(detected) * 100, 1) if detected else 0.0
        self.defense_rate      = round(sum(1 for r in self.rounds if r.outcome == "DEFENDED") / n * 100, 1)
        self.breach_rate       = round(sum(1 for r in self.rounds if r.outcome in
                                          ("BREACH", "MISSED", "PARTIAL_BREACH")) / n * 100, 1)
        lat = [r.latency_ms for r in self.rounds if r.detected and r.latency_ms > 0]
        self.avg_latency_ms    = round(sum(lat) / len(lat), 1) if lat else 0.0
        self.red_score         = round(sum(r.red_pts  for r in self.rounds), 2)
        self.blue_score        = round(sum(r.blue_pts for r in self.rounds), 2)
        total_score = self.red_score + self.blue_score
        self.defense_efficiency = round(self.blue_score / total_score * 100, 1) if total_score else 0.0
        return self

    def metrics_dict(self) -> dict:
        return {
            "detection_rate":     self.detection_rate,
            "mitigation_rate":    self.mitigation_rate,
            "defense_rate":       self.defense_rate,
            "breach_rate":        self.breach_rate,
            "avg_latency_ms":     self.avg_latency_ms,
            "blue_score":         self.blue_score,
            "red_score":          self.red_score,
            "defense_efficiency": self.defense_efficiency,
        }


def run_scenario(scenario: Scenario, mode: BaselineMode) -> ScenarioResult:
    """Run a single scenario in the given mode. Fully deterministic — fixed seed."""
    rng    = random.Random(scenario.seed)
    result = ScenarioResult(scenario=scenario, mode=mode)
    stealth_bonus = 0.0

    for _ in range(scenario.total_rounds):
        rm = _simulate_round(rng, scenario.ids_sensitivity, scenario.firewall_speed,
                             mode, stealth_bonus)
        result.rounds.append(rm)
        # Adaptive stealth (mirrors AttackAgent behaviour)
        if rm.detected:
            stealth_bonus = min(stealth_bonus + 0.03, 0.20)

    return result.compute()


# ──────────────────────────────────────────────────────────────────────────────
# EvaluationSuite
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class EvaluationSuite:
    """
    Run all 10 scenarios across all 3 baseline modes.
    Results are 100% reproducible — all seeds are fixed.
    """
    scenarios: list[Scenario] = field(default_factory=lambda: list(SCENARIOS))
    modes: list[BaselineMode] = field(default_factory=lambda: ["NO_DEFENSE", "IDS_ONLY", "FULL_SYSTEM"])

    results: list[ScenarioResult] = field(default_factory=list)

    def run_all(self) -> "EvaluationSuite":
        """Run every scenario × mode combination."""
        self.results = []
        for s in self.scenarios:
            for m in self.modes:
                self.results.append(run_scenario(s, m))
        return self

    def get_results_for_mode(self, mode: BaselineMode) -> list[ScenarioResult]:
        return [r for r in self.results if r.mode == mode]

    def get_results_for_scenario(self, scenario_id: int) -> list[ScenarioResult]:
        return [r for r in self.results if r.scenario.id == scenario_id]

    def improvement_over_baseline(
        self,
        scenario_id: int,
        metric: str = "defense_efficiency",
        baseline: BaselineMode = "NO_DEFENSE",
    ) -> dict:
        """
        For scenario_id, compute absolute and % improvement of FULL_SYSTEM
        over the given baseline on a specified metric.
        """
        res = self.get_results_for_scenario(scenario_id)
        base_r = next((r for r in res if r.mode == baseline), None)
        full_r = next((r for r in res if r.mode == "FULL_SYSTEM"), None)
        if not base_r or not full_r:
            return {}
        base_val = getattr(base_r, metric, 0.0)
        full_val = getattr(full_r, metric, 0.0)
        delta    = round(full_val - base_val, 2)
        pct      = round(delta / base_val * 100, 1) if base_val else None
        return {
            "scenario_id":   scenario_id,
            "metric":        metric,
            "baseline_mode": baseline,
            "baseline_val":  base_val,
            "full_system":   full_val,
            "delta":         delta,
            "pct_improvement": pct,
        }

    def summary_table(self) -> list[dict]:
        """Flat list of dicts — one row per (scenario, mode)."""
        rows = []
        for r in self.results:
            rows.append({
                "Scenario #":          r.scenario.id,
                "Scenario":            r.scenario.name,
                "Mode":                r.mode,
                "Rounds":              r.scenario.total_rounds,
                "IDS Sens":            r.scenario.ids_sensitivity,
                "FW Speed":            r.scenario.firewall_speed,
                "Seed":                r.scenario.seed,
                **r.metrics_dict(),
            })
        return rows
