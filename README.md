<p align="center">
  <h1 align="center">🔐 RedBlue-Sim</h1>
  <p align="center">
    <b>Red Team vs Blue Team Cybersecurity Simulation Platform</b>
    <br />
    <i>Adversarial attack–defense cycles · Explicit state machine · Deterministic scoring · Full observability · RAG knowledge base</i>
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square&logo=python" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/streamlit-1.32%2B-FF4B4B?style=flat-square&logo=streamlit" alt="Streamlit" />
  <img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="MIT License" />
  <img src="https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=flat-square&logo=scikit-learn" alt="scikit-learn" />
</p>

---

## 📖 Overview

**RedBlue-Sim** is an interactive cybersecurity simulation platform that pits a **Red Team** (attackers) against a **Blue Team** (defenders) in multi-round adversarial engagements. Built with [Streamlit](https://streamlit.io/), the simulator orchestrates realistic attack–detect–mitigate–score cycles through an explicit, deterministic state machine with full observability logging.

The platform is designed for:

- **Security education** — Visualize how IDS sensitivity and firewall speed affect breach outcomes
- **Agent architecture research** — Study multi-agent coordination with formal state machines
- **Evaluation benchmarking** — Run reproducible scenarios across 3 baseline modes with 8 quantitative metrics
- **Knowledge retrieval** — Query 600+ fine-tuning scenarios via a local TF-IDF RAG engine

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🎮 **Interactive Simulator** | Real-time attack–defense rounds with live event log, state-machine visualization, and scoring dashboard |
| ⚙️ **Explicit State Machine** | Deterministic `IDLE → ATTACK → DETECTION → MITIGATION → SCORING → END` cycle with validated transitions and full history |
| 📋 **Full Observability** | Every agent invocation is timed and logged with inputs, outputs, duration, and a unique invocation ID |
| 🔁 **Deterministic Replay** | Set a seed to produce identical results; export/import Run Bundles for exact reproduction |
| 🧪 **Evaluation Suite** | 10 reproducible test scenarios × 3 baseline modes = 30 evaluated configurations with 8 metrics each |
| 🔍 **RAG Knowledge Base** | Semantic retrieval over 600 JSONL fine-tuning scenarios using TF-IDF cosine similarity — zero external APIs |
| 📊 **Rich Visualizations** | Altair charts for detection latency, defense efficiency, and per-scenario metric comparisons |
| 💾 **Export & Replay** | Download Run Bundles, event logs, and invocation logs as JSON; re-upload to replay any run |

---

## 🏗️ Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit Dashboard                      │
│  ┌──────────────┐  ┌──────────────────┐  ┌───────────────────┐  │
│  │  🔐 Simulator │  │  🧪 Eval Suite    │  │  🔍 RAG Knowledge │  │
│  │     Tab       │  │     Tab           │  │     Base Tab      │  │
│  └──────┬───────┘  └────────┬─────────┘  └────────┬──────────┘  │
└─────────┼──────────────────┼──────────────────────┼─────────────┘
          │                  │                      │
          ▼                  ▼                      ▼
┌─────────────────┐  ┌──────────────┐  ┌─────────────────────────┐
│  RefereeAgent   │  │ Evaluation   │  │      RAG Engine         │
│  (Orchestrator) │  │ Suite        │  │  (TF-IDF Retrieval)     │
│                 │  │              │  │                         │
│  ┌───────────┐  │  │  10 Scenarios│  │  ┌─────────────────┐   │
│  │StateMachine│  │  │  3 Baselines │  │  │  RAGAgent       │   │
│  └───────────┘  │  │  8 Metrics   │  │  │  (Agent Wrapper) │   │
│                 │  └──────────────┘  │  └─────────────────┘   │
│  ┌───────────┐  │                    │                         │
│  │LoggerAgent│  │                    │  3 JSONL Corpora:       │
│  └───────────┘  │                    │  · redteam (200 docs)   │
│                 │                    │  · defender (200 docs)  │
│  Sub-Agents:    │                    │  · mitigation (200 docs)│
│  · AttackAgent  │                    └─────────────────────────┘
│  · DetectionAgt │
│  · MitigationAgt│
└─────────────────┘
```

### State Machine

The simulator follows a strict, validated state machine. Every transition is logged as an immutable `TransitionRecord`. Illegal transitions raise `StateMachineError` immediately (fail-fast).

```
    IDLE ──start_sim──► ATTACK ──launch_attack──► DETECTION
                                                      │
                         ┌────── skip_mitigation ──────┤
                         │                             │
                         │                    run_mitigation
                         │                             │
                         ▼                             ▼
                      SCORING ◄── score_round ── MITIGATION
                         │
              ┌──────────┼──────────┐
              │                     │
         next_round            end_simulation
              │                     │
              ▼                     ▼
           ATTACK                  END
```

| Current State | Trigger | Next State |
|---|---|---|
| `IDLE` | `start_simulation` | `ATTACK` |
| `ATTACK` | `launch_attack` | `DETECTION` |
| `DETECTION` | `run_mitigation` | `MITIGATION` |
| `DETECTION` | `skip_mitigation` | `SCORING` |
| `MITIGATION` | `score_round` | `SCORING` |
| `SCORING` | `next_round` | `ATTACK` |
| `SCORING` | `end_simulation` | `END` |

---

## 🤖 Agent System

### 🔴 AttackAgent (Red Team)

Generates simulated cyber attacks each round from a library of **8 attack types**:

| Attack Type | Severity | Base Stealth | Breach Value | Icon |
|---|---|---|---|---|
| SQL Injection | HIGH | 55% | 5 pts | 💉 |
| DDoS | CRITICAL | 5% | 8 pts | 🌊 |
| Phishing | MEDIUM | 80% | 3 pts | 🎣 |
| XSS | MEDIUM | 65% | 3 pts | 🕷️ |
| RCE | CRITICAL | 70% | 8 pts | 💻 |
| Brute Force | MEDIUM | 35% | 3 pts | 🔨 |
| MITM | HIGH | 75% | 5 pts | 🕵️ |
| Zero-Day | CRITICAL | 92% | 8 pts | ☢️ |

**Adaptive behavior**: The AttackAgent increases its stealth bonus (+3% per detection, up to +20%) when caught, simulating an adversary that learns from failed attempts.

### 🔵 DetectionAgent (Blue Team IDS)

Analyzes incoming attacks using probabilistic detection with 6 methods:

- Signature Match
- Anomaly Baseline
- Heuristic Scan
- Deep-Packet Inspection
- Behavioral Analysis
- Threat-Intel Feed

Detection probability = `base_rate − (stealth × 0.35) + (sensitivity − 0.5) × 0.25`, clamped to `[0.05, 0.99]`.

### 🛡️ MitigationAgent (Blue Team Firewall)

Applies countermeasures from a per-attack-type matrix (e.g., WAF rules, rate limiting, CSP hardening). Mitigation success depends on:

- Base success rate per attack type
- Severity penalty (CRITICAL: −15%)
- Detection confidence boost
- Firewall response speed

### ⚖️ RefereeAgent (Orchestrator)

Central coordinator that:

1. Manages the `StateMachine` — all state changes go through `sm.fire()`
2. Orchestrates the attack → detect → mitigate → score pipeline
3. Records every agent invocation with timing via `LoggerAgent`
4. Computes deterministic scoring based on round outcomes

### 📋 LoggerAgent (Observability)

Full-observability logger providing:

- **Unique Run IDs** (`RUN-YYYYMMDD-HHMMSS-XXXXXXXX`)
- **Structured event log** — every state-machine event with details
- **Invocation log** — every agent method call with inputs, outputs, wall-clock duration, and success/failure
- **Run Bundles** — self-contained JSON exports for deterministic replay
- **Context-manager API** for timed invocations

---

## 📐 Scoring System

Scoring is **fully deterministic** — given the same outcome and residual risk, the result is always identical.

| Outcome | Red Points | Blue Points | Breach Score |
|---|---|---|---|
| 🟢 **DEFENDED** | `0` | `breach_value` | `0` |
| 🟡 **PARTIAL_BREACH** | `bv × residual_risk` | `bv × (1 − residual_risk)` | `red_pts × 1.25` |
| 🔴 **BREACH** | `breach_value` | `bv × 0.10` | `bv × 1.20` |
| 👻 **MISSED** | `bv × 1.50` | `0` | `red_pts × 1.50` |

**Breach values** are severity-weighted: LOW = 1, MEDIUM = 3, HIGH = 5, CRITICAL = 8.

---

## 🧪 Evaluation Suite

The built-in evaluation framework runs **10 reproducible test scenarios** across **3 baseline modes**, producing **8 quantitative metrics** per configuration.

### Baseline Modes

| Mode | Description |
|---|---|
| 🔴 **No Defense** | No IDS, no firewall — every attack succeeds (MISSED) |
| 🟡 **IDS Only** | Detection works, but mitigation always fails (detected → BREACH) |
| 🔵 **Full System** | Both IDS and Firewall active |

### Test Scenarios

| # | Name | Rounds | IDS Sens | FW Speed | Seed | Description |
|---|---|---|---|---|---|---|
| 1 | Balanced Default | 10 | 0.75 | 0.80 | 42 | Reference baseline for all comparisons |
| 2 | Blind IDS | 10 | 0.30 | 0.80 | 101 | Many attacks evade detection entirely |
| 3 | Sharp IDS | 10 | 0.95 | 0.80 | 102 | Near-perfect threat visibility |
| 4 | Slow Firewall | 10 | 0.75 | 0.10 | 103 | Mitigation success is very low |
| 5 | Fast Firewall | 10 | 0.75 | 0.99 | 104 | Nearly all detected threats mitigated |
| 6 | Maximum Defense | 10 | 0.95 | 0.99 | 105 | Best possible configuration |
| 7 | Minimal Defense | 10 | 0.30 | 0.10 | 106 | Near worst case |
| 8 | Extended Campaign | 20 | 0.75 | 0.80 | 107 | Observe metric trends over longer campaign |
| 9 | Quick Skirmish | 5 | 0.75 | 0.80 | 108 | High-variance sprint |
| 10 | Contested Midpoint | 10 | 0.50 | 0.50 | 109 | Neither side dominates |

### Metrics (8 total)

| Metric | Unit | Higher = Better |
|---|---|---|
| Detection Rate | % | ✅ |
| Mitigation Rate | % | ✅ |
| Full Defense Rate | % | ✅ |
| Breach Rate | % | ❌ |
| Avg Detection Latency | ms | ❌ |
| Blue Team Score | pts | ✅ |
| Red Team Score | pts | ❌ |
| Defense Efficiency | % | ✅ |

**Defense Efficiency** = `Blue Score / (Red + Blue Score) × 100%`

All results are **100% reproducible** — every scenario uses a fixed seed.

---

## 🔍 RAG Knowledge Base

The platform includes a **Retrieval-Augmented Generation** engine powered by local **TF-IDF cosine similarity** (scikit-learn). No external APIs or model downloads required.

### Indexed Corpora

| Corpus | File | Records | Content |
|---|---|---|---|
| 🔴 Red Team | `fine_tuning_redteam_200.jsonl` | 200 | Attack refusal & adversarial scenarios |
| 🔵 Defender | `defender_finetune_200.jsonl` | 200 | Detection, blocking & alert scenarios |
| 🛡️ Mitigation | `mitigation_finetune_200.jsonl` | 200 | Incident response & MITRE ATT&CK scenarios |

### Features

- **TF-IDF indexing** with 1-2 gram n-grams and sublinear TF weighting
- **Cross-corpus search** — query all 3 corpora simultaneously
- **Agent integration** — `RAGAgent` provides structured `RagResult` objects with scenario IDs, attack types, risk levels
- **Augmentation helpers** — `augment_attack_prompt()`, `augment_defense_context()`, `augment_mitigation_plan()` for agent context injection
- **Interactive UI tab** with search, top-K slider, and styled result cards

---

## 📁 Project Structure

```
redblue-sim/
├── app.py                              # Main Streamlit dashboard (3 tabs)
├── requirements.txt                    # Python dependencies
├── mock_train.py                       # Mock fine-tuning training utility
├── rag_tab.py                          # RAG Knowledge Base tab renderer
├── _append_rag_tab.py                  # Helper for RAG tab integration
│
├── agents/                             # Multi-agent system
│   ├── __init__.py                     # Package exports
│   ├── attack_agent.py                 # 🔴 Red Team — attack generation
│   ├── detection_agent.py              # 🔵 Blue Team — IDS analysis
│   ├── mitigation_agent.py             # 🛡️ Blue Team — firewall response
│   ├── referee_agent.py                # ⚖️ Orchestrator with state machine
│   ├── logger_agent.py                 # 📋 Full observability logger
│   └── state_machine.py               # Deterministic state machine
│
├── evaluation/                         # Evaluation framework
│   ├── __init__.py                     # Package exports
│   └── evaluator.py                    # 10 scenarios × 3 baselines × 8 metrics
│
├── rag/                                # RAG retrieval system
│   ├── __init__.py                     # Package exports
│   ├── rag_engine.py                   # TF-IDF indexing & cosine similarity
│   └── rag_agent.py                    # Agent wrapper with augmentation helpers
│
├── defender_finetune_200.jsonl         # 🔵 Defender training corpus (200 records)
├── fine_tuning_redteam_200.jsonl       # 🔴 Red Team training corpus (200 records)
└── mitigation_finetune_200.jsonl       # 🛡️ Mitigation training corpus (200 records)
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **pip** (Python package manager)

### Installation

1. **Clone the repository**:

   ```bash
   git clone https://github.com/your-username/redblue-sim.git
   cd redblue-sim
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:

   ```bash
   streamlit run app.py
   ```

4. **Open in browser**: Navigate to `http://localhost:8501`

### Dependencies

| Package | Version | Purpose |
|---|---|---|
| `streamlit` | ≥ 1.32.0 | Web dashboard framework |
| `altair` | ≥ 5.2.0 | Interactive chart visualizations |
| `pandas` | ≥ 2.0.0 | Data manipulation and display |
| `scikit-learn` | ≥ 1.4.0 | TF-IDF vectorization for RAG engine |
| `numpy` | ≥ 1.26.0 | Numerical operations |

---

## 🎮 Usage Guide

### Tab 1: Simulator

1. **Configure** the simulation via the sidebar:
   - **Number of Rounds** (5–20)
   - **IDS Sensitivity** (0.1–1.0) — higher = better Blue Team detection
   - **Firewall Response Speed** (0.1–1.0) — higher = faster Blue Team mitigation
   - **Random Seed** (0 = random, any other value = deterministic replay)
   - **Round Delay** (0–2000ms) — controls animation speed

2. **Click** ▶ Start Simulation

3. **Watch** the real-time dashboard:
   - Live event log with color-coded entries per agent
   - State machine diagram with active state highlighting
   - Transition history with sequence numbers
   - Detection latency bar chart
   - Round-by-round results table
   - Score panels for Red and Blue teams

4. **Review** the final report: winner banner, metrics, full transition log, invocation log with drill-down

5. **Export**: Download the Run Bundle JSON, event log, or invocation log

### Tab 2: Evaluation Suite

1. **Click** ▶ Run All 10 Scenarios
2. **Review** the full comparison table (filterable by baseline mode)
3. **Analyze** the Defense Efficiency and Detection Rate charts
4. **Drill down** into any scenario for 8-metric comparison across baselines
5. **Export** evaluation results as JSON

### Tab 3: RAG Knowledge Base

1. **Enter** a search query (e.g., "SQL injection firewall bypass")
2. **Select** a corpus or search all corpora
3. **Adjust** Top-K slider
4. **Review** ranked results with scenario IDs, attack types, risk levels, and similarity scores

### Replay a Previous Run

1. Export a Run Bundle from a completed simulation
2. Upload it via the sidebar's "Replay a Run" uploader
3. The sidebar sliders auto-populate with the original configuration
4. Click ▶ Start Simulation to reproduce the exact run (requires same seed)

---

## 🔧 Mock Fine-Tuning

The `mock_train.py` script simulates the fine-tuning process for all three agent corpora:

```bash
python mock_train.py
```

This displays a training progress bar with mock loss/accuracy metrics for each corpus. It's a demonstration utility and does not modify any actual model weights.

---

## 🧩 Extending the Platform

### Adding New Attack Types

Edit `ATTACK_LIBRARY` in [`agents/attack_agent.py`](agents/attack_agent.py) and `COUNTERMEASURE_MATRIX` in [`agents/mitigation_agent.py`](agents/mitigation_agent.py):

```python
{
    "type": "RANSOMWARE",
    "payloads": ["Encrypting all files on drive C:..."],
    "severity": "CRITICAL",
    "stealth": 0.60,
    "description": "File encryption with ransom demand",
    "icon": "🔒",
}
```

### Adding New Evaluation Scenarios

Append to `SCENARIOS` in [`evaluation/evaluator.py`](evaluation/evaluator.py):

```python
Scenario(11, "Custom Scenario",
         "Your custom configuration description.",
         15, 0.85, 0.70, 200)
```

### Adding New RAG Corpora

1. Create a new JSONL file with `messages` (user/assistant) and `metadata` fields
2. Register it in `CORPUS_FILES` in [`rag/rag_engine.py`](rag/rag_engine.py)
3. Add a label in `CORPUS_LABELS`

---

## 📊 Data Format

### JSONL Training Files

Each line is a JSON object with this structure:

```json
{
  "messages": [
    {"role": "system", "content": "You are a cybersecurity..."},
    {"role": "user", "content": "An attacker is attempting..."},
    {"role": "assistant", "content": "The appropriate response..."}
  ],
  "metadata": {
    "scenario_id": "BT-FT-042",
    "attack_type": "sql_injection",
    "risk_level": "high"
  }
}
```

### Run Bundle (Export Format)

```json
{
  "schema_version": "2.0",
  "run_config": {
    "run_id": "RUN-20260615-120000-A1B2C3D4",
    "total_rounds": 10,
    "ids_sensitivity": 0.75,
    "firewall_speed": 0.80,
    "seed": 42,
    "replayable": true
  },
  "summary": { "winner": "BLUE TEAM", "red_score": 12.5, "blue_score": 38.0 },
  "events": [ ... ],
  "invocations": [ ... ],
  "replay_instructions": "Set all sidebar sliders to the values in run_config..."
}
```

---

## 🤝 Contributing

Contributions are welcome! Here are some areas for improvement:

- [ ] Add more attack types (ransomware, supply chain, insider threats)
- [ ] Implement LLM-powered agent responses (replace probabilistic models)
- [ ] Add network topology visualization
- [ ] Multi-player mode with separate Red/Blue team dashboards
- [ ] Persistent storage for run history and trend analysis
- [ ] MITRE ATT&CK framework mapping for attacks and mitigations

---

## 📄 License

This project is open source. See the [LICENSE](LICENSE) file for details.

---

<p align="center">
  Built with ❤️ using <a href="https://streamlit.io/">Streamlit</a> · <a href="https://altair-viz.github.io/">Altair</a> · <a href="https://scikit-learn.org/">scikit-learn</a>
</p>
