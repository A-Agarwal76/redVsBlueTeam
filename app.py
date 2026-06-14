"""
Red Team vs Blue Team Security Simulator
Main Streamlit Dashboard — with full Observability:
  · Run ID        · Per-invocation log (agent, method, inputs, outputs, duration)
  · State Machine · Replay Run (upload a run bundle to re-run with same config)
"""

import json
import time
import pandas as pd
import streamlit as st
import altair as alt
from datetime import datetime, timezone

from agents import RefereeAgent
from agents.state_machine import SimState, Trigger
from agents.logger_agent import RunConfig, LoggerAgent
from evaluation import (
    EvaluationSuite, SCENARIOS, METRIC_DEFS, BASELINE_LABELS,
)
from rag.rag_engine import CORPUS_LABELS
from rag_tab import render_rag_tab

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="RedTeam vs BlueTeam Simulator",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🔐 Red Team vs Blue Team Simulator")

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg,#0a0e1a 0%,#0d1321 50%,#111827 100%); color:#e2e8f0; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#0f1629 0%,#111827 100%) !important; border-right:1px solid #1e293b; }
[data-testid="metric-container"] { background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); border-radius:12px; padding:16px; }

.sim-title { font-size:2.4rem; font-weight:700;
  background:linear-gradient(135deg,#ef4444 0%,#f97316 30%,#60a5fa 70%,#3b82f6 100%);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text;
  text-align:center; margin-bottom:0; letter-spacing:-0.5px; }
.sim-subtitle { text-align:center; color:#64748b; font-size:0.95rem; margin-top:4px; margin-bottom:14px; }

/* Run ID badge */
.run-id-badge { display:inline-flex; align-items:center; gap:8px;
  background:rgba(59,130,246,0.10); border:1px solid rgba(59,130,246,0.3);
  border-radius:8px; padding:6px 14px; font-family:'JetBrains Mono',monospace;
  font-size:0.82rem; color:#60a5fa; margin:4px auto 18px auto; }
.run-id-label { color:#475569; font-size:0.72rem; }
.replay-badge { background:rgba(16,185,129,0.12); border-color:rgba(16,185,129,0.4); color:#34d399; }

/* State machine panel */
.sm-panel { background:rgba(15,22,41,0.85); border:1px solid #1e293b; border-radius:16px; padding:18px 22px; }
.sm-state-current { border-radius:12px; padding:12px 20px; text-align:center; margin-bottom:14px; }
.sm-state-label { font-family:'JetBrains Mono',monospace; font-size:1.3rem; font-weight:700; letter-spacing:1px; }
.sm-state-sub { font-size:0.75rem; color:#64748b; margin-top:4px; }

/* State colours */
.state-IDLE       { color:#94a3b8; border:1px solid #334155; background:rgba(100,116,139,0.12); }
.state-ATTACK     { color:#f87171; border:1px solid #ef4444; background:rgba(239,68,68,0.12); }
.state-DETECTION  { color:#60a5fa; border:1px solid #3b82f6; background:rgba(59,130,246,0.12); }
.state-MITIGATION { color:#fbbf24; border:1px solid #f59e0b; background:rgba(245,158,11,0.12); }
.state-SCORING    { color:#c084fc; border:1px solid #a855f7; background:rgba(168,85,247,0.12); }
.state-END        { color:#34d399; border:1px solid #10b981; background:rgba(16,185,129,0.12); }

/* Transition history rows */
.th-row { display:flex; align-items:center; gap:8px; padding:5px 0; font-size:0.77rem;
          font-family:'JetBrains Mono',monospace; border-bottom:1px solid #1e293b; }
.th-seq   { color:#475569; width:28px; }
.th-rnd   { color:#64748b; width:32px; }
.th-arrow { color:#334155; }
.th-trigger { color:#94a3b8; flex:1; font-size:0.72rem; }
.th-reason  { color:#475569; font-size:0.68rem; flex:2; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }

/* Log entries */
.log-entry { padding:7px 14px; margin:3px 0; border-radius:7px;
             font-family:'JetBrains Mono',monospace; font-size:0.78rem;
             border-left:3px solid; line-height:1.5; }
.log-attack     { background:rgba(239,68,68,0.08);  border-color:#ef4444; color:#fca5a5; }
.log-detection  { background:rgba(59,130,246,0.08); border-color:#3b82f6; color:#93c5fd; }
.log-mitigation { background:rgba(245,158,11,0.08); border-color:#f59e0b; color:#fcd34d; }
.log-scoring    { background:rgba(168,85,247,0.08); border-color:#a855f7; color:#d8b4fe; }
.log-system     { background:rgba(100,116,139,0.08);border-color:#64748b; color:#94a3b8; }
.log-sm         { background:rgba(16,185,129,0.06); border-color:#10b981; color:#6ee7b7; }

/* Score panels */
.score-panel { border-radius:16px; padding:18px 22px; text-align:center; }
.score-red   { background:linear-gradient(135deg,rgba(239,68,68,0.18),rgba(185,28,28,0.10)); border:1px solid rgba(239,68,68,0.3); }
.score-blue  { background:linear-gradient(135deg,rgba(59,130,246,0.18),rgba(29,78,216,0.10)); border:1px solid rgba(59,130,246,0.3); }
.score-value { font-size:2.8rem; font-weight:700; letter-spacing:-1px; }
.score-label { font-size:0.82rem; letter-spacing:2px; font-weight:600; opacity:0.7; }

/* Winner */
.winner-banner { border-radius:16px; padding:22px; text-align:center; font-size:1.6rem; font-weight:700; }
.winner-red  { background:linear-gradient(135deg,rgba(239,68,68,0.25),rgba(185,28,28,0.15)); border:1px solid rgba(239,68,68,0.5); color:#f87171; }
.winner-blue { background:linear-gradient(135deg,rgba(59,130,246,0.25),rgba(29,78,216,0.15)); border:1px solid rgba(59,130,246,0.5); color:#60a5fa; }

/* Invocation log table header colours */
.inv-agent-attack     { color:#f87171; }
.inv-agent-detection  { color:#60a5fa; }
.inv-agent-mitigation { color:#fbbf24; }
.inv-agent-referee    { color:#c084fc; }
.inv-agent-sm         { color:#34d399; }

/* Agent cards */
.agent-card { border-radius:12px; padding:12px 16px; margin-bottom:7px; border:1px solid rgba(255,255,255,0.06); }
.agent-red   { background:linear-gradient(135deg,rgba(239,68,68,0.12),rgba(220,38,38,0.06)); }
.agent-blue  { background:linear-gradient(135deg,rgba(59,130,246,0.12),rgba(37,99,235,0.06)); }
.agent-gold  { background:linear-gradient(135deg,rgba(168,85,247,0.12),rgba(139,92,246,0.06)); }
.agent-green { background:linear-gradient(135deg,rgba(16,185,129,0.12),rgba(5,150,105,0.06)); }

.section-header { font-size:0.72rem; font-weight:600; letter-spacing:2px; color:#475569;
                  text-transform:uppercase; margin-bottom:10px; padding-bottom:8px;
                  border-bottom:1px solid #1e293b; }
hr { border-color:#1e293b !important; }

.stButton > button { background:linear-gradient(135deg,#3b82f6,#1d4ed8) !important;
  color:white !important; border:none !important; border-radius:10px !important;
  font-weight:600 !important; padding:10px 24px !important;
  box-shadow:0 4px 15px rgba(59,130,246,0.3) !important; }
.stButton > button:hover { transform:translateY(-1px) !important; }
div[data-testid="stProgress"] > div { background:linear-gradient(90deg,#3b82f6,#8b5cf6) !important; border-radius:4px !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

STATE_COLORS = {
    "IDLE":"#94a3b8","ATTACK":"#f87171","DETECTION":"#60a5fa",
    "MITIGATION":"#fbbf24","SCORING":"#c084fc","END":"#34d399",
}
STATE_ICONS = {
    "IDLE":"💤","ATTACK":"⚔️","DETECTION":"🔍",
    "MITIGATION":"🛡️","SCORING":"⚖️","END":"🏁",
}

def log_css(state: str) -> str:
    return {"ATTACK":"log-attack","DETECTION":"log-detection",
            "MITIGATION":"log-mitigation","SCORING":"log-scoring"}.get(state,"log-system")

def outcome_icon(o: str) -> str:
    return {"DEFENDED":"🛡️","PARTIAL_BREACH":"⚠️","BREACH":"💥","MISSED":"👻"}.get(o,"❓")

def ts_now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")

def agent_color(agent: str) -> str:
    a = agent.lower()
    if "attack" in a: return "#f87171"
    if "detection" in a: return "#60a5fa"
    if "mitigation" in a: return "#fbbf24"
    if "statemachine" in a or "state" in a: return "#34d399"
    return "#c084fc"


# ─────────────────────────────────────────────────────────────────────────────
# State Machine SVG diagram
# ─────────────────────────────────────────────────────────────────────────────

def draw_state_machine(active: str = "IDLE"):
    states = ["IDLE","ATTACK","DETECTION","MITIGATION","SCORING","END"]
    bg_map = {"IDLE":"#1e293b","ATTACK":"#7f1d1d","DETECTION":"#1e3a5f",
               "MITIGATION":"#78350f","SCORING":"#4c1d95","END":"#064e3b"}
    cx = [75, 195, 325, 455, 575, 695]
    cy = [56]*6
    r  = 34
    nodes = ""
    for i, s in enumerate(states):
        fg  = STATE_COLORS[s]
        bg  = bg_map[s]
        sw  = 3 if s == active else 1.5
        glow = f'filter:drop-shadow(0 0 8px {fg}88);' if s == active else ''
        nodes += (
            f'<circle cx="{cx[i]}" cy="{cy[i]}" r="{r}" fill="{bg}" stroke="{fg}" '
            f'stroke-width="{sw}" style="{glow}"/>'
            f'<text x="{cx[i]}" y="{cy[i]-9}" text-anchor="middle" fill="{fg}" '
            f'font-size="8.5" font-family="JetBrains Mono,monospace" font-weight="700">{s}</text>'
            f'<text x="{cx[i]}" y="{cy[i]+5}" text-anchor="middle" fill="{fg}" font-size="13">'
            f'{STATE_ICONS[s]}</text>'
        )
        if s == active:
            nodes += f'<circle cx="{cx[i]}" cy="{cy[i]+20}" r="3.5" fill="{fg}" opacity="0.9"/>'
    arrows = ""
    for i in range(len(states)-1):
        x1, x2 = cx[i]+r, cx[i+1]-r
        arrows += (f'<line x1="{x1}" y1="{cy[i]}" x2="{x2}" y2="{cy[i]}" '
                   f'stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>')
    arrows += (
        f'<path d="M {cx[4]} {cy[4]+r} Q {(cx[4]+cx[1])//2} {cy[4]+65} {cx[1]} {cy[1]+r}" '
        f'fill="none" stroke="#334155" stroke-width="1.2" stroke-dasharray="3,3" marker-end="url(#arr)"/>'
        f'<text x="{(cx[4]+cx[1])//2}" y="{cy[4]+80}" text-anchor="middle" '
        f'fill="#475569" font-size="7" font-family="Inter,sans-serif">next round</text>'
    )
    return f'''
<svg viewBox="0 0 770 130" xmlns="http://www.w3.org/2000/svg"
     style="width:100%;max-width:770px;background:rgba(15,22,41,0.8);
            border-radius:14px;border:1px solid #1e293b;padding:10px;">
  <defs>
    <marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
      <path d="M0,0 L0,6 L8,3 z" fill="#334155"/>
    </marker>
  </defs>
  {arrows}{nodes}
</svg>'''


def render_sm_current(state: str, ph):
    color = STATE_COLORS.get(state, "#94a3b8")
    icon  = STATE_ICONS.get(state, "❓")
    ph.markdown(f'''
<div class="sm-panel">
  <div class="section-header">⚙️ State Machine — Current State</div>
  <div class="sm-state-current state-{state}">
    <div class="sm-state-label">{icon} {state}</div>
    <div class="sm-state-sub" style="color:{color}88">Active system state</div>
  </div>
</div>''', unsafe_allow_html=True)


def render_transition_history(records: list[dict], ph):
    if not records:
        ph.markdown('<p style="color:#475569;font-size:0.78rem">No transitions yet.</p>',
                    unsafe_allow_html=True)
        return
    rows = ""
    for r in reversed(records[-20:]):
        fc = STATE_COLORS.get(r["from"], "#94a3b8")
        tc = STATE_COLORS.get(r["to"],   "#94a3b8")
        rows += (
            f'<div class="th-row">'
            f'<span class="th-seq">#{r["seq"]}</span>'
            f'<span class="th-rnd">R{r["round"]}</span>'
            f'<span style="color:{fc};font-family:\'JetBrains Mono\',monospace;font-size:0.75rem">{r["from"]}</span>'
            f'<span class="th-arrow">→</span>'
            f'<span style="color:{tc};font-family:\'JetBrains Mono\',monospace;font-size:0.75rem">{r["to"]}</span>'
            f'<span class="th-trigger">[{r["trigger"]}]</span>'
            f'<span class="th-reason">{r["reason"][:55]}…</span>'
            f'</div>'
        )
    ph.markdown(f'<div class="sm-panel">{rows}</div>', unsafe_allow_html=True)


def render_score_panel(red, blue, rnd, total, state, breaches,
                       rph, rndph, stph, brph, bph):
    rph.markdown(f'''
<div class="score-panel score-red">
  <div class="score-label">🔴 RED TEAM</div>
  <div class="score-value" style="color:#f87171">{red:.1f}</div>
  <div style="font-size:0.74rem;color:#6b7280;margin-top:3px">Breach Points</div>
</div>''', unsafe_allow_html=True)
    rndph.metric("Round", f"{rnd}/{total}")
    color = STATE_COLORS.get(state, "#94a3b8")
    icon  = STATE_ICONS.get(state, "")
    stph.markdown(
        f'<div style="text-align:center;padding-top:10px;font-family:\'JetBrains Mono\',monospace;'
        f'color:{color};font-size:0.85rem;font-weight:700">{icon} {state}</div>',
        unsafe_allow_html=True,
    )
    brph.metric("Breaches", breaches)
    bph.markdown(f'''
<div class="score-panel score-blue">
  <div class="score-label">🔵 BLUE TEAM</div>
  <div class="score-value" style="color:#60a5fa">{blue:.1f}</div>
  <div style="font-size:0.74rem;color:#6b7280;margin-top:3px">Defense Points</div>
</div>''', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["🔐 Simulator", "🧪 Evaluation Suite", "🔍 RAG Knowledge Base"])

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar (shared across tabs)
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Simulation Config")
    st.markdown("---")

    # ── Replay loader ─────────────────────────────────────────────────────────
    st.markdown("### 🔁 Replay a Run")
    replay_file = st.file_uploader(
        "Upload a Run Bundle JSON",
        type=["json"],
        help="Upload a previously exported Run Bundle to replay with its exact config",
    )
    replay_config: dict | None = None
    if replay_file is not None:
        try:
            bundle = json.load(replay_file)
            replay_config = bundle.get("run_config", {})
            st.success(f"✅ Loaded: `{replay_config.get('run_id','?')}`")
            if not replay_config.get("replayable"):
                st.warning("⚠️ Original run used a random seed — results will differ.")
        except Exception as e:
            st.error(f"Invalid bundle: {e}")
            replay_config = None
    st.markdown("---")

    # ── Config (pre-filled from replay if loaded) ─────────────────────────────
    _def_rounds = int(replay_config["total_rounds"])   if replay_config else 10
    _def_sens   = float(replay_config["ids_sensitivity"]) if replay_config else 0.75
    _def_speed  = float(replay_config["firewall_speed"])  if replay_config else 0.80
    _def_seed   = int(replay_config["seed"]) if (replay_config and replay_config.get("seed")) else 42

    total_rounds = st.slider("Number of Rounds",  5, 20, _def_rounds, 1)
    ids_sens     = st.slider("🔵 IDS Sensitivity", 0.1, 1.0, _def_sens, 0.05)
    fw_speed     = st.slider("🛡️ Firewall Response Speed", 0.1, 1.0, _def_speed, 0.05)
    rng_seed     = st.number_input("Random Seed (0 = random)", 0, 99999, _def_seed)
    sim_delay    = st.slider("Round Delay (ms)", 0, 2000, 400, 100)
    st.markdown("---")

    # Scoring ref
    st.markdown("### 📐 Scoring (Deterministic)")
    st.markdown("""
<div style="font-size:0.74rem;color:#64748b;line-height:1.9;font-family:'JetBrains Mono',monospace">
🟢 DEFENDED       → +bv pts Blue<br>
🟡 PARTIAL_BREACH → split by residual risk<br>
🔴 BREACH         → +bv pts Red<br>
👻 MISSED         → +1.5×bv pts Red<br>
<span style="color:#475569;font-size:0.68rem">bv = breach value (1–8 by severity)</span>
</div>
""", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 🔀 Transition Table")
    st.markdown("""
<div style="font-size:0.72rem;font-family:'JetBrains Mono',monospace;line-height:2;color:#64748b">
IDLE + start_sim → ATTACK<br>
ATTACK + launch_attack → DETECTION<br>
DETECTION + run_mitigation → MITIGATION<br>
DETECTION + skip_mitigation → SCORING<br>
MITIGATION + score_round → SCORING<br>
SCORING + next_round → ATTACK<br>
SCORING + end_simulation → END<br>
</div>
""", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 🤖 Agents")
    st.markdown("""
<div class="agent-card agent-red">🔴 <b>AttackAgent</b><br><small>8 attack types, adaptive stealth</small></div>
<div class="agent-card agent-blue">🔵 <b>DetectionAgent</b> (IDS)<br><small>Signature + anomaly analysis</small></div>
<div class="agent-card agent-blue">🛡️ <b>MitigationAgent</b><br><small>Firewall countermeasures</small></div>
<div class="agent-card agent-gold">⚖️ <b>RefereeAgent</b><br><small>StateMachine orchestrator</small></div>
<div class="agent-card agent-green">📋 <b>LoggerAgent</b><br><small>Run ID + invocation logs</small></div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1: Simulator
# ─────────────────────────────────────────────────────────────────────────────

with tab1:
 st.markdown('<p class="sim-title">🔐 Red Team vs Blue Team Simulator</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sim-subtitle">Adversarial Attack–Defense Cycles · Explicit State Machine · '
    'Deterministic Scoring · Full Observability Logging</p>',
    unsafe_allow_html=True,
)

# Run ID placeholder (filled once simulation starts)
run_id_ph = st.empty()
run_id_ph.markdown(
    '<div style="text-align:center"><span class="run-id-badge">'
    '<span class="run-id-label">RUN ID</span>&nbsp;—&nbsp;awaiting simulation</span></div>',
    unsafe_allow_html=True,
)

# State diagram
sm_diagram_ph = st.empty()
sm_diagram_ph.markdown(draw_state_machine("IDLE"), unsafe_allow_html=True)
st.markdown("---")

# Run button
_, c, _ = st.columns([2, 1, 2])
with c:
    run_sim = st.button("▶ Start Simulation", use_container_width=True)

st.markdown("")

# Score row
rc1, rc2, rc3, rc4, rc5 = st.columns([2, 1, 1, 1, 2])
with rc1: red_ph   = st.empty()
with rc2: rnd_ph   = st.empty()
with rc3: state_ph = st.empty()
with rc4: br_ph    = st.empty()
with rc5: blue_ph  = st.empty()

render_score_panel(0, 0, 0, total_rounds, "IDLE", 0,
                   red_ph, rnd_ph, state_ph, br_ph, blue_ph)
st.markdown("---")

# Three-column layout
col_log, col_sm, col_chart = st.columns([5, 3, 4], gap="medium")

with col_log:
    st.markdown('<p class="section-header">📋 Live Event Log</p>', unsafe_allow_html=True)
    log_wrap = st.container(height=500, border=False)
    log_ph   = log_wrap.empty()

with col_sm:
    st.markdown('<p class="section-header">⚙️ State Machine</p>', unsafe_allow_html=True)
    sm_current_ph = st.empty()
    render_sm_current("IDLE", sm_current_ph)
    st.markdown('<p class="section-header" style="margin-top:14px">🔀 Transition History</p>',
                unsafe_allow_html=True)
    sm_history_ph = st.empty()
    render_transition_history([], sm_history_ph)

with col_chart:
    st.markdown('<p class="section-header">📊 Detection Latency (ms)</p>', unsafe_allow_html=True)
    chart_ph = st.empty()
    st.markdown('<p class="section-header" style="margin-top:12px">🎯 Round Results</p>',
                unsafe_allow_html=True)
    results_ph = st.empty()


# ─────────────────────────────────────────────────────────────────────────────
# Simulation runner
# ─────────────────────────────────────────────────────────────────────────────

if run_sim:
    seed_val = rng_seed if rng_seed > 0 else None
    referee  = RefereeAgent(
        total_rounds=total_rounds,
        ids_sensitivity=ids_sens,
        firewall_speed=fw_speed,
        seed=seed_val,
    )

    # ── Show Run ID immediately ──────────────────────────────────────────────
    replay_flag = "🔁 REPLAY" if replay_config else ("🔑 REPLAYABLE" if seed_val else "🎲 RANDOM")
    replay_cls  = "run-id-badge replay-badge" if replay_config else "run-id-badge"
    run_id_ph.markdown(
        f'<div style="text-align:center">'
        f'<span class="{replay_cls}">'
        f'<span class="run-id-label">RUN ID</span>&nbsp;{referee.run_id}'
        f'&nbsp;·&nbsp;{replay_flag}'
        f'</span></div>',
        unsafe_allow_html=True,
    )

    live_logs:     list[str] = []
    latency_data:  list[dict] = []
    round_records: list[dict] = []
    red_score  = 0.0
    blue_score = 0.0
    breaches   = 0

    prog_bar = st.progress(0, text="Initialising…")

    def add_log(state: str, agent: str, msg: str, css_extra: str = ""):
        ts  = ts_now()
        css = log_css(state) if not css_extra else css_extra
        live_logs.append(
            f'<div class="log-entry {css}">'
            f'<span style="opacity:0.45">[{ts}]</span> <b>{agent}</b> · {msg}'
            f'</div>'
        )

    def flush_logs():
        log_ph.markdown("".join(reversed(live_logs)), unsafe_allow_html=True)

    # ── Startup ──────────────────────────────────────────────────────────────
    add_log("IDLE", "System", f"🚀 Simulation {referee.run_id} initialised — all agents online", "log-system")
    flush_logs()

    # Fire START_SIM
    tr = referee.sm.fire(
        Trigger.START_SIM, round_number=0,
        reason="Simulation starting; transitioning to ATTACK phase."
    )
    referee.logger.log(0, SimState.IDLE.value, referee.name, "simulation_start",
                       {"total_rounds": total_rounds, "run_id": referee.run_id})
    add_log("IDLE", "RefereeAgent",
            f"🔀 SM #{tr.seq}: {tr.from_state.value} → {tr.to_state.value} [{tr.trigger.value}]",
            "log-sm")
    flush_logs()

    for rnd in range(1, total_rounds + 1):
        prog_bar.progress((rnd - 1) / total_rounds, text=f"Round {rnd}/{total_rounds}")

        # ── ATTACK ───────────────────────────────────────────────────────────
        sm_diagram_ph.markdown(draw_state_machine("ATTACK"), unsafe_allow_html=True)
        render_sm_current("ATTACK", sm_current_ph)
        render_transition_history(referee.sm.history_dicts, sm_history_ph)

        t0 = time.perf_counter()
        attack = referee.attack_agent.generate_attack(rnd)
        dur_a  = (time.perf_counter() - t0) * 1000
        referee.logger.record_invocation(
            round_number=rnd, agent=referee.attack_agent.name, method="generate_attack",
            inputs={"round_number": rnd, "stealth_bonus": referee.attack_agent._stealth_bonus},
            outputs={"attack_id": attack.attack_id, "attack_type": attack.attack_type,
                     "severity": attack.severity, "stealth": round(attack.stealth, 4),
                     "breach_value": attack.breach_value},
            duration_ms=dur_a,
        )
        referee.logger.log(rnd, SimState.ATTACK.value, referee.attack_agent.name, "attack_launched", {
            "attack_id": attack.attack_id, "type": attack.attack_type,
            "severity": attack.severity, "stealth": attack.stealth,
            "payload": attack.payload, "breach_val": attack.breach_value,
        })
        add_log("ATTACK", "AttackAgent",
                f"{attack.icon} [{attack.attack_id}] <b>{attack.attack_type}</b> "
                f"| Sev: <b>{attack.severity}</b> | Stealth: {attack.stealth:.0%} "
                f"| <i>{attack.payload[:55]}…</i>")
        flush_logs()
        time.sleep(sim_delay / 3000)

        # ATTACK → DETECTION
        tr = referee.sm.fire(Trigger.LAUNCH_ATTACK, round_number=rnd,
                             reason=f"Attack [{attack.attack_id}] launched; routing to IDS.")
        referee.logger.record_invocation(
            round_number=rnd, agent="StateMachine", method="fire",
            inputs={"trigger": Trigger.LAUNCH_ATTACK.value, "from_state": "ATTACK"},
            outputs={"to_state": "DETECTION", "seq": tr.seq},
            duration_ms=0.1,
        )
        referee.logger.log(rnd, SimState.ATTACK.value, referee.name, "state_transition", tr.to_dict())
        add_log("IDLE", "RefereeAgent",
                f"🔀 SM #{tr.seq}: <b>{tr.from_state.value} → {tr.to_state.value}</b> [{tr.trigger.value}]",
                "log-sm")

        sm_diagram_ph.markdown(draw_state_machine("DETECTION"), unsafe_allow_html=True)
        render_sm_current("DETECTION", sm_current_ph)
        render_transition_history(referee.sm.history_dicts, sm_history_ph)

        # ── DETECTION ────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        detection = referee.detection_agent.analyze(attack)
        dur_d = (time.perf_counter() - t0) * 1000
        referee.logger.record_invocation(
            round_number=rnd, agent=referee.detection_agent.name, method="analyze",
            inputs={"attack_id": attack.attack_id, "attack_type": attack.attack_type,
                    "stealth": round(attack.stealth, 4), "severity": attack.severity,
                    "ids_sensitivity": referee.detection_agent.sensitivity},
            outputs={"detected": detection.detected, "confidence": round(detection.confidence, 4),
                     "latency_ms": round(detection.latency_ms, 2), "alert_level": detection.alert_level,
                     "method": detection.method},
            duration_ms=dur_d,
        )
        referee.logger.log(rnd, SimState.DETECTION.value, referee.detection_agent.name,
                           "attack_detected" if detection.detected else "attack_missed", {
            "attack_id": attack.attack_id, "detected": detection.detected,
            "confidence": detection.confidence, "latency_ms": detection.latency_ms,
            "alert_level": detection.alert_level, "method": detection.method,
        })
        if detection.detected:
            add_log("DETECTION", "DetectionAgent",
                    f"🔍 [{attack.attack_id}] DETECTED ✅ | {detection.method} "
                    f"| Conf: {detection.confidence:.0%} | Lat: {detection.latency_ms:.1f}ms "
                    f"| [{dur_d:.1f}ms invocation]")
            latency_data.append({"Round": f"R{rnd}", "Latency (ms)": detection.latency_ms})
        else:
            add_log("DETECTION", "DetectionAgent",
                    f"👻 [{attack.attack_id}] MISSED ❌ | Attack evaded all IDS sensors")
        flush_logs()
        time.sleep(sim_delay / 3000)

        # ── MITIGATION or SKIP ───────────────────────────────────────────────
        mitigation = None
        if detection.detected:
            tr2 = referee.sm.fire(Trigger.RUN_MITIGATION, round_number=rnd,
                                  reason=f"IDS detected [{attack.attack_id}] with {detection.confidence:.0%} conf; escalating to firewall.")
            referee.logger.record_invocation(
                round_number=rnd, agent="StateMachine", method="fire",
                inputs={"trigger": Trigger.RUN_MITIGATION.value, "from_state": "DETECTION"},
                outputs={"to_state": "MITIGATION", "seq": tr2.seq},
                duration_ms=0.1,
            )
            referee.logger.log(rnd, SimState.DETECTION.value, referee.name, "state_transition", tr2.to_dict())
            add_log("IDLE", "RefereeAgent",
                    f"🔀 SM #{tr2.seq}: <b>{tr2.from_state.value} → {tr2.to_state.value}</b> [{tr2.trigger.value}]",
                    "log-sm")

            sm_diagram_ph.markdown(draw_state_machine("MITIGATION"), unsafe_allow_html=True)
            render_sm_current("MITIGATION", sm_current_ph)
            render_transition_history(referee.sm.history_dicts, sm_history_ph)

            t0 = time.perf_counter()
            mitigation = referee.mitigation_agent.respond(attack, detection)
            dur_m = (time.perf_counter() - t0) * 1000
            referee.logger.record_invocation(
                round_number=rnd, agent=referee.mitigation_agent.name, method="respond",
                inputs={"attack_id": attack.attack_id, "attack_type": attack.attack_type,
                        "severity": attack.severity, "confidence": round(detection.confidence, 4),
                        "firewall_speed": referee.mitigation_agent.response_speed},
                outputs={"countermeasure": mitigation.countermeasure, "mitigated": mitigation.mitigated,
                         "partial_breach": mitigation.partial_breach,
                         "response_time_ms": round(mitigation.response_time_ms, 2),
                         "residual_risk": round(mitigation.residual_risk, 4)},
                duration_ms=dur_m,
            )
            referee.logger.log(rnd, SimState.MITIGATION.value, referee.mitigation_agent.name,
                               "mitigation_applied" if mitigation.mitigated else "mitigation_failed", {
                "countermeasure": mitigation.countermeasure, "mitigated": mitigation.mitigated,
                "response_time_ms": mitigation.response_time_ms, "residual_risk": mitigation.residual_risk,
            })
            status = "✅ SUCCESS" if mitigation.mitigated else "❌ FAILED"
            add_log("MITIGATION", "MitigationAgent",
                    f"🛡️ [{attack.attack_id}] {status} | <b>{mitigation.countermeasure}</b> "
                    f"| Resp: {mitigation.response_time_ms:.0f}ms | Risk: {mitigation.residual_risk:.0%} "
                    f"| [{dur_m:.1f}ms invocation]")
            flush_logs()
            referee.attack_agent.notify_detected()
            time.sleep(sim_delay / 3000)

            # Outcome (check mitigated first)
            if mitigation.mitigated:
                if not mitigation.partial_breach:
                    outcome = "DEFENDED"
                else:
                    outcome = "PARTIAL_BREACH"
            else:
                outcome = "BREACH"

            tr3 = referee.sm.fire(Trigger.SCORE_ROUND, round_number=rnd,
                                  reason=f"Mitigation result={outcome}; proceeding to scoring.")
            referee.logger.record_invocation(
                round_number=rnd, agent="StateMachine", method="fire",
                inputs={"trigger": Trigger.SCORE_ROUND.value, "from_state": "MITIGATION"},
                outputs={"to_state": "SCORING", "seq": tr3.seq},
                duration_ms=0.1,
            )
            referee.logger.log(rnd, SimState.MITIGATION.value, referee.name, "state_transition", tr3.to_dict())
        else:
            outcome = "MISSED"
            referee.attack_agent.notify_evaded()
            tr3 = referee.sm.fire(Trigger.SKIP_MITIGATION, round_number=rnd,
                                  reason=f"IDS missed [{attack.attack_id}]; no mitigation possible.")
            referee.logger.record_invocation(
                round_number=rnd, agent="StateMachine", method="fire",
                inputs={"trigger": Trigger.SKIP_MITIGATION.value, "from_state": "DETECTION"},
                outputs={"to_state": "SCORING", "seq": tr3.seq},
                duration_ms=0.1,
            )
            referee.logger.log(rnd, SimState.DETECTION.value, referee.name, "state_transition", tr3.to_dict())

        add_log("IDLE", "RefereeAgent",
                f"🔀 SM #{tr3.seq}: <b>{tr3.from_state.value} → {tr3.to_state.value}</b> [{tr3.trigger.value}]",
                "log-sm")

        # ── SCORING ──────────────────────────────────────────────────────────
        sm_diagram_ph.markdown(draw_state_machine("SCORING"), unsafe_allow_html=True)
        render_sm_current("SCORING", sm_current_ph)
        render_transition_history(referee.sm.history_dicts, sm_history_ph)

        residual = mitigation.residual_risk if mitigation else 0.0
        t0 = time.perf_counter()
        red_pts, blue_pts, breach_score = RefereeAgent.score(attack.breach_value, outcome, residual)
        dur_s = (time.perf_counter() - t0) * 1000
        referee.logger.record_invocation(
            round_number=rnd, agent=referee.name, method="compute_score",
            inputs={"breach_value": attack.breach_value, "outcome": outcome, "residual_risk": round(residual, 4)},
            outputs={"red_pts": red_pts, "blue_pts": blue_pts, "breach_score": breach_score},
            duration_ms=dur_s,
        )

        red_score  += red_pts
        blue_score += blue_pts
        if outcome in ("BREACH", "MISSED", "PARTIAL_BREACH"):
            breaches += 1

        referee.logger.log(rnd, SimState.SCORING.value, referee.name, "round_scored", {
            "outcome": outcome, "red_pts": red_pts, "blue_pts": blue_pts,
            "breach_score": breach_score,
            "cumulative_red": round(red_score, 2), "cumulative_blue": round(blue_score, 2),
        })
        add_log("SCORING", "RefereeAgent",
                f"⚖️ R{rnd} → <b>{outcome_icon(outcome)} {outcome}</b> | "
                f"🔴 +{red_pts:.1f} | 🔵 +{blue_pts:.1f} | 💢 Breach: {breach_score:.2f}")
        flush_logs()

        round_records.append({
            "Round": rnd,
            "Attack": attack.attack_type,
            "Severity": attack.severity,
            "Stealth": f"{attack.stealth:.0%}",
            "Detected": "✅" if detection.detected else "❌",
            "Latency (ms)": f"{detection.latency_ms:.1f}" if detection.detected else "—",
            "Mitigated": ("✅" if mitigation and mitigation.mitigated else "❌") if detection.detected else "—",
            "Outcome": f"{outcome_icon(outcome)} {outcome}",
            "🔴 Pts": red_pts,
            "🔵 Pts": blue_pts,
        })

        render_score_panel(red_score, blue_score, rnd, total_rounds, "SCORING", breaches,
                           red_ph, rnd_ph, state_ph, br_ph, blue_ph)

        if latency_data:
            df_lat = pd.DataFrame(latency_data)
            chart_ph.altair_chart(
                alt.Chart(df_lat)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Round:O", axis=alt.Axis(labelColor="#64748b", titleColor="#64748b")),
                    y=alt.Y("Latency (ms):Q", axis=alt.Axis(labelColor="#64748b", titleColor="#64748b")),
                    color=alt.condition(
                        alt.datum["Latency (ms)"] > 400,
                        alt.value("#ef4444"), alt.value("#3b82f6"),
                    ),
                    tooltip=["Round", "Latency (ms)"],
                )
                .properties(height=175, background="transparent")
                .configure_view(strokeOpacity=0)
                .configure_axis(grid=True, gridColor="#1e293b", domainColor="#334155"),
                use_container_width=True,
            )

        results_ph.dataframe(pd.DataFrame(round_records), hide_index=True, use_container_width=True)

        # Advance to next round or end
        if rnd < total_rounds:
            tr_nx = referee.sm.fire(Trigger.NEXT_ROUND, round_number=rnd,
                                    reason=f"Round {rnd} complete; starting round {rnd+1}.")
        else:
            tr_nx = referee.sm.fire(Trigger.END_SIM, round_number=rnd,
                                    reason=f"All {total_rounds} rounds completed.")
        referee.logger.record_invocation(
            round_number=rnd, agent="StateMachine", method="fire",
            inputs={"trigger": tr_nx.trigger.value, "from_state": "SCORING"},
            outputs={"to_state": tr_nx.to_state.value, "seq": tr_nx.seq},
            duration_ms=0.1,
        )
        referee.logger.log(rnd, referee.sm.state.value, referee.name, "state_transition", tr_nx.to_dict())
        add_log("IDLE", "RefereeAgent",
                f"🔀 SM #{tr_nx.seq}: <b>{tr_nx.from_state.value} → {tr_nx.to_state.value}</b> [{tr_nx.trigger.value}]",
                "log-sm")
        flush_logs()
        time.sleep(sim_delay / 1000)

    # ── Final ────────────────────────────────────────────────────────────────
    prog_bar.progress(1.0, text="✅ Simulation Complete!")
    sm_diagram_ph.markdown(draw_state_machine("END"), unsafe_allow_html=True)
    render_sm_current("END", sm_current_ph)
    render_transition_history(referee.sm.history_dicts, sm_history_ph)
    render_score_panel(red_score, blue_score, total_rounds, total_rounds, "END", breaches,
                       red_ph, rnd_ph, state_ph, br_ph, blue_ph)
    referee.logger.log(total_rounds, SimState.END.value, referee.name, "simulation_end",
                       {"red_score": red_score, "blue_score": blue_score,
                        "total_invocations": referee.logger.invocation_count})
    add_log("END", "System",
            f"🏁 Done! 🔴 Red: {red_score:.1f} | 🔵 Blue: {blue_score:.1f} "
            f"| SM transitions: {referee.sm._seq} | Invocations logged: {referee.logger.invocation_count}",
            "log-system")
    flush_logs()

    # Build summary for export bundle
    summary = {
        "winner": "RED TEAM" if red_score > blue_score else "BLUE TEAM",
        "red_score": round(red_score, 2),
        "blue_score": round(blue_score, 2),
        "total_breaches": breaches,
        "total_rounds": total_rounds,
        "state_transitions": referee.sm._seq,
        "total_invocations": referee.logger.invocation_count,
    }

    # ─────────────────────────────────────────────────────────────────────────
    # Final Report
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 📊 Final Report")

    winner_css = "winner-red" if red_score > blue_score else "winner-blue"
    winner_lbl = "RED TEAM 🔴" if red_score > blue_score else "BLUE TEAM 🔵"
    st.markdown(f'<div class="winner-banner {winner_css}">🏆 WINNER: {winner_lbl} &nbsp;·&nbsp; Run ID: {referee.run_id}</div>',
                unsafe_allow_html=True)
    st.markdown("")

    defenses = sum(1 for r in round_records if "DEFENDED"       in r["Outcome"])
    partials  = sum(1 for r in round_records if "PARTIAL_BREACH" in r["Outcome"])
    missed    = sum(1 for r in round_records if "MISSED"         in r["Outcome"])
    det_cnt   = len(latency_data)

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("🔴 Red Score",  f"{red_score:.1f}")
    c2.metric("🔵 Blue Score", f"{blue_score:.1f}")
    c3.metric("🛡️ Defenses",   defenses)
    c4.metric("💥 Breaches",   breaches)
    c5.metric("⚠️ Partial",    partials)

    m1,m2,m3,m4 = st.columns(4)
    avg_lat = (sum(d["Latency (ms)"] for d in latency_data)/det_cnt) if det_cnt else 0
    m1.metric("🔍 Detection Rate",        f"{det_cnt/total_rounds:.0%}")
    m2.metric("⏱️ Avg Detection Latency", f"{avg_lat:.1f} ms")
    m3.metric("🔀 State Transitions",     referee.sm._seq)
    m4.metric("📡 Invocations Logged",    referee.logger.invocation_count)

    # ── Full Transition Log ───────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🔀 Complete State Machine Transition Log")
    df_trans = pd.DataFrame(referee.sm.history_dicts)
    if not df_trans.empty:
        df_trans = df_trans.rename(columns={
            "seq":"#","round":"Round","from":"From State","trigger":"Trigger",
            "to":"To State","reason":"Reason","timestamp":"Timestamp"
        })
        st.dataframe(df_trans, hide_index=True, use_container_width=True)

    # ── 🔬 Invocation Log ─────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🔬 Full Agent Invocation Log")
    st.caption(
        "Every agent method call is recorded with its exact inputs, outputs, and wall-clock duration."
    )
    invs = referee.logger.get_invocations()
    if invs:
        df_inv = pd.DataFrame([{
            "#":            r["seq"],
            "Round":        r["round_number"],
            "Agent":        r["agent"],
            "Method":       r["method"],
            "Duration (ms)":f'{r["duration_ms"]:.2f}',
            "✅":           "✅" if r["success"] else "❌",
            "Inv ID":       r["invocation_id"],
        } for r in invs])
        st.dataframe(df_inv, hide_index=True, use_container_width=True)

        # Drill-down per invocation
        with st.expander("🔍 Inspect Inputs & Outputs (select row by Inv ID)"):
            inv_ids = [r["invocation_id"] for r in invs]
            selected = st.selectbox("Invocation ID", inv_ids)
            if selected:
                rec = next(r for r in invs if r["invocation_id"] == selected)
                ic1, ic2 = st.columns(2)
                with ic1:
                    st.markdown("**📥 Inputs**")
                    st.json(rec["inputs"])
                with ic2:
                    st.markdown("**📤 Outputs**")
                    st.json(rec["outputs"])
                st.caption(
                    f"Agent: **{rec['agent']}** · Method: **{rec['method']}** · "
                    f"Round: {rec['round_number']} · Duration: {rec['duration_ms']:.2f}ms · "
                    f"Timestamp: {rec['timestamp']}"
                )

    # ── Agent stats ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🤖 Agent Performance")
    a1,a2,a3 = st.columns(3)
    with a1:
        st.markdown("**🔴 AttackAgent**"); st.json(referee.attack_agent.stats)
    with a2:
        st.markdown("**🔵 DetectionAgent**"); st.json(referee.detection_agent.stats)
    with a3:
        st.markdown("**🛡️ MitigationAgent**"); st.json(referee.mitigation_agent.stats)

    # ── Full round table ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📋 Full Round-by-Round Results")
    st.dataframe(pd.DataFrame(round_records), hide_index=True, use_container_width=True)

    # ── Exports ───────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 💾 Export & Replay")
    st.info(
        f"**Run ID:** `{referee.run_id}`  \n"
        + ("✅ **Replayable** — seed is set. Upload the Run Bundle below to reproduce exactly."
           if seed_val else
           "⚠️ **Non-replayable** — no seed was set. Set Seed ≠ 0 for deterministic replay."),
        icon="🔁",
    )

    bundle_json = referee.logger.export_bundle(summary=summary)
    bundle_str  = json.dumps(bundle_json, indent=2)
    ts_str      = datetime.now().strftime("%Y%m%d_%H%M%S")

    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        st.download_button(
            "⬇️ Download Run Bundle (full replay JSON)",
            data=bundle_str,
            file_name=f"run_bundle_{referee.run_id}.json",
            mime="application/json", use_container_width=True,
        )
    with ec2:
        st.download_button(
            "⬇️ Download Event Log",
            data=referee.logger.to_json(),
            file_name=f"events_{ts_str}.json",
            mime="application/json", use_container_width=True,
        )
    with ec3:
        st.download_button(
            "⬇️ Download Invocation Log",
            data=json.dumps(referee.logger.get_invocations(), indent=2),
            file_name=f"invocations_{ts_str}.json",
            mime="application/json", use_container_width=True,
        )

    with st.expander("👁️ Preview Run Bundle (first 5 invocations)"):
        preview = dict(bundle_json)
        preview["invocations"] = preview["invocations"][:5]
        st.json(preview)
    with st.expander("👁️ Preview Event Log (first 15 events)"):
        st.json(referee.logger.get_events()[:15])


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2: Evaluation Suite
# ─────────────────────────────────────────────────────────────────────────────

with tab2:
    st.markdown('<p class="sim-title">🧪 Evaluation Suite</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sim-subtitle">10 reproducible scenarios · 3 baselines · 8 quantitative metrics · Fixed-seed results</p>',
        unsafe_allow_html=True,
    )
    st.markdown("")

    # ── Key info ──────────────────────────────────────────────────────────────
    st.info(
        "**All results are 100% reproducible** — every scenario uses a fixed seed. "
        "Re-running this page always produces identical numbers.\n\n"
        "**Baselines:**  \n"
        "🔴 **No Defense** — no IDS, no firewall; every attack succeeds (MISSED).  \n"
        "🟡 **IDS Only** — detection works, but mitigation always fails (all detected attacks = BREACH).  \n"
        "🔵 **Full System** — both IDS and Firewall active (current simulator config per scenario).",
        icon="📐",
    )

    ev_run = st.button("▶ Run All 10 Scenarios", use_container_width=False)

    if ev_run or "eval_results" in st.session_state:
        # Run evaluation (cached in session state)
        if ev_run or "eval_results" not in st.session_state:
            with st.spinner("Running 30 scenario×mode combinations…"):
                suite = EvaluationSuite()
                suite.run_all()
                st.session_state["eval_results"] = suite

        suite: EvaluationSuite = st.session_state["eval_results"]

        # ── Scenario reference table ──────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 📋 Test Scenarios (10 total, all fixed-seed)")
        scen_rows = [{
            "#":           s.id,
            "Name":        s.name,
            "Rounds":      s.total_rounds,
            "IDS Sens":    s.ids_sensitivity,
            "FW Speed":    s.firewall_speed,
            "Seed":        s.seed,
            "Description": s.description,
        } for s in SCENARIOS]
        st.dataframe(pd.DataFrame(scen_rows), hide_index=True, use_container_width=True)

        # ── Metric reference ─────────────────────────────────────────────────
        with st.expander("📐 Metric Definitions (8 quantitative metrics)"):
            m_rows = [{"Metric": label, "Unit": unit, "Higher = Better": "✅" if better else "❌"}
                      for _, label, unit, better in METRIC_DEFS]
            st.dataframe(pd.DataFrame(m_rows), hide_index=True, use_container_width=True)

        # ── Full comparison table ─────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 📊 Full Results Table (Scenario × Baseline × Metric)")
        df_all = pd.DataFrame(suite.summary_table())
        # Rename for display
        df_all = df_all.rename(columns={
            "detection_rate":     "Detect%",
            "mitigation_rate":    "Mitigate%",
            "defense_rate":       "Defend%",
            "breach_rate":        "Breach%",
            "avg_latency_ms":     "Lat(ms)",
            "blue_score":         "Blue Pts",
            "red_score":          "Red Pts",
            "defense_efficiency": "Eff%",
        })

        # Mode filter
        mode_filter = st.multiselect(
            "Filter by Baseline Mode",
            options=["NO_DEFENSE", "IDS_ONLY", "FULL_SYSTEM"],
            default=["NO_DEFENSE", "IDS_ONLY", "FULL_SYSTEM"],
        )
        df_filtered = df_all[df_all["Mode"].isin(mode_filter)]
        st.dataframe(df_filtered, hide_index=True, use_container_width=True)

        # ── Chart 1: Defense Efficiency by Scenario × Mode ───────────────────
        st.markdown("---")
        st.markdown("### 📈 Defense Efficiency by Scenario & Mode")
        st.caption("Defense Efficiency = Blue Score / (Red + Blue Score) × 100%  "
                   "— higher is better for defenders.")

        chart_data = df_all[["Scenario", "Mode", "Eff%", "Blue Pts", "Red Pts"]].copy()
        MODE_COLORS = {
            "NO_DEFENSE":  "#ef4444",
            "IDS_ONLY":    "#f59e0b",
            "FULL_SYSTEM": "#3b82f6",
        }
        eff_chart = (
            alt.Chart(chart_data)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Scenario:N", sort=None,
                         axis=alt.Axis(labelAngle=-30, labelColor="#64748b", titleColor="#64748b")),
                y=alt.Y("Eff%:Q", axis=alt.Axis(labelColor="#64748b", titleColor="#64748b"),
                         scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("Mode:N", scale=alt.Scale(
                    domain=list(MODE_COLORS.keys()),
                    range=list(MODE_COLORS.values()),
                )),
                xOffset="Mode:N",
                tooltip=["Scenario", "Mode", "Eff%", "Blue Pts", "Red Pts"],
            )
            .properties(height=280, background="transparent")
            .configure_view(strokeOpacity=0)
            .configure_axis(grid=True, gridColor="#1e293b", domainColor="#334155")
            .configure_legend(labelColor="#94a3b8", titleColor="#94a3b8")
        )
        st.altair_chart(eff_chart, use_container_width=True)

        # ── Chart 2: Detection Rate ───────────────────────────────────────────
        st.markdown("---")
        det_col, lat_col = st.columns(2)

        with det_col:
            st.markdown("#### 🔍 Detection Rate by Scenario & Mode")
            det_chart = (
                alt.Chart(df_all[["Scenario", "Mode", "Detect%"]])
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Scenario:N", sort=None,
                             axis=alt.Axis(labelAngle=-30, labelColor="#64748b")),
                    y=alt.Y("Detect%:Q", axis=alt.Axis(labelColor="#64748b"),
                             scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color("Mode:N", scale=alt.Scale(
                        domain=list(MODE_COLORS.keys()),
                        range=list(MODE_COLORS.values()),
                    )),
                    xOffset="Mode:N",
                    tooltip=["Scenario", "Mode", "Detect%"],
                )
                .properties(height=220, background="transparent")
                .configure_view(strokeOpacity=0)
                .configure_axis(grid=True, gridColor="#1e293b")
                .configure_legend(labelColor="#94a3b8", titleColor="#94a3b8")
            )
            st.altair_chart(det_chart, use_container_width=True)

        with lat_col:
            st.markdown("#### ⏱️ Avg Detection Latency (ms) — Full System Only")
            df_lat = df_all[df_all["Mode"] == "FULL_SYSTEM"][["Scenario", "Lat(ms)"]].copy()
            lat_chart = (
                alt.Chart(df_lat)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color="#60a5fa")
                .encode(
                    x=alt.X("Scenario:N", sort=None,
                             axis=alt.Axis(labelAngle=-30, labelColor="#64748b")),
                    y=alt.Y("Lat(ms):Q", axis=alt.Axis(labelColor="#64748b")),
                    tooltip=["Scenario", "Lat(ms)"],
                )
                .properties(height=220, background="transparent")
                .configure_view(strokeOpacity=0)
                .configure_axis(grid=True, gridColor="#1e293b")
            )
            st.altair_chart(lat_chart, use_container_width=True)

        # ── Baseline Improvement Analysis ────────────────────────────────────
        st.markdown("---")
        st.markdown("### 📐 Improvement: Full System vs Baselines")
        st.caption(
            "For each scenario: how much does the Full System (IDS + Firewall) "
            "improve Defense Efficiency over each baseline?"
        )

        impr_rows = []
        for s in SCENARIOS:
            vs_none = suite.improvement_over_baseline(s.id, "defense_efficiency", "NO_DEFENSE")
            vs_ids  = suite.improvement_over_baseline(s.id, "defense_efficiency", "IDS_ONLY")
            full_r  = next((r for r in suite.results if r.scenario.id == s.id and r.mode == "FULL_SYSTEM"), None)
            none_r  = next((r for r in suite.results if r.scenario.id == s.id and r.mode == "NO_DEFENSE"), None)
            ids_r   = next((r for r in suite.results if r.scenario.id == s.id and r.mode == "IDS_ONLY"), None)
            impr_rows.append({
                "#":                    s.id,
                "Scenario":             s.name,
                "Seed":                 s.seed,
                "No-Defense Eff%":      none_r.defense_efficiency if none_r else 0.0,
                "IDS-Only Eff%":        ids_r.defense_efficiency  if ids_r  else 0.0,
                "Full-System Eff%":     full_r.defense_efficiency if full_r else 0.0,
                "Δ vs No-Defense":      f"+{vs_none['delta']:.1f}%",
                "Δ vs IDS-Only":        f"+{vs_ids['delta']:.1f}%" if vs_ids.get("delta", 0) >= 0
                                        else f"{vs_ids['delta']:.1f}%",
                "vs No-Def Gain":       (f"+{vs_none['pct_improvement']:.0f}%" if vs_none.get("pct_improvement") else "N/A"),
            })
        df_impr = pd.DataFrame(impr_rows)
        st.dataframe(df_impr, hide_index=True, use_container_width=True)

        # Highlight best/worst scenario
        best = max(impr_rows, key=lambda r: r["Full-System Eff%"])
        worst = min(impr_rows, key=lambda r: r["Full-System Eff%"])
        bc1, bc2 = st.columns(2)
        bc1.success(f"🏆 **Best scenario:** #{best['#']} {best['Scenario']} — Eff: {best['Full-System Eff%']:.1f}%")
        bc2.error(f"⚠️ **Worst scenario:** #{worst['#']} {worst['Scenario']} — Eff: {worst['Full-System Eff%']:.1f}%")

        # ── Per-Scenario Drill-Down ───────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 🔍 Per-Scenario Metric Drill-Down")
        sel_scen = st.selectbox(
            "Select scenario",
            options=[f"#{s.id} — {s.name}" for s in SCENARIOS],
        )
        sel_id = int(sel_scen.split("—")[0].strip().lstrip("#"))
        sel_scenario = next(s for s in SCENARIOS if s.id == sel_id)

        st.markdown(f"""
**{sel_scenario.name}** · Rounds: `{sel_scenario.total_rounds}` · 
IDS Sens: `{sel_scenario.ids_sensitivity}` · FW Speed: `{sel_scenario.firewall_speed}` · 
Seed: `{sel_scenario.seed}` (fixed)
> *{sel_scenario.description}*
""")
        scen_results = suite.get_results_for_scenario(sel_id)

        # 8-metric comparison table for selected scenario
        metric_rows2 = []
        for mkey, label, unit, better in METRIC_DEFS:
            row = {"Metric": f"{label} ({unit})", "Better↑": "✅" if better else "❌"}
            for r in scen_results:
                row[BASELINE_LABELS[r.mode]] = getattr(r, mkey, 0.0)
            metric_rows2.append(row)
        st.dataframe(pd.DataFrame(metric_rows2), hide_index=True, use_container_width=True)

        # Radar-style comparison via grouped bar
        radar_data = []
        for mkey, label, unit, better in METRIC_DEFS:
            for r in scen_results:
                radar_data.append({
                    "Metric": label,
                    "Mode":   r.mode,
                    "Value":  getattr(r, mkey, 0.0),
                })
        radar_chart = (
            alt.Chart(pd.DataFrame(radar_data))
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Metric:N", axis=alt.Axis(labelAngle=-30, labelColor="#64748b")),
                y=alt.Y("Value:Q", axis=alt.Axis(labelColor="#64748b")),
                color=alt.Color("Mode:N", scale=alt.Scale(
                    domain=list(MODE_COLORS.keys()),
                    range=list(MODE_COLORS.values()),
                )),
                xOffset="Mode:N",
                tooltip=["Metric", "Mode", "Value"],
            )
            .properties(height=250, background="transparent")
            .configure_view(strokeOpacity=0)
            .configure_axis(grid=True, gridColor="#1e293b")
            .configure_legend(labelColor="#94a3b8", titleColor="#94a3b8")
        )
        st.altair_chart(radar_chart, use_container_width=True)

        # ── Export ────────────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 💾 Export Evaluation Results")
        eval_json = json.dumps(suite.summary_table(), indent=2)
        st.download_button(
            "⬇️ Download Full Evaluation Results (JSON)",
            data=eval_json,
            file_name=f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=False,
        )
        st.caption(
            f"📌 All seeds are fixed — re-running this evaluation always produces identical results. "
            f"({len(SCENARIOS)} scenarios × 3 baseline modes = {len(SCENARIOS)*3} total runs)"
        )

# ─────────────────────────────────────────────────────────────────────────────
# Tab 3: RAG Knowledge Base
# ─────────────────────────────────────────────────────────────────────────────

with tab3:
    render_rag_tab()
