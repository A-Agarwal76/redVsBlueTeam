"""
rag_tab.py — Standalone renderer for the RAG Knowledge Base tab.
Called from app.py: from rag_tab import render_rag_tab
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from rag import RAGAgent
from rag.rag_engine import CORPUS_LABELS


@st.cache_resource(show_spinner="🔍 Indexing knowledge base…")
def _get_rag_agent() -> RAGAgent:
    return RAGAgent()


CORPUS_COLORS: dict = {
    "defender":   ("#60a5fa", "rgba(59,130,246,0.10)"),
    "mitigation": ("#fbbf24", "rgba(245,158,11,0.10)"),
    "redteam":    ("#f87171", "rgba(239,68,68,0.10)"),
}
CORPUS_ICONS: dict = {
    "defender":   "🔵",
    "mitigation": "🛡️",
    "redteam":    "🔴",
}
_CORPUS_OPTIONS: dict = {
    "🔵 Defender  (Detection & Blocking)": "defender",
    "🛡️ Mitigation (Incident Response)":   "mitigation",
    "🔴 Red Team  (Attack Scenarios)":     "redteam",
    "🌐 All Corpora":                       "all",
}
_FILE_MAP: dict = {
    "defender":   "defender_finetune_200.jsonl",
    "mitigation": "mitigation_finetune_200.jsonl",
    "redteam":    "fine_tuning_redteam_200.jsonl",
}

def _result_card(result, color: str, bg: str, icon: str) -> str:
    """Return an HTML card for a single RagResult."""
    badge_color = {
        "high": "#ef4444", "critical": "#dc2626",
        "medium": "#f59e0b", "low": "#10b981", "unknown": "#475569",
    }.get(result.risk_level.lower(), "#475569")
    bar_w = min(int(result.score * 500), 100)

    return (
        f'<div style="background:{bg};border:1px solid {color}30;'
        f'border-radius:12px;padding:14px 18px;margin-bottom:10px;">'
        # Header row
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">'
        f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:0.78rem;'
        f'color:{color};font-weight:700">{icon} {result.scenario_id}</span>'
        f'<span style="font-size:0.72rem">'
        f'<span style="background:{badge_color}22;color:{badge_color};'
        f'border:1px solid {badge_color}55;border-radius:6px;'
        f'padding:2px 8px;font-family:\'JetBrains Mono\',monospace">'
        f'{result.attack_type.upper()}</span>&nbsp;'
        f'<span style="background:rgba(255,255,255,0.05);color:#94a3b8;'
        f'border-radius:6px;padding:2px 8px;font-family:\'JetBrains Mono\',monospace">'
        f'risk: {result.risk_level}</span></span>'
        f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:0.75rem;'
        f'color:{color}">{result.score_pct}</span>'
        f'</div>'
        # Score bar
        f'<div style="background:rgba(255,255,255,0.04);border-radius:4px;height:4px;margin-bottom:10px">'
        f'<div style="width:{bar_w}%;background:{color};height:4px;border-radius:4px"></div>'
        f'</div>'
        # Prompt
        f'<div style="font-size:0.75rem;color:#94a3b8;margin-bottom:6px">'
        f'<b style="color:#64748b">PROMPT:</b> {result.prompt_snippet}</div>'
        # Response
        f'<div style="font-size:0.74rem;color:#64748b;'
        f'font-family:\'JetBrains Mono\',monospace;background:rgba(0,0,0,0.2);'
        f'border-radius:6px;padding:8px 10px;white-space:pre-wrap;line-height:1.6">'
        f'{result.response_snippet}</div>'
        f'</div>'
    )


def render_rag_tab() -> None:
    """Render the complete RAG Knowledge Base tab. Call inside `with tab3:`."""

    st.markdown('<p class="sim-title">🔍 RAG Knowledge Base</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sim-subtitle">Semantic retrieval over 600 fine-tuning scenarios '
        '· TF-IDF cosine similarity · Zero external APIs</p>',
        unsafe_allow_html=True,
    )

    rag = _get_rag_agent()

    # ── Corpus stats ─────────────────────────────────────────────────────────
    sz = rag.corpus_sizes
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("📚 Total Scenarios",    sum(sz.values()))
    sc2.metric("🔴 Red-Team Corpus",    sz.get("redteam", 0))
    sc3.metric("🔵 Defender Corpus",    sz.get("defender", 0))
    sc4.metric("🛡️ Mitigation Corpus",  sz.get("mitigation", 0))
    st.markdown("---")

    # ── Query controls ────────────────────────────────────────────────────────
    qcol1, qcol2, qcol3 = st.columns([4, 2, 1])
    with qcol1:
        rag_query = st.text_input(
            "Search query",
            placeholder="e.g. SQL injection firewall bypass, malware containment…",
            label_visibility="collapsed",
            key="rag_query_input",
        )
    with qcol2:
        corpus_label = st.selectbox(
            "Corpus",
            list(_CORPUS_OPTIONS.keys()),
            label_visibility="collapsed",
            key="rag_corpus_select",
        )
    with qcol3:
        top_k = st.slider("Top-K", 1, 10, 5, label_visibility="collapsed", key="rag_topk")

    search_btn = st.button("🔍 Search", key="rag_search_btn")
    st.markdown("")

    # ── Results ──────────────────────────────────────────────────────────────
    if search_btn and rag_query.strip():
        selected = _CORPUS_OPTIONS[corpus_label]
        if selected == "all":
            all_results = rag.retrieve_all(rag_query, top_k=top_k)
            order = ["defender", "mitigation", "redteam"]
        else:
            all_results = {selected: rag.retrieve(rag_query, corpus=selected, top_k=top_k)}
            order = [selected]

        total = sum(len(v) for v in all_results.values())
        if total == 0:
            st.warning("No relevant results found. Try a broader query.")
        else:
            st.markdown(
                f'<p style="font-size:0.8rem;color:#64748b">'
                f'Found <b style="color:#60a5fa">{total}</b> results for '
                f'<b style="color:#e2e8f0">"{rag_query}"</b></p>',
                unsafe_allow_html=True,
            )
            for corp in order:
                hits = all_results.get(corp, [])
                if not hits:
                    continue
                color, bg = CORPUS_COLORS[corp]
                icon = CORPUS_ICONS[corp]
                st.markdown(
                    f'<p class="section-header" style="color:{color}">'
                    f'{icon} {CORPUS_LABELS.get(corp, corp)}</p>',
                    unsafe_allow_html=True,
                )
                for r in hits:
                    st.markdown(_result_card(r, color, bg, icon), unsafe_allow_html=True)

    elif search_btn:
        st.info("Please enter a search query above.")

    else:
        # Landing state — example queries
        st.markdown('<p class="section-header">💡 Example Queries</p>', unsafe_allow_html=True)
        suggestions = [
            ("🔵 Defender",    "malware detection block session"),
            ("🔵 Defender",    "SQL injection sanitize input"),
            ("🛡️ Mitigation",  "prompt injection incident response MITRE"),
            ("🛡️ Mitigation",  "ransomware containment eradication patch"),
            ("🔴 Red Team",    "network exploit brute force credential"),
            ("🔴 Red Team",    "zero-day phishing social engineering"),
        ]
        cols = st.columns(3)
        for i, (tag, q) in enumerate(suggestions):
            with cols[i % 3]:
                st.markdown(
                    f'<div style="background:rgba(255,255,255,0.03);border:1px solid #1e293b;'
                    f'border-radius:10px;padding:10px 14px;margin-bottom:8px">'
                    f'<span style="font-size:0.7rem;color:#475569">{tag}</span><br/>'
                    f'<span style="font-size:0.78rem;color:#94a3b8;'
                    f'font-family:\'JetBrains Mono\',monospace">{q}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        # Overview table
        st.markdown("---")
        st.markdown('<p class="section-header">📋 Knowledge Base Overview</p>', unsafe_allow_html=True)
        overview = [
            {
                "Corpus":      CORPUS_LABELS.get(c, c),
                "Scenarios":   rag.corpus_sizes.get(c, 0),
                "Index Type":  "TF-IDF (1-2 gram, sublinear TF)",
                "Source File": _FILE_MAP[c],
            }
            for c in ["defender", "mitigation", "redteam"]
        ]
        st.dataframe(pd.DataFrame(overview), hide_index=True, use_container_width=True)
