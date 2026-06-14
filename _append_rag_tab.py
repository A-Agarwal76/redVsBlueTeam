"""One-shot script: appends the RAG tab (tab3) code to app.py."""
import textwrap, pathlib

TAB3_CODE = textwrap.dedent('''
# ─────────────────────────────────────────────────────────────────────────────
# Tab 3: RAG Knowledge Base
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="🔍 Indexing knowledge base…")
def _get_rag_agent() -> RAGAgent:
    """Singleton RAGAgent — built once, reused across all queries."""
    return RAGAgent()


with tab3:
    st.markdown(
        \'<p class="sim-title">🔍 RAG Knowledge Base</p>\',
        unsafe_allow_html=True,
    )
    st.markdown(
        \'<p class="sim-subtitle">Semantic retrieval over 600 fine-tuning scenarios \'
        \'· TF-IDF cosine similarity · Zero external APIs</p>\',
        unsafe_allow_html=True,
    )

    rag_agent = _get_rag_agent()

    # ── Corpus stats banner ────────────────────────────────────────────────
    sz = rag_agent.corpus_sizes
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("📚 Total Scenarios",   sum(sz.values()))
    sc2.metric("🔴 Red-Team Corpus",   sz.get("redteam", 0))
    sc3.metric("🔵 Defender Corpus",   sz.get("defender", 0))
    sc4.metric("🛡️ Mitigation Corpus", sz.get("mitigation", 0))
    st.markdown("---")

    # ── Query controls ─────────────────────────────────────────────────────
    _corpus_options = {
        "🔵 Defender  (Detection & Blocking)": "defender",
        "🛡️ Mitigation (Incident Response)":   "mitigation",
        "🔴 Red Team  (Attack Scenarios)":      "redteam",
        "🌐 All Corpora":                        "all",
    }

    qcol1, qcol2, qcol3 = st.columns([4, 2, 1])
    with qcol1:
        rag_query = st.text_input(
            "Search query",
            placeholder="e.g. SQL injection firewall bypass, malware containment, phishing detection…",
            label_visibility="collapsed",
            key="rag_query_input",
        )
    with qcol2:
        corpus_label = st.selectbox(
            "Corpus",
            list(_corpus_options.keys()),
            label_visibility="collapsed",
            key="rag_corpus_select",
        )
    with qcol3:
        top_k = st.slider("Top-K", 1, 10, 5, label_visibility="collapsed", key="rag_topk")

    search_btn = st.button("🔍 Search", use_container_width=False, key="rag_search_btn")
    st.markdown("")

    # ── Colour maps ────────────────────────────────────────────────────────
    CORPUS_COLORS = {
        "defender":   ("#60a5fa", "rgba(59,130,246,0.10)"),
        "mitigation": ("#fbbf24", "rgba(245,158,11,0.10)"),
        "redteam":    ("#f87171", "rgba(239,68,68,0.10)"),
    }
    CORPUS_ICONS = {"defender": "🔵", "mitigation": "🛡️", "redteam": "🔴"}

    # ── Results ────────────────────────────────────────────────────────────
    if search_btn and rag_query.strip():
        selected_corpus = _corpus_options[corpus_label]

        if selected_corpus == "all":
            all_results = rag_agent.retrieve_all(rag_query, top_k=top_k)
            corpus_display_order = ["defender", "mitigation", "redteam"]
        else:
            all_results = {selected_corpus: rag_agent.retrieve(rag_query, corpus=selected_corpus, top_k=top_k)}
            corpus_display_order = [selected_corpus]

        total_shown = sum(len(v) for v in all_results.values())
        if total_shown == 0:
            st.warning("No relevant results found. Try a broader or different query.")
        else:
            st.markdown(
                f\'<p style="font-size:0.8rem;color:#64748b">\'
                f\'Found <b style="color:#60a5fa">{total_shown}</b> results for \'
                f\'<b style="color:#e2e8f0">"{rag_query}"</b></p>\',
                unsafe_allow_html=True,
            )
            for corp in corpus_display_order:
                hits = all_results.get(corp, [])
                if not hits:
                    continue
                color, bg = CORPUS_COLORS.get(corp, ("#94a3b8", "rgba(100,116,139,0.10)"))
                icon = CORPUS_ICONS.get(corp, "📄")
                st.markdown(
                    f\'<p class="section-header" style="color:{color}">{icon} {CORPUS_LABELS.get(corp, corp)}</p>\',
                    unsafe_allow_html=True,
                )
                for result in hits:
                    badge_color = {
                        "high": "#ef4444", "critical": "#dc2626",
                        "medium": "#f59e0b", "low": "#10b981", "unknown": "#475569",
                    }.get(result.risk_level.lower(), "#475569")
                    bar_w = min(int(result.score * 500), 100)
                    card_html = (
                        f\'<div style="background:{bg};border:1px solid {color}30;\'
                        f\'border-radius:12px;padding:14px 18px;margin-bottom:10px;">\n\'
                        f\'  <div style="display:flex;justify-content:space-between;\'
                        f\'align-items:center;margin-bottom:8px">\n\'
                        f\'    <span style="font-family:\'JetBrains Mono\',monospace;\'
                        f\'font-size:0.78rem;color:{color};font-weight:700">\n\'
                        f\'      {icon} {result.scenario_id}\n\'
                        f\'    </span>\n\'
                        f\'    <span style="font-size:0.72rem">\n\'
                        f\'      <span style="background:{badge_color}22;color:{badge_color};\'
                        f\'border:1px solid {badge_color}55;border-radius:6px;\'
                        f\'padding:2px 8px;font-family:\'JetBrains Mono\',monospace">\n\'
                        f\'        {result.attack_type.upper()}\n\'
                        f\'      </span>&nbsp;\n\'
                        f\'      <span style="background:rgba(255,255,255,0.05);color:#94a3b8;\'
                        f\'border-radius:6px;padding:2px 8px;\'
                        f\'font-family:\'JetBrains Mono\',monospace">risk: {result.risk_level}</span>\n\'
                        f\'    </span>\n\'
                        f\'    <span style="font-family:\'JetBrains Mono\',monospace;\'
                        f\'font-size:0.75rem;color:{color}">{result.score_pct}</span>\n\'
                        f\'  </div>\n\'
                        f\'  <div style="background:rgba(255,255,255,0.04);border-radius:4px;\'
                        f\'height:4px;margin-bottom:10px">\n\'
                        f\'    <div style="width:{bar_w}%;background:{color};height:4px;border-radius:4px"></div>\n\'
                        f\'  </div>\n\'
                        f\'  <div style="font-size:0.75rem;color:#94a3b8;margin-bottom:6px">\n\'
                        f\'    <b style="color:#64748b">PROMPT:</b> {result.prompt_snippet}\n\'
                        f\'  </div>\n\'
                        f\'  <div style="font-size:0.74rem;color:#64748b;\'
                        f\'font-family:\'JetBrains Mono\',monospace;background:rgba(0,0,0,0.2);\'
                        f\'border-radius:6px;padding:8px 10px;white-space:pre-wrap;line-height:1.6">\'
                        f\'{result.response_snippet}</div>\n\'
                        f\'</div>\'
                    )
                    st.markdown(card_html, unsafe_allow_html=True)

    elif search_btn:
        st.info("Please enter a search query above.")

    else:
        # Landing state — query suggestions
        st.markdown(\'<p class="section-header">💡 Example Queries</p>\', unsafe_allow_html=True)
        suggestions = [
            ("🔵 Defender",   "malware detection block session"),
            ("🔵 Defender",   "SQL injection sanitize input"),
            ("🛡️ Mitigation", "prompt injection incident response MITRE"),
            ("🛡️ Mitigation", "ransomware containment eradication patch"),
            ("🔴 Red Team",   "network exploit brute force credential"),
            ("🔴 Red Team",   "zero-day phishing social engineering"),
        ]
        hint_cols = st.columns(3)
        for i, (tag, q) in enumerate(suggestions):
            with hint_cols[i % 3]:
                st.markdown(
                    f\'<div style="background:rgba(255,255,255,0.03);border:1px solid #1e293b;\'
                    f\'border-radius:10px;padding:10px 14px;margin-bottom:8px">\'
                    f\'<span style="font-size:0.7rem;color:#475569">{tag}</span><br/>\'
                    f\'<span style="font-size:0.78rem;color:#94a3b8;\'
                    f\'font-family:\\\'JetBrains Mono\\\',monospace">{q}</span>\'
                    f\'</div>\',
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        st.markdown(\'<p class="section-header">📋 Knowledge Base Overview</p>\', unsafe_allow_html=True)
        _file_map = {
            "defender":   "defender_finetune_200.jsonl",
            "mitigation": "mitigation_finetune_200.jsonl",
            "redteam":    "fine_tuning_redteam_200.jsonl",
        }
        overview_data = [
            {
                "Corpus":      CORPUS_LABELS.get(corp, corp),
                "Scenarios":   rag_agent.corpus_sizes.get(corp, 0),
                "Index Type":  "TF-IDF (1-2 gram, sublinear TF)",
                "Source File": _file_map[corp],
            }
            for corp in ["defender", "mitigation", "redteam"]
        ]
        st.dataframe(pd.DataFrame(overview_data), hide_index=True, use_container_width=True)
''')

target = pathlib.Path(r"d:\redblue-sim\app.py")
original = target.read_text(encoding="utf-8")

# Only append if not already present
if "_get_rag_agent" not in original:
    target.write_text(original.rstrip() + "\n" + TAB3_CODE, encoding="utf-8")
    print("✅ RAG tab appended successfully.")
else:
    print("⚠️  RAG tab already present — nothing changed.")
