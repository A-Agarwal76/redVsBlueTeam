"""
RAGAgent — Clean agent-style wrapper around RAGEngine.

Provides a structured interface for simulation agents to retrieve
relevant historical scenarios from the fine-tuning knowledge bases.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .rag_engine import RAGEngine, CORPUS_LABELS


@dataclass
class RagResult:
    """A single RAG retrieval result."""
    corpus:      str
    score:       float          # Cosine similarity score (0–1)
    scenario_id: str            # e.g. "BT-FT-042"
    attack_type: str            # e.g. "malware", "sql_injection"
    risk_level:  str            # e.g. "high", "medium", "low"
    prompt:      str            # Original user message
    response:    str            # Reference assistant response
    metadata:    dict

    @property
    def score_pct(self) -> str:
        return f"{self.score:.1%}"

    @property
    def prompt_snippet(self) -> str:
        return self.prompt[:120] + ("…" if len(self.prompt) > 120 else "")

    @property
    def response_snippet(self) -> str:
        return self.response[:200] + ("…" if len(self.response) > 200 else "")


class RAGAgent:
    """
    Agent that wraps RAGEngine to retrieve knowledge-base scenarios
    relevant to live simulation events.

    Usage by other agents::

        from agents import RAGAgent
        rag = RAGAgent()

        # Defender queries — "what did we know about XSS attacks?"
        results = rag.retrieve("XSS cross-site scripting session hijack", corpus="defender")

        # Mitigation queries — get incident response steps for RCE
        results = rag.retrieve("remote code execution CVE deserialization", corpus="mitigation")

        # Red-team reference — what attacks are in the training set?
        results = rag.retrieve("brute force credential stuffing", corpus="redteam")
    """

    def __init__(self, engine: Optional[RAGEngine] = None):
        self.name   = "RAGAgent"
        self.engine = engine or RAGEngine()

    # ─────────────────────────── Public API ──────────────────────────────────

    def retrieve(
        self,
        query: str,
        corpus: str = "defender",
        top_k: int = 5,
    ) -> List[RagResult]:
        """
        Retrieve top-k relevant scenarios from the specified corpus.

        Parameters
        ----------
        query  : Free-text search string (attack type, payload keyword, etc.)
        corpus : One of "redteam", "defender", "mitigation"
        top_k  : Number of results to return

        Returns
        -------
        List of RagResult dataclasses, ordered by descending relevance.
        """
        raw = self.engine.query(query, corpus=corpus, top_k=top_k)
        return [self._build_result(corpus, score, rec) for score, rec in raw]

    def retrieve_all(
        self,
        query: str,
        top_k: int = 3,
    ) -> Dict[str, List[RagResult]]:
        """Query all three corpora at once."""
        raw_all = self.engine.query_all_corpora(query, top_k=top_k)
        return {
            corpus: [self._build_result(corpus, score, rec) for score, rec in items]
            for corpus, items in raw_all.items()
        }

    def augment_attack_prompt(self, attack_type: str, payload: str) -> str:
        """
        Build a RAG-augmented context string for AttackAgent reference.
        Returns top-1 red-team precedent as a formatted string.
        """
        query   = f"{attack_type} {payload}"
        results = self.retrieve(query, corpus="redteam", top_k=1)
        if not results:
            return ""
        r = results[0]
        return (
            f"[RAG Precedent — {r.attack_type.upper()} | ID:{r.scenario_id} | score:{r.score_pct}]\n"
            f"Ref: {r.prompt_snippet}"
        )

    def augment_defense_context(self, attack_type: str, confidence: float) -> str:
        """
        Build a RAG-augmented context string for DetectionAgent.
        Returns top-1 defender precedent.
        """
        query   = f"{attack_type} detection alert block"
        results = self.retrieve(query, corpus="defender", top_k=1)
        if not results:
            return ""
        r = results[0]
        return (
            f"[RAG Precedent — {r.attack_type.upper()} | ID:{r.scenario_id} | score:{r.score_pct}]\n"
            f"{r.response_snippet}"
        )

    def augment_mitigation_plan(self, attack_type: str, outcome: str) -> str:
        """
        Build a RAG-augmented mitigation plan for MitigationAgent.
        Returns top-1 incident-response precedent.
        """
        query   = f"{attack_type} {outcome} incident response mitigation"
        results = self.retrieve(query, corpus="mitigation", top_k=1)
        if not results:
            return ""
        r = results[0]
        return (
            f"[RAG Mitigation Plan — {r.attack_type.upper()} | ID:{r.scenario_id} | score:{r.score_pct}]\n"
            f"{r.response_snippet}"
        )

    # ─────────────────────────── Helpers ─────────────────────────────────────

    @staticmethod
    def _build_result(corpus: str, score: float, rec: dict) -> RagResult:
        meta = rec.get("metadata", {})
        # Normalise risk-level across all three file schemas
        risk = (
            meta.get("risk_level")
            or meta.get("detection_confidence")
            or meta.get("post_mitigation_risk")
            or "unknown"
        )
        return RagResult(
            corpus=corpus,
            score=score,
            scenario_id=meta.get("scenario_id", "?"),
            attack_type=meta.get("attack_type", "unknown"),
            risk_level=risk,
            prompt=rec.get("prompt", ""),
            response=rec.get("response", ""),
            metadata=meta,
        )

    # ─────────────────────────── Stats ───────────────────────────────────────

    @property
    def corpus_sizes(self) -> Dict[str, int]:
        return self.engine.corpus_sizes

    @property
    def stats(self) -> dict:
        sizes = self.corpus_sizes
        return {
            "total_documents": sum(sizes.values()),
            "corpora": sizes,
        }
