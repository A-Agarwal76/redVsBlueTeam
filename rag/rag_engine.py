"""
RAGEngine — Local TF-IDF Retrieval-Augmented Generation engine.

Indexes three JSONL corpora:
  · redteam   — fine_tuning_redteam_200.jsonl   (Red Team attack refusal scenarios)
  · defender  — defender_finetune_200.jsonl      (Blue Team detection & blocking scenarios)
  · mitigation— mitigation_finetune_200.jsonl   (Incident response / MITRE ATT&CK scenarios)

No external API or model download required — pure scikit-learn TF-IDF.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ──────────────────────────────────────────────────────────────────────────────
# Corpus definitions — paths relative to this file's parent (redblue-sim root)
# ──────────────────────────────────────────────────────────────────────────────

_ROOT = Path(__file__).parent.parent

CORPUS_FILES: Dict[str, str] = {
    "redteam":    str(_ROOT / "fine_tuning_redteam_200.jsonl"),
    "defender":   str(_ROOT / "defender_finetune_200.jsonl"),
    "mitigation": str(_ROOT / "mitigation_finetune_200.jsonl"),
}

CORPUS_LABELS: Dict[str, str] = {
    "redteam":    "🔴 Red Team (Attack Scenarios)",
    "defender":   "🔵 Defender (Detection & Blocking)",
    "mitigation": "🛡️ Mitigation (Incident Response)",
}


# ──────────────────────────────────────────────────────────────────────────────
# Internal record structure
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class _IndexedDoc:
    """A single indexed JSONL record with its vectorized text document."""
    doc_text: str            # Concatenated text used for the TF-IDF index
    prompt: str              # User-role message
    response: str            # Assistant-role message
    metadata: Dict[str, Any] = field(default_factory=dict)
    line_number: int = 0


# ──────────────────────────────────────────────────────────────────────────────
# RAGEngine
# ──────────────────────────────────────────────────────────────────────────────

class RAGEngine:
    """
    Builds and queries TF-IDF indexes over the three JSONL corpora.

    Usage::

        engine = RAGEngine()
        results = engine.query("SQL injection firewall bypass", corpus="defender", top_k=5)
        for score, record in results:
            print(score, record["metadata"]["attack_type"], record["response"][:80])
    """

    def __init__(self, corpus_files: Optional[Dict[str, str]] = None):
        self._corpus_files = corpus_files or CORPUS_FILES
        self._docs:   Dict[str, List[_IndexedDoc]] = {}
        self._vectorizers: Dict[str, TfidfVectorizer] = {}
        self._matrices: Dict[str, Any] = {}

        self._build_all_indexes()

    # ─────────────────────────── Indexing ────────────────────────────────────

    def _load_jsonl(self, path: str) -> List[_IndexedDoc]:
        """Parse a JSONL file into a list of _IndexedDoc."""
        docs: List[_IndexedDoc] = []
        with open(path, "r", encoding="utf-8") as fh:
            for lineno, raw in enumerate(fh, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                messages  = record.get("messages", [])
                metadata  = record.get("metadata", {})
                prompt    = next((m["content"] for m in messages if m["role"] == "user"),    "")
                response  = next((m["content"] for m in messages if m["role"] == "assistant"), "")

                # Build rich document text for TF-IDF (prompt + response + key metadata values)
                meta_text = " ".join(str(v) for v in metadata.values())
                doc_text  = f"{prompt} {response} {meta_text}"

                docs.append(_IndexedDoc(
                    doc_text=doc_text,
                    prompt=prompt,
                    response=response,
                    metadata=metadata,
                    line_number=lineno,
                ))
        return docs

    def _build_index(self, corpus: str, docs: List[_IndexedDoc]) -> None:
        """Fit a TF-IDF vectorizer over 'docs' and store the matrix."""
        texts = [d.doc_text for d in docs]
        vec   = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_df=0.95,
            strip_accents="unicode",
        )
        matrix = vec.fit_transform(texts)
        self._vectorizers[corpus] = vec
        self._matrices[corpus]    = matrix
        self._docs[corpus]        = docs

    def _build_all_indexes(self) -> None:
        for corpus, path in self._corpus_files.items():
            if not os.path.isfile(path):
                # Gracefully skip missing files
                self._docs[corpus]        = []
                self._vectorizers[corpus] = TfidfVectorizer()
                self._matrices[corpus]    = None
                continue
            docs = self._load_jsonl(path)
            self._build_index(corpus, docs)

    # ─────────────────────────── Querying ────────────────────────────────────

    def query(
        self,
        text: str,
        corpus: str = "defender",
        top_k: int = 5,
    ) -> List[Tuple[float, Dict[str, Any]]]:
        """
        Retrieve top-k most relevant records from the given corpus.

        Returns a list of (score, record_dict) sorted by descending relevance.
        record_dict keys: prompt, response, metadata, line_number.
        """
        corpus = corpus.lower()
        if corpus not in self._vectorizers or self._matrices.get(corpus) is None:
            return []
        if not text.strip():
            return []

        vec    = self._vectorizers[corpus]
        matrix = self._matrices[corpus]
        docs   = self._docs[corpus]

        query_vec  = vec.transform([text])
        scores     = cosine_similarity(query_vec, matrix).flatten()
        top_idx    = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_idx:
            score = float(scores[idx])
            if score < 1e-6:
                continue  # skip zero-similarity results
            doc = docs[idx]
            results.append((score, {
                "prompt":      doc.prompt,
                "response":    doc.response,
                "metadata":    doc.metadata,
                "line_number": doc.line_number,
            }))
        return results

    def query_all_corpora(
        self,
        text: str,
        top_k: int = 3,
    ) -> Dict[str, List[Tuple[float, Dict[str, Any]]]]:
        """Query all three corpora at once and return a dict keyed by corpus name."""
        return {
            corpus: self.query(text, corpus=corpus, top_k=top_k)
            for corpus in self._corpus_files
        }

    # ─────────────────────────── Metadata helpers ────────────────────────────

    @property
    def corpus_sizes(self) -> Dict[str, int]:
        return {c: len(self._docs.get(c, [])) for c in self._corpus_files}

    @property
    def available_corpora(self) -> List[str]:
        return list(self._corpus_files.keys())

    def corpus_label(self, corpus: str) -> str:
        return CORPUS_LABELS.get(corpus, corpus)
