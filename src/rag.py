"""RAG retrieval layer: chunk policies, embed, index in FAISS, and search.

Embeddings use TF-IDF followed by truncated SVD (LSA), L2-normalised, and stored
in a FAISS inner-product index (cosine similarity). This runs fully offline.
If `sentence-transformers` is installed and a model is reachable, set
EMBEDDING_BACKEND=sbert to use dense neural embeddings instead.
"""
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import faiss
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (MODEL_DIR, POLICY_FILES, QA_PAIRS_JSON, TICKETS_CSV)

import json

INDEX_PATH = MODEL_DIR / "faiss.index"
META_PATH = MODEL_DIR / "rag_meta.joblib"
SECTION_RE = re.compile(r"^(\d+)\.\s+([A-Z][A-Z0-9 &/\-]+(?:\s*\(.*\))?)$")
SUBSECTION_RE = re.compile(r"^\s*(\d+\.\d+)\s+(.*)$")


@dataclass
class Chunk:
    """A retrievable unit of knowledge with provenance metadata."""
    text: str
    source: str            # file or dataset name
    kind: str              # policy | ticket | qa
    reference: str         # e.g. "Fraud Handling Policy §5"
    extra: Dict = field(default_factory=dict)


def _policy_title(lines: List[str], filename: str) -> str:
    title = lines[0].strip().title() if lines else filename
    return title.replace("Kyc", "KYC").replace("Aml", "AML")


def chunk_policy_file(path) -> List[Chunk]:
    """Split a policy file into one chunk per numbered section.

    Each chunk is prefixed with the policy and section titles so retrieval keeps
    context (e.g. 'Fraud Handling Policy | Risk Classification').
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    title = _policy_title(lines, path.name)
    short_title = re.split(r"\s+[—-]\s+", title)[0]
    chunks, section_no, section_name, buffer = [], None, "", []

    def flush():
        if section_no and buffer:
            body = "\n".join(buffer).strip()
            chunks.append(Chunk(
                text=f"{short_title} | {section_name}\n{body}",
                source=path.name, kind="policy",
                reference=f"{short_title} §{section_no}",
                extra={"section_name": section_name, "section_no": section_no}))

    for line in lines[1:]:
        match = SECTION_RE.match(line.strip())
        if match:
            flush()
            section_no, section_name, buffer = match.group(1), match.group(2).title(), []
        elif section_no:
            buffer.append(line)
    flush()
    return chunks


def load_policy_chunks() -> List[Chunk]:
    chunks: List[Chunk] = []
    for path in POLICY_FILES:
        chunks.extend(chunk_policy_file(path))
    return chunks


def load_ticket_chunks() -> List[Chunk]:
    """One chunk per unique (query, resolution-template) from historical tickets."""
    tickets = pd.read_csv(TICKETS_CSV)
    tickets["resolution_clean"] = tickets["resolution_text"].str.replace(
        r"#TKT\d+|Ref #\w+", "", regex=True)
    tickets["query_clean"] = tickets["query_text"].str.replace(
        r" on \d{2}-\w{3}-\d{4}", "", regex=True)
    unique = tickets.drop_duplicates(subset=["query_clean", "resolution_clean"])
    chunks = []
    for row in unique.itertuples():
        chunks.append(Chunk(
            text=f"{row.query_clean}",
            source="01_support_tickets.csv", kind="ticket",
            reference=f"Past ticket {row.ticket_id}",
            extra={"category": row.category, "risk_level": row.risk_level,
                   "resolution": row.resolution_clean,
                   "escalated": row.escalated}))
    return chunks


def load_qa_chunks() -> List[Chunk]:
    with open(QA_PAIRS_JSON, encoding="utf-8") as handle:
        pairs = json.load(handle)
    return [Chunk(text=p["question"], source="04_qa_pairs.json", kind="qa",
                  reference=f"{p['id']} ({p['policy_ref']})",
                  extra={"answer": p["answer"], "risk_level": p["risk_level"],
                         "suggested_action": p["suggested_action"],
                         "category": p["category"], "qa_id": p["id"]})
            for p in pairs]


class Embedder:
    """TF-IDF + LSA embedder (offline) with an optional SBERT backend."""

    def __init__(self, n_components: int = 128):
        self.backend = os.getenv("EMBEDDING_BACKEND", "lsa")
        self.n_components = n_components
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                          stop_words="english", min_df=1)
        self.svd = None
        self.sbert = None

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        if self.backend == "sbert":
            from sentence_transformers import SentenceTransformer
            self.sbert = SentenceTransformer("all-MiniLM-L6-v2")
            vectors = self.sbert.encode(texts, normalize_embeddings=True)
            return vectors.astype("float32")
        matrix = self.vectorizer.fit_transform(texts)
        k = max(2, min(self.n_components, matrix.shape[0] - 1, matrix.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=42)
        return self._normalise(self.svd.fit_transform(matrix))

    def transform(self, texts: List[str]) -> np.ndarray:
        if self.sbert is not None:
            return self.sbert.encode(texts, normalize_embeddings=True).astype("float32")
        return self._normalise(self.svd.transform(self.vectorizer.transform(texts)))

    @staticmethod
    def _normalise(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).astype("float32")


class KnowledgeBase:
    """FAISS-backed store holding policy, ticket and QA chunks."""

    def __init__(self):
        self.embedder = Embedder()
        self.chunks: List[Chunk] = []
        self.index = None
        self.sparse_matrix = None  # TF-IDF vectors for the lexical half of hybrid search

    def build(self) -> None:
        self.chunks = load_policy_chunks() + load_ticket_chunks() + load_qa_chunks()
        vectors = self.embedder.fit_transform([c.text for c in self.chunks])
        if self.embedder.backend != "sbert":
            self.sparse_matrix = self.embedder.vectorizer.transform([c.text for c in self.chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def save(self) -> None:
        MODEL_DIR.mkdir(exist_ok=True)
        faiss.write_index(self.index, str(INDEX_PATH))
        joblib.dump({"chunks": self.chunks, "embedder": self.embedder,
                     "sparse_matrix": self.sparse_matrix}, META_PATH)

    @classmethod
    def load(cls) -> "KnowledgeBase":
        try:
            meta = joblib.load(META_PATH)
            kb = cls()
            kb.chunks, kb.embedder = meta["chunks"], meta["embedder"]
            kb.sparse_matrix = meta.get("sparse_matrix")
            kb.index = faiss.read_index(str(INDEX_PATH))
            return kb
        except (FileNotFoundError, RuntimeError) as err:
            raise RuntimeError("Knowledge base missing. Run `python train.py` first.") from err

    def search(self, query: str, kind: str, top_k: int = 3,
               min_score: float = 0.0, exclude_qa_ids: Optional[Set[str]] = None,
               sources: Optional[Set[str]] = None) -> List[Dict]:
        """Return top-k chunks of a given kind with cosine scores.

        `exclude_qa_ids` enables leave-one-out evaluation; `sources` restricts
        results to specific files (e.g. only the fraud policy).
        """
        vector = self.embedder.transform([query])
        scores, ids = self.index.search(vector, len(self.chunks))
        results = []
        dense = dict(zip(ids[0], scores[0]))
        if self.sparse_matrix is not None:
            # Hybrid score: average of semantic (LSA via FAISS) and lexical (TF-IDF) cosine.
            lexical = (self.sparse_matrix @ self.embedder.vectorizer.transform([query]).T).toarray().ravel()
            dense = {i: 0.5 * dense[i] + 0.5 * float(lexical[i]) for i in dense}
        ranked = sorted(dense.items(), key=lambda pair: pair[1], reverse=True)
        for idx, score in ranked:
            chunk = self.chunks[idx]
            if chunk.kind != kind or score < min_score:
                continue
            if exclude_qa_ids and chunk.extra.get("qa_id") in exclude_qa_ids:
                continue
            if sources and chunk.source not in sources:
                continue
            results.append({"score": float(score), "text": chunk.text,
                            "reference": chunk.reference, "source": chunk.source,
                            **chunk.extra})
            if len(results) >= top_k:
                break
        return results
