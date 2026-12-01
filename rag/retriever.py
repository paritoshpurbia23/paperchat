"""
Step 2 of the RAG pipeline: RETRIEVAL
-------------------------------------
Given a question, find the most relevant chunks. Four strategies are
implemented so they can be compared in the evaluation:

  1. bm25    - sparse / lexical: exact keyword overlap (classic IR)
  2. dense   - semantic: cosine similarity of sentence embeddings
  3. hybrid  - Reciprocal Rank Fusion (RRF) of bm25 + dense
  4. +rerank - a cross-encoder re-scores the hybrid top candidates by reading
               the (question, passage) pair jointly - slower but more accurate
"""

import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from .ingest import Chunk

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"     # ~90 MB, fast on CPU
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"      # ~90 MB

RRF_K = 60  # standard constant from Cormack et al. (2009)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def load_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def load_reranker() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL, device="cpu")


class HybridRetriever:
    def __init__(self, embedder: SentenceTransformer, reranker: CrossEncoder | None = None):
        self.embedder = embedder
        self.reranker = reranker
        self.chunks: list[Chunk] = []

    # ---------- indexing ----------
    def index(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("No text could be extracted from the document(s).")
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        # Normalised embeddings => dot product == cosine similarity.
        self.embeddings = self.embedder.encode(
            [c.text for c in chunks],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    # ---------- individual rankers (return chunk indices, best first) ----------
    def _bm25_ranking(self, query: str) -> np.ndarray:
        return np.argsort(-self.bm25.get_scores(tokenize(query)))

    def _dense_ranking(self, query: str) -> np.ndarray:
        q = self.embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        return np.argsort(-(self.embeddings @ q))

    def _hybrid_ranking(self, query: str) -> np.ndarray:
        """Reciprocal Rank Fusion: score(d) = sum over rankers of 1 / (k + rank(d))."""
        fused = np.zeros(len(self.chunks))
        for ranking in (self._bm25_ranking(query), self._dense_ranking(query)):
            for rank, idx in enumerate(ranking):
                fused[idx] += 1.0 / (RRF_K + rank + 1)
        return np.argsort(-fused)

    # ---------- public API ----------
    def search(
        self,
        query: str,
        k: int = 5,
        mode: str = "hybrid",
        rerank: bool = False,
        n_candidates: int = 20,
    ) -> list[tuple[Chunk, float]]:
        """Return the top-k (chunk, score) pairs for `query`."""
        ranking = {
            "bm25": self._bm25_ranking,
            "dense": self._dense_ranking,
            "hybrid": self._hybrid_ranking,
        }[mode](query)

        if rerank and self.reranker is not None:
            candidates = ranking[:n_candidates]
            scores = self.reranker.predict(
                [(query, self.chunks[i].text) for i in candidates], show_progress_bar=False
            )
            order = np.argsort(-scores)[:k]
            return [(self.chunks[candidates[j]], float(scores[j])) for j in order]

        # Without re-ranking, report a rank-based score (1.0 = best).
        top = ranking[:k]
        return [(self.chunks[i], 1.0 / (r + 1)) for r, i in enumerate(top)]
