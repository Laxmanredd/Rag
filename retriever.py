"""
Retriever — hybrid search (dense + BM25 sparse), score fusion,
cross-encoder reranking, and relevance threshold filtering.
"""

import logging
import time
from typing import List, Dict, Any, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

from exceptions import (
    EmptyQueryError,
    NoRelevantChunksError,
    RerankerError,
    VectorStoreError,
)

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

import os as _os
_LOCAL_EMBED = "./models/all-MiniLM-L6-v2"
_LOCAL_RERANK = "./models/ms-marco-MiniLM-L-6-v2"
EMBED_MODEL_NAME = _LOCAL_EMBED if _os.path.exists(_LOCAL_EMBED) else "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = _LOCAL_RERANK if _os.path.exists(_LOCAL_RERANK) else "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_DENSE = 15       # candidates from dense search
TOP_K_SPARSE = 15      # candidates from BM25
TOP_K_FINAL = 5        # chunks sent to synthesizer after reranking
RELEVANCE_THRESHOLD = 0.0   # reranker score minimum (cross-encoder is unbounded)
ALPHA = 0.6            # weight for dense score in hybrid fusion (1-ALPHA for BM25)


class Retriever:
    def __init__(self, indexer):
        """
        indexer: Indexer instance — shares the ChromaDB collection and BM25 state.
        """
        logger.info("Initializing Retriever...")
        self.indexer = indexer
        self.embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        try:
            self.reranker = CrossEncoder(RERANKER_MODEL_NAME, max_length=512)
            self._reranker_available = True
        except Exception as e:
            logger.warning(f"Reranker failed to load: {e}. Dense-only mode active.")
            self._reranker_available = False
        logger.info("Retriever ready.")

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(self, query: str) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        """
        Full retrieval pipeline: validate → hybrid search → rerank → filter.

        Returns:
            chunks   : list of top-K chunk dicts with text, metadata, scores
            timings  : latency breakdown dict (ms)
        """
        query = query.strip()
        if not query:
            raise EmptyQueryError()

        timings: Dict[str, float] = {}

        # 1. Dense retrieval
        t0 = time.perf_counter()
        dense_results = self._dense_search(query)
        timings["dense_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # 2. Sparse retrieval (BM25)
        t0 = time.perf_counter()
        sparse_results = self._sparse_search(query)
        timings["sparse_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # 3. Hybrid fusion
        t0 = time.perf_counter()
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results)
        timings["fusion_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        if not fused:
            raise NoRelevantChunksError(query)

        # 4. Reranking
        t0 = time.perf_counter()
        reranked = self._rerank(query, fused)
        timings["rerank_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # 5. Top-K final selection
        final = reranked[:TOP_K_FINAL]

        if not final:
            raise NoRelevantChunksError(query)

        logger.info(
            f"Retrieved {len(final)} chunks | "
            f"dense={timings['dense_ms']}ms sparse={timings['sparse_ms']}ms "
            f"rerank={timings['rerank_ms']}ms"
        )
        return final, timings

    # ── Dense Search ──────────────────────────────────────────────────────────

    def _dense_search(self, query: str) -> List[Dict[str, Any]]:
        try:
            query_embedding = self.embed_model.encode(
                query, show_progress_bar=False
            ).tolist()
            results = self.indexer.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(TOP_K_DENSE, self._collection_size()),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            raise VectorStoreError("query", str(e))

        chunks = []
        if not results["ids"] or not results["ids"][0]:
            return chunks

        for id_, doc, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # ChromaDB cosine distance → similarity score
            similarity = 1 - dist
            chunks.append({
                "id": id_,
                "text": doc,
                "metadata": meta,
                "dense_score": float(similarity),
            })
        return chunks

    # ── Sparse Search (BM25) ──────────────────────────────────────────────────

    def _sparse_search(self, query: str) -> List[Dict[str, Any]]:
        if self.indexer.bm25 is None or not self.indexer.bm25_chunks:
            return []

        tokenized_query = query.lower().split()
        scores = self.indexer.bm25.get_scores(tokenized_query)

        # Normalize BM25 scores to [0, 1]
        max_score = scores.max() if scores.max() > 0 else 1.0
        norm_scores = scores / max_score

        # Take top-K indices
        top_indices = np.argsort(norm_scores)[::-1][:TOP_K_SPARSE]

        chunks = []
        for idx in top_indices:
            if norm_scores[idx] > 0:
                chunk = dict(self.indexer.bm25_chunks[idx])
                chunk["sparse_score"] = float(norm_scores[idx])
                chunks.append(chunk)
        return chunks

    # ── Reciprocal Rank Fusion ────────────────────────────────────────────────

    def _reciprocal_rank_fusion(
        self,
        dense: List[Dict[str, Any]],
        sparse: List[Dict[str, Any]],
        k: int = 60,
    ) -> List[Dict[str, Any]]:
        """
        RRF combines ranked lists without requiring score normalization.
        Score(d) = Σ 1 / (k + rank_i(d))
        """
        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict[str, Any]] = {}

        for rank, chunk in enumerate(dense, start=1):
            cid = chunk["id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + ALPHA / (k + rank)
            chunk_map[cid] = chunk

        for rank, chunk in enumerate(sparse, start=1):
            cid = chunk["id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + (1 - ALPHA) / (k + rank)
            if cid not in chunk_map:
                chunk_map[cid] = chunk

        sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)
        fused = []
        for cid in sorted_ids:
            chunk = dict(chunk_map[cid])
            chunk["rrf_score"] = round(rrf_scores[cid], 6)
            fused.append(chunk)

        return fused

    # ── Cross-Encoder Reranking ───────────────────────────────────────────────

    def _rerank(self, query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self._reranker_available:
            # Graceful degradation — sort by RRF score
            return sorted(chunks, key=lambda c: c.get("rrf_score", 0), reverse=True)

        try:
            pairs = [[query, c["text"]] for c in chunks]
            scores = self.reranker.predict(pairs, show_progress_bar=False)
        except Exception as e:
            raise RerankerError(str(e))

        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = float(score)

        reranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)
        return reranked

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _collection_size(self) -> int:
        try:
            return self.indexer.collection.count()
        except Exception:
            return TOP_K_DENSE
