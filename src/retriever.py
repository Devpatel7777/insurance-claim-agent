"""Hybrid Policy Retriever combining BM25 lexical search, ChromaDB dense vectors, and RRF."""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from collections import Counter
import math
from pathlib import Path
import re
import time
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "my", "of", "on",
    "or", "that", "the", "this", "to", "under", "was", "what", "when",
    "which", "who", "with", "you", "your",
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


class HybridPolicyRetriever:
    """In-memory Chroma + BM25 policy retriever with configurable mode and refusal guard."""

    def __init__(
        self,
        policy_dir: str | Path,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        chunk_size: int = 650,
        chunk_overlap: int = 120,
    ) -> None:
        self.policy_dir = Path(policy_dir)
        self.chunks = self._load_and_split(chunk_size, chunk_overlap)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
        )
        self.vector_store = Chroma.from_documents(
            documents=self.chunks,
            embedding=self.embeddings,
            collection_name="insurance_policies_hybrid",
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._build_bm25_index()

    def _load_and_split(self, chunk_size: int, chunk_overlap: int) -> list[Document]:
        docs: list[Document] = []
        for pdf_path in sorted(self.policy_dir.glob("*.pdf")):
            reader = PdfReader(str(pdf_path))
            for page_no, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    docs.append(
                        Document(
                            page_content=txt,
                            metadata={"source": pdf_path.name, "page": page_no},
                        )
                    )
        if not docs:
            raise ValueError(f"No readable policy PDFs found in {self.policy_dir}")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\nClause ", "\n\n", "\n", ". ", " "],
        )
        chunks = splitter.split_documents(docs)
        for idx, ch in enumerate(chunks):
            ch.metadata["chunk_id"] = idx
        return chunks

    def _build_bm25_index(self) -> None:
        self._doc_tokens = [_tokenize(c.page_content) for c in self.chunks]
        self._doc_lens = [len(t) for t in self._doc_tokens]
        self._avg_dl = sum(self._doc_lens) / max(1, len(self._doc_lens))
        self._tf = [Counter(toks) for toks in self._doc_tokens]
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n_docs = len(self.chunks)
        self._idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
        q_tokens = _tokenize(query)
        scores: dict[int, float] = {}
        for idx, tf in enumerate(self._tf):
            dl = self._doc_lens[idx] or 1
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                f = tf[term]
                idf = self._idf.get(term, 0.0)
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._avg_dl))
            scores[idx] = score
        return scores

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        mode: str = "hybrid",
        min_dense_similarity: float = 0.52,
    ) -> tuple[list[dict[str, Any]], float]:
        """Return grounded policy hits (empty if query lacks policy evidence) and latency in ms."""
        t0 = time.perf_counter()
        n = len(self.chunks)
        dense_hits = self.vector_store.similarity_search_with_score(query, k=n)
        dense_sim_by_id: dict[int, float] = {}
        dense_rank: dict[int, int] = {}
        for rank, (doc, dist) in enumerate(dense_hits, start=1):
            cid = int(doc.metadata["chunk_id"])
            dense_sim_by_id[cid] = max(0.0, min(1.0, 1.0 - float(dist)))
            dense_rank[cid] = rank

        bm25_map = self._bm25_scores(query)
        bm25_sorted = sorted(bm25_map.items(), key=lambda x: x[1], reverse=True)
        bm25_rank = {cid: rank for rank, (cid, _) in enumerate(bm25_sorted, start=1)}

        scored: list[tuple[int, float]] = []
        for cid in range(n):
            if mode == "vector":
                sc = dense_sim_by_id.get(cid, 0.0)
            elif mode == "bm25":
                sc = bm25_map.get(cid, 0.0)
            else:
                # Reciprocal Rank Fusion (RRF) balances exact clause keywords + semantic meaning
                sc = 1.0 / (60.0 + dense_rank.get(cid, n)) + 1.0 / (60.0 + bm25_rank.get(cid, n))
            scored.append((cid, sc))

        scored.sort(key=lambda x: x[1], reverse=True)
        top_dense = max(dense_sim_by_id.values(), default=0.0)
        top_bm25 = max(bm25_map.values(), default=0.0)
        min_bm25 = 4.5 if min_dense_similarity >= 0.45 else 1.2

        # Calibrated grounding guardrail: reject off-topic queries even if they borrow plan names
        if mode == "bm25" and top_bm25 < min_bm25:
            return [], round((time.perf_counter() - t0) * 1000, 2)
        if mode == "vector" and top_dense < min_dense_similarity:
            return [], round((time.perf_counter() - t0) * 1000, 2)
        if mode == "hybrid" and (top_dense < min_dense_similarity and top_bm25 < min_bm25):
            return [], round((time.perf_counter() - t0) * 1000, 2)

        results: list[dict[str, Any]] = []
        for cid, sc in scored[:top_k]:
            chunk = self.chunks[cid]
            dense_sim = dense_sim_by_id.get(cid, 0.0)
            bm25_sc = bm25_map.get(cid, 0.0)
            if dense_sim < min_dense_similarity and bm25_sc < min_bm25:
                continue
            results.append({
                "chunk_id": cid,
                "source": chunk.metadata["source"],
                "page": chunk.metadata["page"],
                "dense_similarity": round(dense_sim, 4),
                "bm25_score": round(bm25_sc, 4),
                "fusion_score": round(sc, 5),
                "excerpt": chunk.page_content,
            })

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return results, latency_ms
