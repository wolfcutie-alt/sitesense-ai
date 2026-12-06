"""Hybrid retrieval over the site standards manual.

  sparse : BM25 (implemented from scratch - exact keyword matches, codes like "RCD", numbers)
  dense  : LSA embeddings (TF-IDF -> TruncatedSVD) fitted on manual + report corpus, so the
           space learns that "digger" ~ "excavator", "gib" ~ "plasterboard" from co-occurrence.
           Swappable for a sentence-transformer via the `Embedder` protocol.
  fusion : Reciprocal Rank Fusion (RRF) - robust, needs no score normalisation or tuning.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .text import normalise, tokenize


@dataclass
class Chunk:
    chunk_id: str
    doc_title: str
    section: str
    text: str

    @property
    def source(self) -> str:
        return f"{self.doc_title} > {self.section}"


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def load_chunks(kb_dir: Path) -> list[Chunk]:
    """Structure-aware chunking: one chunk per '## ' section, prefixed with the doc title.

    Sections in policy manuals are self-contained, so heading-based chunks beat fixed-size
    windows here (no answers split across chunk boundaries, clean citations).
    """
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title = lines[0].lstrip("# ").strip()
        section, buf = None, []

        def flush():
            if section and buf:
                body = " ".join(l.strip() for l in buf if l.strip() and not l.startswith(">"))
                chunks.append(Chunk(f"{path.stem}#{slugify(section)}", title, section, body))

        for line in lines[1:]:
            if line.startswith("## "):
                flush()
                section, buf = line[3:].strip(), []
            else:
                buf.append(line)
        flush()
    return chunks


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.doc_len = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = self.doc_len.mean()
        self.tf = [Counter(d) for d in docs]
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
            for t in query:
                if t in tf:
                    out[i] += self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm)
        return out


class Embedder(Protocol):
    def fit(self, corpus: list[str]) -> "Embedder": ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class LSAEmbedder:
    """Latent Semantic Analysis embeddings - zero downloads, CPU-only, ~1 ms per query."""

    def __init__(self, dim: int = 160, seed: int = 42):
        self.vec = TfidfVectorizer(preprocessor=normalise, tokenizer=tokenize, token_pattern=None,
                                   ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=dim, random_state=seed)

    def fit(self, corpus: list[str]) -> "LSAEmbedder":
        x = self.vec.fit_transform(corpus)
        self.svd.n_components = min(self.svd.n_components, x.shape[1] - 1, x.shape[0] - 1)
        self.svd.fit(x)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return normalize(self.svd.transform(self.vec.transform(texts)))


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], extra_corpus: list[str] | None = None,
                 embedder: Embedder | None = None):
        self.chunks = chunks
        texts = [f"{c.doc_title} {c.section} {c.text}" for c in chunks]
        self.bm25 = BM25([tokenize(t) for t in texts])
        # Chunks are repeated so the manual's vocabulary is not drowned out by thousands of reports.
        corpus = texts * 20 + list(extra_corpus or [])
        self.embedder = (embedder or LSAEmbedder()).fit(corpus)
        self.chunk_emb = self.embedder.encode(texts)

    def search(self, query: str, k: int = 4, mode: str = "hybrid") -> list[dict]:
        sparse = self.bm25.scores(tokenize(query))
        dense = self.chunk_emb @ self.embedder.encode([query])[0]
        sparse_rank = list(np.argsort(-sparse))
        dense_rank = list(np.argsort(-dense))
        if mode == "bm25":
            order = sparse_rank
            score = {i: float(sparse[i]) for i in order}
        elif mode == "dense":
            order = dense_rank
            score = {i: float(dense[i]) for i in order}
        else:
            score = rrf([sparse_rank, dense_rank])
            order = sorted(score, key=lambda i: -score[i])
        return [{
            "chunk_id": self.chunks[i].chunk_id,
            "source": self.chunks[i].source,
            "text": self.chunks[i].text,
            "score": round(score[i], 4),
            "bm25": round(float(sparse[i]), 3),
            "dense": round(float(dense[i]), 3),
        } for i in order[:k]]


def retrieval_metrics(retriever: HybridRetriever, qa: list[dict], mode: str, k: int = 3) -> dict:
    hits1 = hitsk = rr = 0.0
    for item in qa:
        ids = [r["chunk_id"] for r in retriever.search(item["question"], k=10, mode=mode)]
        rel = set(item["relevant"])
        hits1 += ids[0] in rel
        hitsk += any(i in rel for i in ids[:k])
        rank = next((n + 1 for n, i in enumerate(ids) if i in rel), None)
        rr += 1.0 / rank if rank else 0.0
    n = len(qa)
    return {"recall@1": round(hits1 / n, 3), f"recall@{k}": round(hitsk / n, 3), "mrr@10": round(rr / n, 3)}
