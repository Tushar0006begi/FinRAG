"""Hybrid retrieval: BM25 (lexical) + vector similarity (TF-IDF by default), fused with
Reciprocal Rank Fusion. The dense backend is pluggable, so a neural embedding model can
replace TF-IDF without touching the rest of the system."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .chunking import Chunk

STOPWORDS = set("""a an the of for to in on at by from as and or but if is are was were be been being it its this that
these those what which who whom how much many do does did i me my we you your can could should would will
there their with under about into than then so not no any when why where have has had am""".split())


# Domain synonym expansion: appends the vocabulary the documents actually use when a user words
# the question differently. Cheap stand-in for neural embeddings (which need a model download).
QUERY_EXPANSIONS: list[tuple[re.Pattern, str]] = [(re.compile(p, re.I), e) for p, e in [
    (r"not covered|\bcovered\b|doesn'?t cover|excluded|not pay for|won'?t pay", "exclusions"),
    (r"qualif\w*|eligible|allowed|instruments?|reduce (?:my )?taxable", "eligible investments section 80C deduction"),
    (r"rainy day|keep aside|safety net|contingency", "emergency fund"),
    (r"cancel\w*|money back|refund", "free look period"),
    (r"nominee|death benefit|payout on death|if i die", "sum assured term insurance"),
    (r"costlier room|upgrade[d]? room|hospital room", "room rent proportionate deduction"),
    (r"hid(?:e|ing) |conceal\w*|not (?:tell|disclose)", "disclosure pre-existing"),
    (r"existing (?:illness|disease|condition)", "pre-existing waiting period"),
    (r"after (?:five|5) years|reject\w* (?:my )?claim", "moratorium"),
    (r"out of pocket|pay (?:a )?(?:fixed )?percent", "co-payment"),
    (r"add-?ons?", "riders"),
]]


def expand_query(q: str) -> str:
    extra = [e for rx, e in QUERY_EXPANSIONS if rx.search(q)]
    return q + " " + " ".join(extra) if extra else q


def stem(t: str) -> str:
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    if len(t) > 5 and t.endswith("ing"):
        return t[:-3]
    if len(t) > 4 and t.endswith("ed"):
        return t[:-2]
    return t


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs: list[list[str]]) -> "BM25":
        self.n = len(docs)
        self.lens = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = self.lens.mean() if self.n else 0.0
        self.post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self.post[term].append((i, tf))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.post.items()}
        return self

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(self.n)
        for term in set(query):
            for i, tf in self.post.get(term, []):
                denom = tf + self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avgdl or 1))
                s[i] += self.idf[term] * tf * (self.k1 + 1) / denom
        return s


class TfidfDense:
    """Cosine similarity over TF-IDF vectors (unigrams + bigrams)."""
    def fit(self, texts: list[str]) -> "TfidfDense":
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                   ngram_range=(1, 2), sublinear_tf=True)
        self.X = self.vec.fit_transform(texts)
        return self

    def scores(self, query: str) -> np.ndarray:
        q = self.vec.transform([query])
        return (self.X @ q.T).toarray().ravel()


class SentenceTransformerDense:
    """Optional neural backend: pip install sentence-transformers, then
    HybridRetriever(chunks, dense=SentenceTransformerDense())."""
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def fit(self, texts: list[str]):
        self.X = self.model.encode(texts, normalize_embeddings=True)
        return self

    def scores(self, query: str) -> np.ndarray:
        return self.X @ self.model.encode([query], normalize_embeddings=True)[0]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int
    bm25_rank: int | None
    dense_rank: int | None
    cosine: float


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], mode: str = "hybrid", dense=None, rrf_k: int = 60,
                 expand: bool = True):
        if mode not in {"hybrid", "bm25", "dense"}:
            raise ValueError(f"unknown mode {mode!r}")
        self.chunks, self.mode, self.rrf_k, self.expand = chunks, mode, rrf_k, expand
        self.kinds = np.array([c.kind for c in chunks])
        self.bm25 = BM25().fit([tokenize(c.text) for c in chunks])
        self.dense = (dense or TfidfDense()).fit([c.text for c in chunks])

    @staticmethod
    def _ranks(scores: np.ndarray, allowed: np.ndarray) -> dict[int, int]:
        idx = [i for i in np.argsort(-scores, kind="stable") if allowed[i] and scores[i] > 0]
        return {int(i): r for r, i in enumerate(idx, start=1)}

    def search(self, query: str, k: int = 5, kinds: set[str] | None = None) -> list[Hit]:
        if self.expand:
            query = expand_query(query)
        allowed = np.isin(self.kinds, list(kinds)) if kinds else np.ones(len(self.chunks), dtype=bool)
        b_scores = self.bm25.scores(tokenize(query))
        d_scores = self.dense.scores(query)
        b_rank, d_rank = self._ranks(b_scores, allowed), self._ranks(d_scores, allowed)
        fused: dict[int, float] = defaultdict(float)
        if self.mode in ("hybrid", "bm25"):
            for i, r in b_rank.items():
                fused[i] += (1.0 / (self.rrf_k + r)) if self.mode == "hybrid" else b_scores[i]
        if self.mode in ("hybrid", "dense"):
            for i, r in d_rank.items():
                fused[i] += (1.0 / (self.rrf_k + r)) if self.mode == "hybrid" else d_scores[i]
        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [Hit(self.chunks[i], float(s), rank, b_rank.get(i), d_rank.get(i), float(d_scores[i]))
                for rank, (i, s) in enumerate(ordered, start=1)]
