"""标准大模型混合检索器：BGE 语义向量召回 + BM25 稀疏召回 + RRF 融合 + BGE Reranker 精排。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Plus
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import PolicyChunk, utc_now
from app.rag.embedder import Embedder
from app.rag.reranker import CandidateDoc, RankedDoc, Reranker

_CLAUSE_HEADING_RE = re.compile(r"^##\s+((?:RP|LP)-\d{2})\s+(.+?)\s*$", re.MULTILINE)
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+")


def tokenize_zh(text: str) -> list[str]:
    chars = _TOKEN_RE.findall(str(text or "").lower())
    bigrams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return chars + bigrams


@dataclass
class PolicyDoc:
    clause_id: str
    title: str
    content: str


def parse_policy_markdown(directory: Path) -> list[PolicyDoc]:
    """解析 data/policies/*.md 下的全部政策条款。"""
    docs: list[PolicyDoc] = []
    for md_path in sorted(directory.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        matches = list(_CLAUSE_HEADING_RE.finditer(raw))
        for idx, m in enumerate(matches):
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
            body = raw[start:end].strip()
            docs.append(PolicyDoc(clause_id=m.group(1), title=m.group(2), content=body))
    return docs


class HybridPolicyRetriever:
    """BGE 向量检索 + BM25 关键词检索 + RRF 融合 + BGE Reranker 精排。"""

    def __init__(
        self,
        *,
        embedder: Embedder,
        reranker: Reranker,
        rrf_k: int = 60,
        top_k_recall: int = 10,
        top_k_final: int = 3,
        min_score: float = 0.01,
    ) -> None:
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.top_k_recall = top_k_recall
        self.top_k_final = top_k_final
        self.min_score = min_score

        self._docs: list[PolicyDoc] = []
        self._vectors: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self._bm25: BM25Plus | None = None

    def index_docs(self, docs: Sequence[PolicyDoc], session: Session | None = None) -> int:
        """构建向量与 BM25 索引；若传入 DB Session 则同步持久化到 policy_chunks 表。"""
        self._docs = list(docs)
        if not self._docs:
            self._vectors = np.zeros((0, 1), dtype=np.float32)
            self._bm25 = None
            return 0

        corpus_texts = [f"{d.title} {d.content}" for d in self._docs]
        self._vectors = self.embedder.embed_texts(corpus_texts)
        self._bm25 = BM25Plus([tokenize_zh(t) for t in corpus_texts])

        if session is not None:
            now = utc_now()
            for doc, vec in zip(self._docs, self._vectors):
                row = session.get(PolicyChunk, doc.clause_id)
                vec_str = json.dumps([round(float(x), 6) for x in vec.tolist()])
                if row is None:
                    session.add(
                        PolicyChunk(
                            clause_id=doc.clause_id,
                            title=doc.title,
                            content=doc.content,
                            embedding_model=self.embedder.model_name,
                            embedding_json=vec_str,
                            updated_at=now,
                        )
                    )
                else:
                    row.title = doc.title
                    row.content = doc.content
                    row.embedding_model = self.embedder.model_name
                    row.embedding_json = vec_str
                    row.updated_at = now
            session.commit()
        return len(self._docs)

    def load_from_db(self, session: Session) -> int:
        rows = session.execute(select(PolicyChunk).order_by(PolicyChunk.clause_id)).scalars().all()
        if not rows:
            return 0
        self._docs = [PolicyDoc(clause_id=r.clause_id, title=r.title, content=r.content) for r in rows]
        self._vectors = np.asarray([json.loads(r.embedding_json) for r in rows], dtype=np.float32)
        self._bm25 = BM25Plus([tokenize_zh(f"{d.title} {d.content}") for d in self._docs])
        return len(self._docs)

    def title_map(self) -> dict[str, str]:
        return {d.clause_id: d.title for d in self._docs}

    def docs_map(self) -> dict[str, PolicyDoc]:
        return {d.clause_id: d for d in self._docs}

    def search(self, query: str, top_k: int | None = None) -> list[RankedDoc]:
        if not self._docs or self._bm25 is None or not str(query or "").strip():
            return []

        k_final = top_k or self.top_k_final

        # 1. BGE 语义向量召回（余弦相似度）
        q_vec = self.embedder.embed_query(query)
        vec_scores = self._vectors @ q_vec
        vec_order = np.argsort(-vec_scores)[: self.top_k_recall]

        # 2. BM25 稀疏召回
        bm25_scores = np.asarray(self._bm25.get_scores(tokenize_zh(query)), dtype=np.float32)
        bm25_order = np.argsort(-bm25_scores)[: self.top_k_recall]

        # 3. RRF 倒数排名融合
        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(vec_order, start=1):
            i = int(idx)
            if float(vec_scores[i]) > 0.0:
                rrf_scores[i] = rrf_scores.get(i, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, idx in enumerate(bm25_order, start=1):
            i = int(idx)
            if float(bm25_scores[i]) > 0.0:
                rrf_scores[i] = rrf_scores.get(i, 0.0) + 1.0 / (self.rrf_k + rank)

        if not rrf_scores:
            return []

        sorted_idx = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[: self.top_k_recall]
        candidates = [
            CandidateDoc(
                clause_id=self._docs[i].clause_id,
                title=self._docs[i].title,
                content=self._docs[i].content,
                recall_score=rrf_scores[i],
            )
            for i in sorted_idx
        ]

        # 4. BGE Reranker 精排
        ranked = self.reranker.rerank(query, candidates, top_k=k_final)
        return [doc for doc in ranked if doc.score >= self.min_score]
