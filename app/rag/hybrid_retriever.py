"""标准大模型混合检索器：BGE 语义向量召回 + BM25 稀疏召回 + RRF 融合 + BGE Reranker 精排。

并发与热更新设计：
- 索引构建（含外部 Embedding API 耗时调用）在锁外完成，构造不可变 _IndexSnapshot 后在 RLock 内原子替换引用；
- 热更新持久化到 policy_chunks 表时同步删除已从 Markdown 中移除的失效旧条款；
- 真实 BGE Reranker 自动接入配置的 similarity_threshold（如 0.35），离线启发式精排保持 0.01 兼容阈值。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import threading
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Plus
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models import PolicyChunk, utc_now
from app.rag.embedder import Embedder
from app.rag.reranker import CandidateDoc, LocalHeuristicReranker, RankedDoc, Reranker

_CLAUSE_HEADING_RE = re.compile(r"^##\s+((?:RP|LP)-\d{2})\s+(.+?)\s*$", re.MULTILINE)
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+")


def tokenize_zh(text: str) -> list[str]:
    chars = _TOKEN_RE.findall(str(text or "").lower())
    bigrams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return chars + bigrams


@dataclass(frozen=True)
class PolicyDoc:
    clause_id: str
    title: str
    content: str


@dataclass(frozen=True)
class _IndexSnapshot:
    docs: tuple[PolicyDoc, ...]
    vectors: np.ndarray
    bm25: BM25Plus | None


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
    """线程安全的 BGE 向量检索 + BM25 关键词检索 + RRF 融合 + BGE Reranker 精排。"""

    def __init__(
        self,
        *,
        embedder: Embedder,
        reranker: Reranker,
        rrf_k: int = 60,
        top_k_recall: int = 10,
        top_k_final: int = 3,
        min_score: float | None = None,
        similarity_threshold: float = 0.35,
    ) -> None:
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.top_k_recall = top_k_recall
        self.top_k_final = top_k_final
        if min_score is not None:
            self.min_score = float(min_score)
        elif isinstance(reranker, LocalHeuristicReranker):
            self.min_score = 0.01
        else:
            # 真实 Cross-Encoder Reranker 输出 [0, 1] 相关性分数，直接接入配置阈值
            self.min_score = float(similarity_threshold)

        self._lock = threading.RLock()
        self._snapshot = _IndexSnapshot(
            docs=(),
            vectors=np.zeros((0, 1), dtype=np.float32),
            bm25=None,
        )

    def index_docs(self, docs: Sequence[PolicyDoc], session: Session | None = None) -> int:
        """锁外构建新索引快照并原子替换；若传入 DB Session 则同步 upsert 并清理已删除的失效条款。"""
        doc_tuple = tuple(docs)
        if not doc_tuple:
            new_snap = _IndexSnapshot(
                docs=(),
                vectors=np.zeros((0, 1), dtype=np.float32),
                bm25=None,
            )
            vectors = new_snap.vectors
        else:
            corpus_texts = [f"{d.title} {d.content}" for d in doc_tuple]
            vectors = self.embedder.embed_texts(corpus_texts)
            bm25 = BM25Plus([tokenize_zh(t) for t in corpus_texts])
            new_snap = _IndexSnapshot(docs=doc_tuple, vectors=vectors, bm25=bm25)

        if session is not None:
            now = utc_now()
            active_ids = {d.clause_id for d in doc_tuple}
            if active_ids:
                session.execute(delete(PolicyChunk).where(PolicyChunk.clause_id.notin_(active_ids)))
            else:
                session.execute(delete(PolicyChunk))

            for doc, vec in zip(doc_tuple, vectors):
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

        with self._lock:
            self._snapshot = new_snap
        return len(doc_tuple)

    def load_from_db(self, session: Session) -> int:
        rows = session.execute(select(PolicyChunk).order_by(PolicyChunk.clause_id)).scalars().all()
        if not rows:
            with self._lock:
                self._snapshot = _IndexSnapshot(
                    docs=(),
                    vectors=np.zeros((0, 1), dtype=np.float32),
                    bm25=None,
                )
            return 0
        doc_tuple = tuple(PolicyDoc(clause_id=r.clause_id, title=r.title, content=r.content) for r in rows)
        vectors = np.asarray([json.loads(r.embedding_json) for r in rows], dtype=np.float32)
        bm25 = BM25Plus([tokenize_zh(f"{d.title} {d.content}") for d in doc_tuple])
        with self._lock:
            self._snapshot = _IndexSnapshot(docs=doc_tuple, vectors=vectors, bm25=bm25)
        return len(doc_tuple)

    def title_map(self) -> dict[str, str]:
        snap = self._snapshot
        return {d.clause_id: d.title for d in snap.docs}

    def docs_map(self) -> dict[str, PolicyDoc]:
        snap = self._snapshot
        return {d.clause_id: d for d in snap.docs}

    def search(self, query: str, top_k: int | None = None) -> list[RankedDoc]:
        snap = self._snapshot
        if not snap.docs or snap.bm25 is None or not str(query or "").strip():
            return []

        k_final = top_k or self.top_k_final

        # 1. BGE 语义向量召回（余弦相似度）
        q_vec = self.embedder.embed_query(query)
        vec_scores = snap.vectors @ q_vec
        vec_order = np.argsort(-vec_scores)[: self.top_k_recall]

        # 2. BM25 稀疏召回
        bm25_scores = np.asarray(snap.bm25.get_scores(tokenize_zh(query)), dtype=np.float32)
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
                clause_id=snap.docs[i].clause_id,
                title=snap.docs[i].title,
                content=snap.docs[i].content,
                recall_score=rrf_scores[i],
            )
            for i in sorted_idx
        ]

        # 4. BGE Reranker 精排 + 相关性阈值过滤
        ranked = self.reranker.rerank(query, candidates, top_k=k_final)
        return [doc for doc in ranked if doc.score >= self.min_score]
