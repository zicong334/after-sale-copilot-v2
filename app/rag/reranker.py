"""BGE Reranker 精排模块（支持在线 Rerank API 与离线测试 Fallback）。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, Sequence

import httpx

from app.settings import AppSettings


@dataclass
class CandidateDoc:
    clause_id: str
    title: str
    content: str
    recall_score: float


@dataclass
class RankedDoc:
    clause_id: str
    title: str
    content: str
    score: float


class Reranker(Protocol):
    model_name: str

    def rerank(self, query: str, docs: Sequence[CandidateDoc], top_k: int = 3) -> list[RankedDoc]:
        ...


class OpenAICompatibleBGEReranker:
    """调用 BAAI/bge-reranker-v2-m3 等在线 Rerank 接口进行 Cross-Encoder 精排。"""

    def __init__(self, *, model_name: str, base_url: str, api_key: str = "", timeout_s: float = 15.0) -> None:
        self.model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout_s = timeout_s

    def rerank(self, query: str, docs: Sequence[CandidateDoc], top_k: int = 3) -> list[RankedDoc]:
        if not docs:
            return []
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        resp = httpx.post(
            f"{self._base_url}/rerank",
            headers=headers,
            json={
                "model": self.model_name,
                "query": query,
                "documents": [f"{d.title}\n{d.content}" for d in docs],
                "top_n": top_k,
            },
            timeout=self._timeout_s,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
        ranked: list[RankedDoc] = []
        for item in results[:top_k]:
            idx = int(item["index"])
            doc = docs[idx]
            ranked.append(
                RankedDoc(
                    clause_id=doc.clause_id,
                    title=doc.title,
                    content=doc.content,
                    score=float(item.get("relevance_score", doc.recall_score)),
                )
            )
        return ranked


class LocalHeuristicReranker:
    """离线测试用精排器（结合召回分与标题/正文 2-gram 与关键词重合度，过滤域外单字噪声）。"""

    _CHAR_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+")

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3 (test-stub)") -> None:
        self.model_name = model_name

    def _split_grams(self, text: str) -> tuple[set[str], set[str]]:
        tokens = self._CHAR_RE.findall(str(text or "").lower())
        unigrams = set(tokens)
        bigrams = {tokens[i] + tokens[i + 1] for i in range(len(tokens) - 1)}
        # 长度 >= 2 的英文/数字词元（如 99、48、sf）按实意词处理
        bigrams.update(tok for tok in tokens if len(tok) >= 2 and tok.isascii())
        return unigrams, bigrams

    def rerank(self, query: str, docs: Sequence[CandidateDoc], top_k: int = 3) -> list[RankedDoc]:
        if not docs:
            return []
        q_uni, q_bi = self._split_grams(query)
        q_all = q_uni | q_bi
        scored: list[RankedDoc] = []
        for doc in docs:
            t_uni, t_bi = self._split_grams(doc.title)
            b_uni, b_bi = self._split_grams(doc.content)
            title_overlap = len(q_all & (t_uni | t_bi)) / max(1, len(q_all))
            body_overlap = len(q_all & (b_uni | b_bi)) / max(1, len(q_all))
            bi_hits = len(q_bi & (t_bi | b_bi))
            bi_overlap = bi_hits / max(1, len(q_bi)) if q_bi else 0.0

            final_score = (
                doc.recall_score * 0.45
                + title_overlap * 0.25
                + body_overlap * 0.10
                + bi_overlap * 0.20
            )
            # 若查询包含连续中文/数字词组但与条款无任何 2-gram 重合，判定为域外单字噪声并大幅衰减
            if q_bi and bi_hits == 0:
                final_score *= 0.05

            scored.append(
                RankedDoc(
                    clause_id=doc.clause_id,
                    title=doc.title,
                    content=doc.content,
                    score=round(float(final_score), 6),
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


def build_reranker(settings: AppSettings) -> Reranker:
    """显式配置了 rerank_base_url 时启用在线/本地 BGE Reranker（API Key 可选，兼容本地无鉴权 vLLM/Xinference）。"""
    if settings.rerank_base_url:
        return OpenAICompatibleBGEReranker(
            model_name=settings.rerank_model,
            base_url=settings.rerank_base_url,
            api_key=settings.rerank_api_key,
        )
    return LocalHeuristicReranker(model_name=f"{settings.rerank_model} (test-stub)")
