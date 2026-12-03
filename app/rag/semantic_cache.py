"""基于 BGE 向量相似度 + Redis 的标准语义缓存。

设计要点：
- 仅缓存通用政策问答（policy_qa）；涉及具体订单号、手机号、身份证号的请求直接跳过缓存，防止跨买家泄露隐私；
- 使用 BGE Embedding 向量做余弦相似度匹配（余弦 >= threshold 命中）；
- 生产环境使用 Redis 存储并带随机抖动 TTL（防缓存雪崩），测试环境自动降级为内存字典。
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import threading
import time
from typing import Any

import numpy as np

from app.rag.embedder import Embedder
from app.rule_engine import AfterSaleRuleEngine


@dataclass
class CachedAnswer:
    reply: str
    citations: list[dict[str, Any]]
    similarity: float


class RedisSemanticCache:
    """BGE 向量语义缓存（支持 Redis 与线程安全的有界内存后端，带风控与隐私准入门禁）。"""

    def __init__(
        self,
        *,
        embedder: Embedder,
        rule_engine: AfterSaleRuleEngine,
        redis_client: Any = None,
        key_prefix: str = "dev:aftersale",
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 1800,
        ttl_jitter_ratio: float = 0.2,
        max_entries: int = 1000,
    ) -> None:
        self.embedder = embedder
        self.rule_engine = rule_engine
        self._redis = redis_client
        self._prefix = f"{key_prefix}:semcache"
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.ttl_jitter_ratio = ttl_jitter_ratio
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._mem_store: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    def _effective_ttl(self, query: str) -> int:
        if self.ttl_jitter_ratio <= 0:
            return self.ttl_seconds
        # 基于查询串摘要计算确定性抖动，防止批量过期雪崩
        digest = int(hashlib.sha256(query.encode("utf-8")).hexdigest()[:8], 16)
        unit = (digest / 0xFFFFFFFF) * 2.0 - 1.0  # [-1, 1]
        return max(60, int(round(self.ttl_seconds * (1.0 + unit * self.ttl_jitter_ratio))))

    def is_cacheable(
        self,
        *,
        query: str,
        intent: str,
        reply: str = "",
        citations: list[dict[str, Any]] | None = None,
    ) -> bool:
        if intent != "policy_qa":
            return False
        text = str(query or "").strip()
        if not text:
            return False
        # 安全风控与高危投诉前置门禁：严禁越狱/投诉话术通过高语义相似度命中缓存绕过风控
        sec_check = self.rule_engine.check_input(text)
        if sec_check.blocked or sec_check.escalate:
            return False
        if self.rule_engine.contains_pii_or_order(text):
            return False
        if reply and self.rule_engine.contains_pii_or_order(reply):
            return False
        for cite in citations or []:
            snippet = f"{cite.get('title', '')} {cite.get('snippet', '')}"
            if self.rule_engine.contains_pii_or_order(snippet):
                return False
        return True

    def _list_entries(self, tenant_id: str) -> list[dict[str, Any]]:
        index_key = f"{self._prefix}:{tenant_id}:entries"
        if self._redis is not None:
            raw_map = self._redis.hgetall(index_key) or {}
            now = time.time()
            entries = []
            for field, val in raw_map.items():
                item = json.loads(val)
                if float(item.get("expires_at", 0)) > now:
                    entries.append(item)
                else:
                    self._redis.hdel(index_key, field)
            return entries

        with self._lock:
            now = time.time()
            alive: list[dict[str, Any]] = []
            expired_keys: list[str] = []
            prefix = f"{tenant_id}:"
            for k, (exp, payload) in self._mem_store.items():
                if not k.startswith(prefix):
                    continue
                if exp > now:
                    alive.append(payload)
                else:
                    expired_keys.append(k)
            for k in expired_keys:
                self._mem_store.pop(k, None)
            return alive

    def lookup(self, *, tenant_id: str, query: str) -> CachedAnswer | None:
        if not self.is_cacheable(query=query, intent="policy_qa"):
            return None
        entries = self._list_entries(tenant_id)
        if not entries:
            return None

        q_vec = self.embedder.embed_query(query)
        best: tuple[float, dict[str, Any]] | None = None
        for entry in entries:
            e_vec = np.asarray(entry["vector"], dtype=np.float32)
            if e_vec.shape != q_vec.shape:
                continue
            sim = float(np.dot(q_vec, e_vec))
            if sim >= self.similarity_threshold and (best is None or sim > best[0]):
                best = (sim, entry)

        if best is None:
            return None
        sim, hit = best
        return CachedAnswer(
            reply=str(hit["reply"]),
            citations=list(hit.get("citations") or []),
            similarity=round(sim, 4),
        )

    def store(
        self,
        *,
        tenant_id: str,
        query: str,
        intent: str,
        reply: str,
        citations: list[dict[str, Any]],
    ) -> bool:
        if not self.is_cacheable(query=query, intent=intent, reply=reply, citations=citations):
            return False

        vec = self.embedder.embed_query(query)
        ttl = self._effective_ttl(query)
        exp = time.time() + ttl
        key_hash = hashlib.sha256(query.strip().encode("utf-8")).hexdigest()[:16]
        payload = {
            "query": query.strip(),
            "vector": [round(float(x), 6) for x in vec.tolist()],
            "reply": reply,
            "citations": citations,
            "expires_at": exp,
        }

        if self._redis is not None:
            index_key = f"{self._prefix}:{tenant_id}:entries"
            self._redis.hset(index_key, key_hash, json.dumps(payload, ensure_ascii=False))
            self._redis.expire(index_key, self.ttl_seconds * 2)
        else:
            mem_key = f"{tenant_id}:{key_hash}"
            with self._lock:
                self._mem_store[mem_key] = (exp, payload)
                self._mem_store.move_to_end(mem_key)
                while len(self._mem_store) > self.max_entries:
                    self._mem_store.popitem(last=False)
        return True

    def clear_tenant(self, tenant_id: str) -> None:
        if self._redis is not None:
            self._redis.delete(f"{self._prefix}:{tenant_id}:entries")
        else:
            prefix = f"{tenant_id}:"
            with self._lock:
                for k in [k for k in self._mem_store if k.startswith(prefix)]:
                    self._mem_store.pop(k, None)
