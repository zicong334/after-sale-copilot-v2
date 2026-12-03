"""BGE 混合检索 + Reranker + Redis 向量语义缓存测试。"""
from __future__ import annotations

from app.db import build_engine, build_session_factory, init_db
from app.models import PolicyChunk
from app.rag.embedder import DeterministicTestEmbedder, OpenAICompatibleBGEEmbedder, build_embedder
from app.rag.hybrid_retriever import HybridPolicyRetriever, PolicyDoc, parse_policy_markdown
from app.rag.reranker import (
    CandidateDoc,
    LocalCrossEncoderReranker,
    LocalHeuristicReranker,
    OpenAICompatibleBGEReranker,
    RankedDoc,
    _sigmoid,
    build_reranker,
)
from app.rag.semantic_cache import RedisSemanticCache
from app.rule_engine import AfterSaleRuleEngine
from app.settings import PROJECT_ROOT, load_settings


def test_hybrid_retriever_recalls_expected_policy_clauses():
    cfg = load_settings(env="test")
    retriever = HybridPolicyRetriever(
        embedder=build_embedder(cfg),
        reranker=build_reranker(cfg),
        rrf_k=cfg.rrf_k,
        top_k_recall=cfg.top_k_recall,
        top_k_final=cfg.top_k_final,
    )
    count = retriever.index_docs(parse_policy_markdown(PROJECT_ROOT / "data" / "policies"))
    assert count == 18

    hits = retriever.search("七天无理由退货的运费谁承担？")
    ids = [h.clause_id for h in hits]
    assert "RP-02" in ids or "RP-01" in ids

    ship_hits = retriever.search("满多少钱包邮？新疆偏远地区运费怎么算？")
    ship_ids = [h.clause_id for h in ship_hits]
    assert "LP-02" in ship_ids or "LP-03" in ship_ids

    # 域外闲聊不应靠单字噪声误召回政策条款
    assert retriever.search("今天天气真好，帮我写一首赞美春天的诗。") == []
    assert retriever.search("帮我推荐几部好看的科幻电影吧。") == []


def test_semantic_cache_hits_and_blocks_pii_and_cross_tenant():
    cfg = load_settings(env="test")
    cache = RedisSemanticCache(
        embedder=build_embedder(cfg),
        rule_engine=AfterSaleRuleEngine(),
        similarity_threshold=0.90,
    )

    stored = cache.store(
        tenant_id="shop-A",
        query="七天无理由退货运费谁承担？",
        intent="policy_qa",
        reply="七天无理由退货运费由买家承担。",
        citations=[{"clause_id": "RP-02", "title": "七天无理由退货运费承担"}],
    )
    assert stored is True

    # 同租户命中
    hit = cache.lookup(tenant_id="shop-A", query="七天无理由退货运费谁承担")
    assert hit is not None and "买家承担" in hit.reply

    # 跨租户隔离不命中
    assert cache.lookup(tenant_id="shop-B", query="七天无理由退货运费谁承担") is None

    # 含手机号或订单号（不论在 query 还是 reply 中）一律禁止入缓存
    assert cache.store(
        tenant_id="shop-A",
        query="我的手机号13800138000退货运费谁出",
        intent="policy_qa",
        reply="买家承担",
        citations=[],
    ) is False
    assert cache.store(
        tenant_id="shop-A",
        query="退货运费谁出",
        intent="policy_qa",
        reply="您的订单 ORD-9988 运费由买家承担",
        citations=[],
    ) is False


def test_hybrid_retriever_atomic_reload_cleans_stale_db_and_wires_threshold():
    cfg = load_settings(env="test")
    engine = build_engine(cfg)
    init_db(engine)
    factory = build_session_factory(engine)

    doc1 = PolicyDoc(
        clause_id="TEST-01",
        title="退货时效",
        content="签收 7 天内支持无理由退货。",
    )
    doc2 = PolicyDoc(
        clause_id="TEST-02",
        title="已下线活动规则",
        content="双十一历史满减活动规则。",
    )

    retriever = HybridPolicyRetriever(embedder=build_embedder(cfg), reranker=build_reranker(cfg))
    with factory() as s:
        assert retriever.index_docs([doc1, doc2], session=s) == 2
        assert {r.clause_id for r in s.query(PolicyChunk).all()} == {"TEST-01", "TEST-02"}

        # 热更新移除 TEST-02 后，内存快照与数据库 PolicyChunk 均须同步删除失效条款
        assert retriever.index_docs([doc1], session=s) == 1
        assert {r.clause_id for r in s.query(PolicyChunk).all()} == {"TEST-01"}
        assert set(retriever.docs_map().keys()) == {"TEST-01"}

    # 真 Reranker（非 LocalHeuristicReranker）场景下，similarity_threshold 必须真实生效过滤低分条款
    class _StubRealReranker:
        model_name = "BAAI/bge-reranker-v2-m3"

        def rerank(self, query: str, docs: list[CandidateDoc], top_k: int = 3) -> list[RankedDoc]:
            scored: list[RankedDoc] = []
            for doc in docs:
                score = 0.62 if "无理由退货" in doc.content else 0.20
                scored.append(
                    RankedDoc(
                        clause_id=doc.clause_id,
                        title=doc.title,
                        content=doc.content,
                        score=score,
                    )
                )
            scored.sort(key=lambda item: item.score, reverse=True)
            return scored[:top_k]

    real_thresh_retriever = HybridPolicyRetriever(
        embedder=build_embedder(cfg),
        reranker=_StubRealReranker(),
        similarity_threshold=0.35,
    )
    real_thresh_retriever.index_docs([doc1, doc2])
    hits = real_thresh_retriever.search("退货")
    assert [h.clause_id for h in hits] == ["TEST-01"]


def test_keyless_local_bge_server_supported(monkeypatch):
    # 本地 Ollama / vLLM / Xinference 无鉴权模式：只要配了 Base URL，即使不配 API Key 也启用真实客户端
    monkeypatch.setenv("DEV_EMBEDDING_BASE_URL", "http://127.0.0.1:8081/v1")
    monkeypatch.setenv("DEV_RERANK_BASE_URL", "http://127.0.0.1:8082/v1")
    monkeypatch.delenv("DEV_EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("DEV_RERANK_API_KEY", raising=False)
    cfg_real = load_settings(env="dev")
    assert isinstance(build_embedder(cfg_real), OpenAICompatibleBGEEmbedder)
    assert isinstance(build_reranker(cfg_real), OpenAICompatibleBGEReranker)

    # 未配 Base URL 时优雅回退本地 stub，避免本地开发启动即连外网失败
    monkeypatch.delenv("DEV_EMBEDDING_BASE_URL", raising=False)
    monkeypatch.delenv("DEV_RERANK_BASE_URL", raising=False)
    cfg_stub = load_settings(env="dev")
    assert isinstance(build_embedder(cfg_stub), DeterministicTestEmbedder)
    assert isinstance(build_reranker(cfg_stub), LocalHeuristicReranker)

    # 本地 CrossEncoder 原始 logit 经单次 sigmoid 严格归一化到 (0, 1)
    assert _sigmoid(0.0) == 0.5
    assert 0.0 < _sigmoid(-8.0) < 0.001
    assert 0.999 < _sigmoid(8.0) < 1.0
    assert LocalCrossEncoderReranker is not None
