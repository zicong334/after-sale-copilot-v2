"""BGE 混合检索 + Reranker + Redis 向量语义缓存测试。"""
from __future__ import annotations

from app.rag.embedder import build_embedder
from app.rag.hybrid_retriever import HybridPolicyRetriever, parse_policy_markdown
from app.rag.reranker import build_reranker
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
