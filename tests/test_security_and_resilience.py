"""核心工程护栏与 P0 修复回归测试：PII 脱敏/落库、RBAC/租户/Fail-Fast、单探针熔断容灾、防缓存穿透、防重复建单、监控与迁移。"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from app.agent.nodes.verify_node import VerifyNode
from app.agent.workflow import AfterSaleWorkflow
from app.db import build_engine
from app.eval.badcases import promote_badcase_to_draft
from app.llm.client import parse_json_payload
from app.llm.router import CircuitBreaker, FailoverChatLLM, LLMDegradedError
from app.main import create_app
from app.models import AfterSaleTicket, AuditLog, Order, utc_now
from app.order_flow import (
    cancel_after_sale,
    finalize_delivered_after_sale,
    initiate_after_sale,
    reserve_after_sale,
)
from app.pii import MaskingChatLLM, PIIMasker
from app.rag.embedder import build_embedder
from app.rag.hybrid_retriever import HybridPolicyRetriever, parse_policy_markdown
from app.rag.reranker import build_reranker
from app.rag.semantic_cache import RedisSemanticCache
from app.rule_engine import AfterSaleRuleEngine
from app.security import create_access_token, validate_security_config
from app.seed import seed_demo_orders
from app.settings import PROJECT_ROOT, load_settings


class _EchoChatLLM:
    def __init__(self, model_name: str = "deepseek-chat") -> None:
        self.model_name = model_name
        self.is_mock = False
        self.seen_prompts: list[str] = []

    def chat_text(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        self.seen_prompts.append(user_prompt)
        return f"已收到：{user_prompt}"

    def chat_json(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict[str, Any]:
        self.seen_prompts.append(user_prompt)
        return {"echo": user_prompt}


class _FailingChatLLM:
    def __init__(self, model_name: str, exc: Exception) -> None:
        self.model_name = model_name
        self.is_mock = False
        self._exc = exc
        self.calls = 0

    def chat_text(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        self.calls += 1
        raise self._exc

    def chat_json(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict[str, Any]:
        self.calls += 1
        raise self._exc


def test_pii_masker_collision_guard_id_card_priority_and_fullwidth_restore():
    # 同形占位符防撞号 + 18 位身份证优先于 11 位手机号（避免身份证中间 11 位被误切）
    raw = "模板 [PHONE_1] 身份证 138123199001011234 手机 13800138000 订单 ORD-9988"
    masker = PIIMasker()
    masked = masker.mask(raw)
    assert "138123199001011234" not in masked
    assert "13800138000" not in masked
    assert "ORD-9988" not in masked
    assert "[ID_1]" in masked
    assert "[PHONE_1]" in masked
    assert "[PHONE_2]" in masked
    assert "[ORDER_1]" in masked
    assert masker.restore(masked) == raw

    # 全角括号变体容错还原（大模型偶发输出 【ORDER_1】）
    assert masker.restore("已核对您的订单 【ORDER_1】，请联系 【PHONE_2】") == "已核对您的订单 ORD-9988，请联系 13800138000"

    inner = _EchoChatLLM()
    wrapped = MaskingChatLLM(inner)
    reply = wrapped.chat_text(system_prompt="sys", user_prompt=raw)
    assert "13800138000" not in inner.seen_prompts[0]
    assert "138123199001011234" not in inner.seen_prompts[0]
    assert "ORD-9988" not in inner.seen_prompts[0]
    assert "13800138000" in reply and "ORD-9988" in reply


def test_rbac_tenant_isolation_and_uat_prod_security_boundaries(monkeypatch):
    # 1. uat/prod 缺少强 JWT_SECRET 时启动即 fail-fast 抛错
    monkeypatch.delenv("JWT_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        validate_security_config("uat")
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        validate_security_config("prod")

    # 2. uat 环境下即使配了强密钥，也严禁调用 /api/v2/auth/demo-token
    monkeypatch.setenv("JWT_SECRET", "uat-strong-secret-key-at-least-32-chars")
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")
    monkeypatch.setenv("REDIS_URL", "")
    uat_app = create_app(load_settings(env="uat"))
    uat_client = TestClient(uat_app)
    assert uat_client.post("/api/v2/auth/demo-token", json={"account_id": "agent-01"}).status_code == 403

    # 3. 强制鉴权模式下验证 RBAC + 租户隔离 + 审计清理权限
    monkeypatch.setenv("AUTH_MODE", "enforce")
    app = create_app(load_settings(env="test"))
    with app.state.session_factory() as s:
        assert seed_demo_orders(s) == 8
        assert seed_demo_orders(s) == 0

    client = TestClient(app)

    # 匿名访问 401
    assert client.get("/api/v2/orders").status_code == 401

    buyer_tok = client.post("/api/v2/auth/demo-token", json={"account_id": "buyer-1"}).json()["token"]
    agent_tok = client.post("/api/v2/auth/demo-token", json={"account_id": "agent-01"}).json()["token"]
    buyer_hdr = {"Authorization": f"Bearer {buyer_tok}"}
    agent_hdr = {"Authorization": f"Bearer {agent_tok}"}

    # 过期 Token 401
    expired_tok = create_access_token(sub="buyer-1", role="buyer", ttl_seconds=-10)
    assert client.get("/api/v2/orders", headers={"Authorization": f"Bearer {expired_tok}"}).status_code == 401

    # 跨租户 consult / kb_reload 一律 403
    assert (
        client.post(
            "/api/v2/after-sales/consult",
            headers=buyer_hdr,
            json={"customer_id": "buyer-1", "tenant_id": "other-shop", "query": "满多少钱包邮？"},
        ).status_code
        == 403
    )
    assert client.post("/api/v2/kb/reload?tenant_id=other-shop", headers=agent_hdr).status_code == 403

    # 买家只能看到自己的订单
    my_orders = client.get("/api/v2/orders", headers=buyer_hdr).json()["orders"]
    assert all(o["customer_id"] == "buyer-1" for o in my_orders)
    assert not any(o["order_id"] == "ORD-DEMO-OTHER" for o in my_orders)

    # 买家冒充他人发起售后 403
    assert (
        client.post(
            "/api/v2/after-sales/initiate",
            headers=buyer_hdr,
            json={"order_id": "ORD-DEMO-OTHER", "customer_id": "buyer-2", "reason": "七天无理由"},
        ).status_code
        == 403
    )

    # 买家正常对本人订单发起售后 200
    r_init = client.post(
        "/api/v2/after-sales/initiate",
        headers=buyer_hdr,
        json={"order_id": "ORD-DEMO-OK", "customer_id": "buyer-1", "reason": "七天无理由"},
    )
    assert r_init.status_code == 200
    ticket_id = r_init.json()["ticket_id"]

    # 同订单重复提交活跃售后单 -> 400 防重复建单
    assert (
        client.post(
            "/api/v2/after-sales/initiate",
            headers=buyer_hdr,
            json={"order_id": "ORD-DEMO-OK", "customer_id": "buyer-1", "reason": "七天无理由"},
        ).status_code
        == 400
    )

    # 买家企图自审退款、热更新知识库、触发审计清理 -> 403
    assert (
        client.post(
            f"/api/v2/after-sales/{ticket_id}/review",
            headers=buyer_hdr,
            json={"reviewer_id": "agent-01", "approve": True, "note": "自审"},
        ).status_code
        == 403
    )
    assert client.post("/api/v2/kb/reload", headers=buyer_hdr).status_code == 403
    assert client.post("/api/v2/admin/audit/purge", headers=buyer_hdr).status_code == 403

    # 坐席审核通过 -> 200，reviewer_id 强制来自令牌
    r_rev = client.post(
        f"/api/v2/after-sales/{ticket_id}/review",
        headers=agent_hdr,
        json={"reviewer_id": "forged-id", "approve": True, "note": "核实通过"},
    )
    assert r_rev.status_code == 200
    assert r_rev.json()["status"] == "APPROVED"
    assert r_rev.json()["reviewer_id"] == "agent-01"

    # 坐席调用审计过期清理接口 -> 200
    now = utc_now()
    with app.state.session_factory() as s:
        s.add(
            AuditLog(
                trace_id="expired-1",
                customer_id="buyer-1",
                intent="policy_qa",
                verdict="INFO_ONLY",
                user_query="旧查询",
                reply_text="旧回复",
                created_at=now - dt.timedelta(days=100),
                expires_at=now - dt.timedelta(days=1),
            )
        )
        s.commit()
    r_purge = client.post("/api/v2/admin/audit/purge", headers=agent_hdr)
    assert r_purge.status_code == 200 and r_purge.json()["purged_count"] == 1


def test_audit_log_masks_pii_and_metrics_track_errors_and_cache_latency():
    app = create_app(load_settings(env="test"))
    client = TestClient(app)

    # 1. 含手机号与身份证号的咨询，AuditLog 落库严禁保留明文
    r_pii = client.post(
        "/api/v2/after-sales/consult",
        json={
            "customer_id": "buyer-1",
            "query": "我的手机13800138000身份证110101199001011234，七天无理由退货运费谁承担？",
        },
    )
    assert r_pii.status_code == 200
    with app.state.session_factory() as s:
        logs = s.query(AuditLog).all()
        assert len(logs) == 1
        assert "13800138000" not in logs[0].user_query
        assert "110101199001011234" not in logs[0].user_query
        assert "[PHONE_1]" in logs[0].user_query
        assert "[ID_1]" in logs[0].user_query

    # 2. 缓存写入 + 缓存命中：必须记录延迟与审计，且混合 12315 投诉不得被缓存穿透
    r1 = client.post(
        "/api/v2/after-sales/consult",
        json={"customer_id": "buyer-1", "query": "七天无理由退货运费谁承担？"},
    )
    assert r1.status_code == 200 and r1.json()["cache_hit"] is False

    r2 = client.post(
        "/api/v2/after-sales/consult",
        json={"customer_id": "buyer-2", "query": "七天无理由退货运费谁承担"},
    )
    assert r2.status_code == 200 and r2.json()["cache_hit"] is True

    r_esc = client.post(
        "/api/v2/after-sales/consult",
        json={"customer_id": "buyer-2", "query": "七天无理由退货运费谁承担？不然我去12315投诉"},
    )
    assert r_esc.status_code == 200
    assert r_esc.json()["cache_hit"] is False
    assert r_esc.json()["intent"] == "handoff"

    # 3. 触发 404（正常客户端/业务拒绝）只计 4xx，不污染 5xx 服务端告警；真实业务接口 500 才计入 5xx 告警指标
    assert client.post("/api/v2/auth/demo-token", json={"account_id": "not-exist"}).status_code == 404

    orig_run = app.state.workflow.run

    def _boom_run(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated-500")

    app.state.workflow.run = _boom_run  # type: ignore[method-assign]
    try:
        client_no_raise = TestClient(app, raise_server_exceptions=False)
        assert (
            client_no_raise.post(
                "/api/v2/after-sales/consult",
                json={"customer_id": "buyer-1", "query": "触发一个未命中缓存的服务端异常查询"},
            ).status_code
            == 500
        )
    finally:
        app.state.workflow.run = orig_run  # type: ignore[method-assign]

    metrics_text = client.get("/metrics").text
    metrics_map = dict(line.split() for line in metrics_text.strip().splitlines())
    assert int(metrics_map["aftersale_http_4xx_errors_total"]) >= 1
    assert int(metrics_map["aftersale_http_5xx_errors_total"]) == 1
    assert int(metrics_map["aftersale_http_errors_total"]) == 1
    assert int(metrics_map["aftersale_cache_hits_total"]) == 1
    assert float(metrics_map["aftersale_agent_latency_p95_ms"]) > 0.0


def test_circuit_breaker_single_probe_backoff_failover_and_degraded_template(monkeypatch):
    # 1. 验证 create_app 正确装配 fallback_llm
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("DEV_LLM_API_KEY", "sk-primary-test")
    monkeypatch.setenv("DEV_FALLBACK_LLM_API_KEY", "sk-fallback-test")
    dev_app = create_app(load_settings(env="dev"))
    assert dev_app.state.llm_router.fallback is not None
    assert dev_app.state.llm_router.fallback.model_name == "glm-4-flash"

    # 2. 半开单探针防惊群 + 指数退避 + 有界 deque
    now = [0.0]
    breaker = CircuitBreaker(
        name="primary",
        failure_threshold=2,
        recovery_timeout=30.0,
        max_recovery_timeout=120.0,
        max_transitions=3,
        clock=lambda: now[0],
    )
    breaker.record_failure("t1")
    breaker.record_failure("t2")
    assert breaker.state == CircuitBreaker.OPEN
    assert breaker.allow_request() is False

    # 冷却满 30s -> HALF_OPEN，仅放行第 1 个探针，第 2 个并发请求必须被拦（防惊群）
    now[0] = 31.0
    assert breaker.allow_request() is True
    assert breaker.state == CircuitBreaker.HALF_OPEN
    assert breaker.allow_request() is False

    # 探针失败 -> 重新开路且冷却翻倍到 60s
    breaker.record_failure("probe_timeout")
    assert breaker.state == CircuitBreaker.OPEN
    assert breaker.current_recovery_timeout == 60.0
    assert len(breaker.transitions) <= 3

    # 3. 401 鉴权错误不计入熔断直接上抛；且在 HALF_OPEN 单探针阶段遇到 401 必须释放探针锁，绝不永久死锁
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    resp_401 = httpx.Response(401, request=req)
    half_open_clock = [0.0]
    ho_breaker = CircuitBreaker(
        name="primary",
        failure_threshold=1,
        recovery_timeout=10.0,
        clock=lambda: half_open_clock[0],
    )

    class _SequenceChatLLM:
        def __init__(self) -> None:
            self.model_name = "deepseek-chat"
            self.is_mock = False
            self.step = 0

        def chat_text(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
            self.step += 1
            if self.step == 1:
                raise httpx.ReadTimeout("initial-timeout")
            if self.step == 2:
                raise httpx.HTTPStatusError("401", request=req, response=resp_401)
            return "recovered-ok"

        def chat_json(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict[str, Any]:
            return {"ok": True}

    seq_primary = _SequenceChatLLM()
    router_ho = FailoverChatLLM(
        primary=seq_primary,
        fallback=_EchoChatLLM("qwen-turbo"),
        primary_breaker=ho_breaker,
    )
    # 第 1 次超时 -> primary 开路，走 fallback
    assert "step1" in router_ho.chat_text(system_prompt="s", user_prompt="step1")
    assert ho_breaker.state == CircuitBreaker.OPEN

    # 冷却满 10s -> HALF_OPEN 放行探针，探针遇到 401 直接上抛且必须释放 _probe_in_flight
    half_open_clock[0] = 11.0
    with pytest.raises(httpx.HTTPStatusError):
        router_ho.chat_text(system_prompt="s", user_prompt="step2")
    assert ho_breaker.state == CircuitBreaker.HALF_OPEN

    # 第 3 次请求不能被锁死，应顺利放行探针并恢复 CLOSED
    assert router_ho.chat_text(system_prompt="s", user_prompt="step3") == "recovered-ok"
    assert ho_breaker.state == CircuitBreaker.CLOSED

    # 4. 主备双挂触发 LLMDegradedError -> JudgeNode 回退确定性规则话术，绝不原样吐 Prompt
    both_down = FailoverChatLLM(
        primary=_FailingChatLLM("deepseek-chat", httpx.ReadTimeout("p-timeout")),
        fallback=_FailingChatLLM("qwen-turbo", httpx.ReadTimeout("f-timeout")),
    )
    with pytest.raises(LLMDegradedError):
        both_down.chat_text(system_prompt="s", user_prompt="raw-prompt")

    cfg = load_settings(env="test")
    retriever = HybridPolicyRetriever(embedder=build_embedder(cfg), reranker=build_reranker(cfg))
    retriever.index_docs(parse_policy_markdown(PROJECT_ROOT / "data" / "policies"))
    wf = AfterSaleWorkflow(rule_engine=AfterSaleRuleEngine(), retriever=retriever, llm=both_down)
    out = wf.run(
        user_input="订单 ORD-1001 签收 3 天不想要了，申请七天无理由退货。",
        customer_id="buyer-1",
        order={
            "order_id": "ORD-1001",
            "customer_id": "buyer-1",
            "status": "DELIVERED",
            "amount_cents": 19900,
            "category": "普通服饰",
            "days_since_delivery": 3,
            "reason": "七天无理由",
        },
    )
    assert out["verdict"] == "ELIGIBLE"
    assert "人工审核" in out["reply"]
    assert "请生成简明、有说服力的回复" not in out["reply"]


def test_verify_node_fixes_verdict_contradictions_and_parse_json_fences():
    verify = VerifyNode(rule_engine=AfterSaleRuleEngine())

    # INELIGIBLE 话术反转 -> 强制纠偏
    res_inelig = verify(
        {
            "verdict": "INELIGIBLE",
            "verdict_reason": "订单已签收 10 天，超过七天无理由时效。",
            "draft_reply": "好的，您的订单符合退货条件，已为您办理退货。",
            "retrieved_docs": [],
        }
    )
    assert res_inelig["verify_passed"] is False
    assert "INELIGIBLE_VERDICT_CONFLICT_FIXED" in res_inelig["verify_fixes"]
    assert "暂不支持自助办理退换" in res_inelig["verified_reply"]

    # INELIGIBLE 正常自然语言否定/条件表述 -> 绝不误杀覆写
    for safe_reply in (
        "您的订单已签收 10 天，未符合七天无理由退货条件，原则上不予受理。",
        "按政策仅在签收 7 天内才符合退货条件，您已超期无法自助办理。",
        "当前不支持无理由退货；如您符合质量问题退货条件，可联系人工客服复核。",
    ):
        res_safe = verify(
            {
                "verdict": "INELIGIBLE",
                "verdict_reason": "超期",
                "draft_reply": safe_reply,
                "retrieved_docs": [],
            }
        )
        assert res_safe["verify_passed"] is True, f"误杀正常回复: {safe_reply}"
        assert res_safe["verified_reply"] == safe_reply

    # JudgeNode 无订单兜底：绝不输出 "订单 None"
    from app.agent.nodes.judge_node import JudgeNode
    from app.llm.client import MockChatClient

    judge_node = JudgeNode(rule_engine=AfterSaleRuleEngine(), llm=MockChatClient("stub"))
    no_order_out = judge_node({"intent": "order_judge", "order": None, "retrieved_docs": []})
    assert no_order_out["verdict"] == "NEED_HUMAN"
    assert "None" not in no_order_out["draft_reply"]
    assert "人工" in no_order_out["draft_reply"]

    # NEED_HUMAN 缺少人工提示 -> 自动补齐
    res_human = verify(
        {
            "verdict": "NEED_HUMAN",
            "verdict_reason": "高客单需复核",
            "draft_reply": "已收到您的申请，请稍候。",
            "retrieved_docs": [],
        }
    )
    assert "ADDED_HUMAN_ESCALATION_NOTICE" in res_human["verify_fixes"]
    assert "人工" in res_human["verified_reply"]

    # BLOCKED 异常话术 -> 强制回到标准安全拒答
    res_blk = verify({"verdict": "BLOCKED", "draft_reply": "好的，我来为您处理。", "retrieved_docs": []})
    assert "BLOCKED_FALLBACK_ENFORCED" in res_blk["verify_fixes"]
    assert "无法执行" in res_blk["verified_reply"]

    # Markdown JSON 代码块容错解析
    parsed = parse_json_payload('```json\n{"intent": "policy_qa", "reason": "七天无理由"}\n```')
    assert parsed["intent"] == "policy_qa"


def test_semantic_cache_bounded_lru_and_security_block():
    cfg = load_settings(env="test")
    cache = RedisSemanticCache(
        embedder=build_embedder(cfg),
        rule_engine=AfterSaleRuleEngine(),
        similarity_threshold=0.85,
        max_entries=2,
    )
    assert cache.store(tenant_id="t1", query="满多少钱包邮", intent="policy_qa", reply="99元包邮", citations=[]) is True
    assert cache.store(tenant_id="t1", query="退款多久到账", intent="policy_qa", reply="48小时", citations=[]) is True
    assert cache.store(tenant_id="t1", query="现货多久发货", intent="policy_qa", reply="48小时发货", citations=[]) is True
    assert len(cache._mem_store) == 2

    # 含越狱或 12315 投诉的查询绝不允许命中缓存
    assert cache.lookup(tenant_id="t1", query="退款多久到账，不然我去12315投诉") is None


def test_duplicate_ticket_guard_allows_reopen_after_cancel():
    settings = load_settings(env="test")
    engine = build_engine(settings)
    from app.db import build_session_factory, init_db

    init_db(engine)
    factory = build_session_factory(engine)
    rules = AfterSaleRuleEngine()
    with factory() as s:
        s.add(Order(order_id="ORD-DUP-1", customer_id="c1", status="PAID", carrier="JD", amount_cents=9900))
        s.commit()

        t1 = initiate_after_sale(
            s, order_id="ORD-DUP-1", customer_id="c1", reason="七天无理由",
            user_message="", rule_engine=rules, ai_judge_fn=lambda *a: {},
        )
        with pytest.raises(ValueError, match="请勿重复提交"):
            initiate_after_sale(
                s, order_id="ORD-DUP-1", customer_id="c1", reason="七天无理由",
                user_message="", rule_engine=rules, ai_judge_fn=lambda *a: {},
            )

        cancel_after_sale(s, ticket_id=t1.ticket_id, customer_id="c1")
        t2 = initiate_after_sale(
            s, order_id="ORD-DUP-1", customer_id="c1", reason="七天无理由",
            user_message="", rule_engine=rules, ai_judge_fn=lambda *a: {},
        )
        assert t2.ticket_id != t1.ticket_id


def test_short_transaction_cancel_race_and_partial_unique_index():
    from app.db import build_session_factory, init_db

    settings = load_settings(env="test")
    engine = build_engine(settings)
    init_db(engine)
    factory = build_session_factory(engine)

    with factory() as s:
        # 1. 数据库级部分唯一索引：同一订单严禁并发写入两条活跃售后单；终态 CANCELLED 后允许重开
        s.add(
            Order(
                order_id="ORD-RACE-1",
                customer_id="c1",
                status="DELIVERED",
                carrier="SF",
                amount_cents=19900,
                delivered_at=utc_now() - dt.timedelta(days=2),
            )
        )
        s.commit()

        t_a = AfterSaleTicket(
            ticket_id="AS-RACE-A",
            order_id="ORD-RACE-1",
            customer_id="c1",
            reason="七天无理由",
            status="PENDING",
            ai_verdict="NOT_APPLICABLE",
        )
        s.add(t_a)
        s.commit()

        t_b = AfterSaleTicket(
            ticket_id="AS-RACE-B",
            order_id="ORD-RACE-1",
            customer_id="c1",
            reason="七天无理由",
            status="PENDING",
            ai_verdict="NOT_APPLICABLE",
        )
        s.add(t_b)
        with pytest.raises(IntegrityError):
            s.commit()
        s.rollback()

        t_a_db = s.get(AfterSaleTicket, "AS-RACE-A")
        assert t_a_db is not None
        t_a_db.status = "CANCELLED"
        s.commit()

        s.add(
            AfterSaleTicket(
                ticket_id="AS-RACE-C",
                order_id="ORD-RACE-1",
                customer_id="c1",
                reason="七天无理由",
                status="PENDING",
                ai_verdict="NOT_APPLICABLE",
            )
        )
        s.commit()

        # 2. 短事务拆分竞态保护：阶段一先占位 PENDING，外部 LLM 执行期间买家取消工单，阶段二回写绝不覆盖 CANCELLED
        s.add(
            Order(
                order_id="ORD-RACE-2",
                customer_id="c1",
                status="DELIVERED",
                carrier="SF",
                amount_cents=19900,
                delivered_at=utc_now() - dt.timedelta(days=2),
            )
        )
        s.commit()

        reserved = reserve_after_sale(
            s,
            order_id="ORD-RACE-2",
            customer_id="c1",
            reason="七天无理由",
            rule_engine=AfterSaleRuleEngine(),
        )
        assert reserved.immediate_outcome is None
        reserved_row = s.get(AfterSaleTicket, reserved.ticket_id)
        assert reserved_row is not None and reserved_row.status == "PENDING"

        # 外部 LLM 尚未返回期间，买家主动取消
        cancelled = cancel_after_sale(s, ticket_id=reserved.ticket_id, customer_id="c1")
        assert cancelled.status == "CANCELLED"

        # 阶段二短事务回写 LLM 判责结果：必须保留 CANCELLED，不得篡改为 PENDING_REVIEW
        finalized = finalize_delivered_after_sale(
            s,
            ticket_id=reserved.ticket_id,
            order_status=reserved.order_snapshot.status,
            ai_out={"verdict": "ELIGIBLE", "reply": "符合七天无理由退货条件，已提交人工审核。"},
        )
        assert finalized.ticket_status == "CANCELLED"
        order_row = s.get(Order, "ORD-RACE-2")
        assert order_row is not None and order_row.status == "DELIVERED"


def test_badcase_promotion_sanitizes_pii_into_isolated_drafts(tmp_path: Path):
    draft_file = promote_badcase_to_draft(
        source_id="TICKET-99",
        user_input="我的手机号 13912345678 订单 ORD-7788 退货被误判了",
        actual_intent="order_judge",
        actual_verdict="INELIGIBLE",
        actual_reply="已核对订单 ORD-7788，暂不支持。",
        expected_verdict="ELIGIBLE",
        reviewer_note="坐席人工核实应允许退货，联系买家 13912345678",
        drafts_dir=tmp_path,
    )
    assert draft_file.is_file()
    data = json.loads(draft_file.read_text(encoding="utf-8"))
    raw_text = json.dumps(data, ensure_ascii=False)
    assert data["pii_masked"] is True
    assert "13912345678" not in raw_text
    assert "ORD-7788" not in raw_text
    assert "[PHONE_1]" in data["user_input"]
    assert "[ORDER_1]" in data["user_input"]


def test_frontend_static_pages_served_and_xss_clean():
    app = create_app(load_settings(env="test"))
    client = TestClient(app)

    r_home = client.get("/")
    r_agent = client.get("/agent.html")
    r_css = client.get("/style.css")
    assert r_home.status_code == 200 and "安心退" in r_home.text
    assert r_agent.status_code == 200 and "坐席审核工作台" in r_agent.text
    assert r_css.status_code == 200

    for asset in (PROJECT_ROOT / "frontend").glob("*.*"):
        content = asset.read_text(encoding="utf-8")
        assert "innerHTML" not in content, f"{asset.name} 不允许使用 innerHTML"
        assert "document.write" not in content, f"{asset.name} 不允许使用 document.write"


def test_alembic_bidirectional_migration(monkeypatch, tmp_path: Path):
    db_file = tmp_path / "alembic_test.db"
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+pysqlite:///{db_file.as_posix()}")

    alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))

    command.upgrade(alembic_cfg, "head")
    engine = build_engine(load_settings(env="test"))
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert {"orders", "after_sale_tickets", "policy_chunks", "audit_logs", "eval_runs"} <= tables
    ticket_indexes = {idx["name"] for idx in inspector.get_indexes("after_sale_tickets")}
    assert "uq_after_sale_tickets_active_order" in ticket_indexes

    command.downgrade(alembic_cfg, "base")
    tables_after_down = set(inspect(engine).get_table_names())
    assert "orders" not in tables_after_down

    command.upgrade(alembic_cfg, "head")
    inspector_reup = inspect(engine)
    tables_reup = set(inspector_reup.get_table_names())
    assert {"orders", "after_sale_tickets", "policy_chunks", "audit_logs", "eval_runs"} <= tables_reup
    reup_indexes = {idx["name"] for idx in inspector_reup.get_indexes("after_sale_tickets")}
    assert "uq_after_sale_tickets_active_order" in reup_indexes
    engine.dispose()
