"""售后 Copilot v2 FastAPI 服务入口（工厂模式、三档热备容灾、RBAC/租户隔离、PII 脱敏落库与可观测指标）。"""
from __future__ import annotations

from collections import deque
import datetime as dt
import threading
import time
import uuid
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.agent.workflow import AfterSaleWorkflow
from app.db import build_engine, build_session_factory, init_db, purge_expired_audit_logs
from app.llm.client import build_fallback_llm, build_target_llm
from app.llm.router import FailoverChatLLM
from app.models import AfterSaleTicket, AuditLog, Order, utc_now
from app.order_flow import (
    cancel_after_sale,
    finalize_delivered_after_sale,
    reserve_after_sale,
    review_after_sale,
)
from app.pii import MaskingChatLLM, PIIMasker
from app.rag.embedder import build_embedder
from app.rag.hybrid_retriever import HybridPolicyRetriever, parse_policy_markdown
from app.rag.reranker import build_reranker
from app.rag.semantic_cache import RedisSemanticCache
from app.rule_engine import AfterSaleRuleEngine
from app.security import (
    DEMO_ACCOUNTS,
    assert_agent_role,
    assert_customer_scope,
    assert_tenant_scope,
    create_access_token,
    optional_auth_header,
    resolve_identity,
    validate_security_config,
)
from app.settings import PROJECT_ROOT, AppSettings, load_settings


class DemoTokenRequest(BaseModel):
    account_id: str = Field(..., min_length=1, max_length=64)


class InitiateRequest(BaseModel):
    order_id: str = Field(..., min_length=3, max_length=64)
    customer_id: str = Field(..., min_length=1, max_length=64)
    reason: str = Field(default="七天无理由", max_length=64)
    user_message: str = Field(default="", max_length=2000)


class ConsultRequest(BaseModel):
    customer_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(default="default", max_length=64)
    query: str = Field(..., min_length=1, max_length=2000)
    order_id: str | None = Field(default=None, max_length=64)


class CancelRequest(BaseModel):
    customer_id: str = Field(..., min_length=1, max_length=64)


class ReviewRequest(BaseModel):
    reviewer_id: str = Field(..., min_length=1, max_length=64)
    approve: bool
    note: str = Field(default="", max_length=500)


def _try_build_redis(redis_url: str) -> Any:
    if not redis_url:
        return None
    try:
        import redis

        client = redis.Redis.from_url(redis_url, decode_responses=True)
        client.ping()
        return client
    except Exception:
        return None


def create_app(settings: AppSettings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    validate_security_config(cfg.env)

    engine = build_engine(cfg)
    init_db(engine)
    session_factory = build_session_factory(engine)

    rule_engine = AfterSaleRuleEngine()
    embedder = build_embedder(cfg)
    reranker = build_reranker(cfg)
    retriever = HybridPolicyRetriever(
        embedder=embedder,
        reranker=reranker,
        rrf_k=cfg.rrf_k,
        top_k_recall=cfg.top_k_recall,
        top_k_final=cfg.top_k_final,
        similarity_threshold=cfg.rag_similarity_threshold,
    )
    with session_factory() as s:
        retriever.index_docs(parse_policy_markdown(PROJECT_ROOT / "data" / "policies"), session=s)

    redis_client = _try_build_redis(cfg.redis_url)
    sem_cache = RedisSemanticCache(
        embedder=embedder,
        rule_engine=rule_engine,
        redis_client=redis_client,
        key_prefix=cfg.redis_key_prefix,
        similarity_threshold=cfg.cache_similarity_threshold,
        ttl_seconds=cfg.cache_ttl_seconds,
        ttl_jitter_ratio=cfg.cache_ttl_jitter_ratio,
    )
    raw_llm = build_target_llm(cfg)
    fallback_llm = build_fallback_llm(cfg)
    failover_llm = FailoverChatLLM(primary=raw_llm, fallback=fallback_llm)
    llm = MaskingChatLLM(failover_llm, rule_engine=rule_engine)
    workflow = AfterSaleWorkflow(rule_engine=rule_engine, retriever=retriever, llm=llm)

    metrics_lock = threading.Lock()
    metrics_state: dict[str, Any] = {
        "requests_total": 0,
        "errors_5xx_total": 0,
        "errors_4xx_total": 0,
        "cache_hits_total": 0,
        "latencies_ms": deque(maxlen=1000),
    }

    def _record_latency(elapsed_ms: float) -> None:
        with metrics_lock:
            metrics_state["latencies_ms"].append(elapsed_ms)

    def _inc_counter(name: str) -> None:
        with metrics_lock:
            metrics_state[name] += 1

    def _write_masked_audit(
        *,
        trace_id: str,
        customer_id: str,
        order_id: str | None,
        intent: str,
        verdict: str,
        user_query: str,
        reply_text: str,
        latency_ms: float,
    ) -> None:
        """审计落库前强制 PII 脱敏，防止手机号、身份证号、订单号明文滞留审计表。"""
        masker = PIIMasker(rule_engine)
        safe_query = masker.mask(user_query)
        safe_reply = masker.mask(reply_text)
        with session_factory() as s:
            now = utc_now()
            s.add(
                AuditLog(
                    trace_id=trace_id,
                    customer_id=customer_id,
                    order_id=order_id,
                    intent=intent,
                    verdict=verdict,
                    user_query=safe_query,
                    reply_text=safe_reply,
                    latency_ms=latency_ms,
                    created_at=now,
                    expires_at=now + dt.timedelta(days=cfg.audit_retention_days),
                )
            )
            s.commit()

    app = FastAPI(title="After-Sale Copilot v2", version="2.0.0")
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.retriever = retriever
    app.state.cache = sem_cache
    app.state.llm_router = failover_llm
    app.state.workflow = workflow

    @app.middleware("http")
    async def track_http_errors(request: Request, call_next: Any) -> Response:
        try:
            response = await call_next(request)
        except Exception:
            _inc_counter("errors_5xx_total")
            raise
        if response.status_code >= 500:
            _inc_counter("errors_5xx_total")
        elif response.status_code >= 400:
            _inc_counter("errors_4xx_total")
        return response

    # 演示辅助接口：签发本地演示 JWT（严格仅限 dev / test，uat 与 prod 一律禁用）
    @app.post("/api/v2/auth/demo-token")
    def api_demo_token(req: DemoTokenRequest) -> dict[str, Any]:
        if cfg.env not in {"dev", "test"}:
            raise HTTPException(status_code=403, detail="预发及生产环境禁用演示令牌签发接口")
        account = DEMO_ACCOUNTS.get(req.account_id)
        if account is None:
            raise HTTPException(status_code=404, detail=f"未找到演示账号: {req.account_id}")
        token = create_access_token(
            sub=req.account_id,
            role=account["role"],
            tenant_id=account.get("tenant_id", "default"),
            app_env=cfg.env,
        )
        return {
            "token": token,
            "account_id": req.account_id,
            "role": account["role"],
            "tenant_id": account.get("tenant_id", "default"),
            "display_name": account["display_name"],
        }

    # 演示/工作台查询接口：列出订单与售后工单（严格按角色与客户归属过滤）
    @app.get("/api/v2/orders")
    def api_list_orders(
        customer_id: str | None = None,
        authorization: str | None = Depends(optional_auth_header),
    ) -> dict[str, Any]:
        identity = resolve_identity(authorization, app_env=cfg.env)
        scoped_customer = identity.sub if (identity is not None and identity.role == "buyer") else customer_id

        with session_factory() as s:
            stmt = select(Order).order_by(Order.created_at.desc())
            if scoped_customer:
                stmt = stmt.where(Order.customer_id == scoped_customer)
            rows = s.execute(stmt).scalars().all()
            return {
                "orders": [
                    {
                        "order_id": o.order_id,
                        "customer_id": o.customer_id,
                        "status": o.status,
                        "carrier": o.carrier,
                        "category": o.category,
                        "amount_cents": o.amount_cents,
                        "days_since_delivery": o.days_since_delivery(),
                    }
                    for o in rows
                ]
            }

    @app.get("/api/v2/tickets")
    def api_list_tickets(
        customer_id: str | None = None,
        authorization: str | None = Depends(optional_auth_header),
    ) -> dict[str, Any]:
        identity = resolve_identity(authorization, app_env=cfg.env)
        scoped_customer = identity.sub if (identity is not None and identity.role == "buyer") else customer_id

        with session_factory() as s:
            stmt = select(AfterSaleTicket).order_by(AfterSaleTicket.created_at.desc())
            if scoped_customer:
                stmt = stmt.where(AfterSaleTicket.customer_id == scoped_customer)
            rows = s.execute(stmt).scalars().all()
            return {
                "tickets": [
                    {
                        "ticket_id": t.ticket_id,
                        "order_id": t.order_id,
                        "customer_id": t.customer_id,
                        "reason": t.reason,
                        "status": t.status,
                        "ai_verdict": t.ai_verdict,
                        "ai_evidence": t.ai_evidence,
                        "agent_suggestion": t.agent_suggestion,
                        "reviewer_id": t.reviewer_id,
                        "review_note": t.review_note,
                    }
                    for t in rows
                ]
            }

    # 接口 1：买家发起售后（短事务 1 占位释放连接 -> 脱离 DB 事务调用 AI 判责 -> 短事务 2 行锁回写）
    @app.post("/api/v2/after-sales/initiate")
    def api_initiate(
        req: InitiateRequest,
        authorization: str | None = Depends(optional_auth_header),
    ) -> dict[str, Any]:
        identity = resolve_identity(authorization, app_env=cfg.env)
        assert_customer_scope(identity, req.customer_id)
        _inc_counter("requests_total")
        t0 = time.perf_counter()

        # 短事务 1：锁定订单并落占位单，立即释放数据库连接
        with session_factory() as s:
            try:
                reserved = reserve_after_sale(
                    s,
                    order_id=req.order_id,
                    customer_id=req.customer_id,
                    reason=req.reason,
                    rule_engine=rule_engine,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        if reserved.immediate_outcome is not None:
            outcome = reserved.immediate_outcome
        else:
            # 脱离数据库事务调用外部大模型，避免长事务占满连接池
            snap = reserved.order_snapshot
            try:
                ai_out = dict(
                    workflow.run(
                        user_input=req.user_message or f"订单 {snap.order_id} 申请{req.reason}",
                        customer_id=req.customer_id,
                        order={
                            "order_id": snap.order_id,
                            "customer_id": snap.customer_id,
                            "status": snap.status,
                            "amount_cents": snap.amount_cents,
                            "category": snap.category,
                            "days_since_delivery": snap.days_since_delivery(),
                            "reason": req.reason,
                            "force_judge": True,
                        },
                    )
                )
            except Exception:
                with session_factory() as s:
                    finalize_delivered_after_sale(
                        s,
                        ticket_id=reserved.ticket_id,
                        order_status=snap.status,
                        ai_out={
                            "verdict": "NEED_HUMAN",
                            "reply": "智能判责服务暂不可用，已自动转交人工坐席处理。",
                            "evidence_summary": "",
                            "agent_suggestion": "AI 判责调用异常，已降级转人工审核。",
                            "citations": [],
                        },
                    )
                raise

            # 短事务 2：行锁工单回写判责结果
            with session_factory() as s:
                outcome = finalize_delivered_after_sale(
                    s,
                    ticket_id=reserved.ticket_id,
                    order_status=snap.status,
                    ai_out=ai_out,
                )

        _record_latency((time.perf_counter() - t0) * 1000.0)
        return {
            "ticket_id": outcome.ticket_id,
            "order_id": outcome.order_id,
            "order_status": outcome.order_status,
            "ticket_status": outcome.ticket_status,
            "used_llm": outcome.used_llm,
            "ai_verdict": outcome.ai_verdict,
            "message": outcome.message,
            "citations": outcome.citations,
        }

    # 接口 2：政策问答与售后智能协商（风控前置门禁 + BGE 向量语义缓存 + LangGraph 5 节点）
    @app.post("/api/v2/after-sales/consult")
    def api_consult(
        req: ConsultRequest,
        authorization: str | None = Depends(optional_auth_header),
    ) -> dict[str, Any]:
        identity = resolve_identity(authorization, app_env=cfg.env)
        assert_customer_scope(identity, req.customer_id)
        assert_tenant_scope(identity, req.tenant_id)
        _inc_counter("requests_total")
        t0 = time.perf_counter()

        order_dict: dict[str, Any] | None = None
        if req.order_id:
            with session_factory() as s:
                order = s.get(Order, req.order_id)
                if order is None or order.customer_id != req.customer_id:
                    raise HTTPException(status_code=404, detail="订单不存在或无权查询")
                order_dict = {
                    "order_id": order.order_id,
                    "customer_id": order.customer_id,
                    "status": order.status,
                    "amount_cents": order.amount_cents,
                    "category": order.category,
                    "days_since_delivery": order.days_since_delivery(),
                }

        # 语义缓存仅对无订单且通过安全/升级初筛的纯政策查询放行
        pre_check = rule_engine.check_input(req.query)
        if order_dict is None and not pre_check.blocked and not pre_check.escalate:
            cached = sem_cache.lookup(tenant_id=req.tenant_id, query=req.query)
            if cached is not None:
                elapsed = (time.perf_counter() - t0) * 1000.0
                _inc_counter("cache_hits_total")
                _record_latency(elapsed)
                cache_trace = f"tr-cache-{uuid.uuid4().hex[:10]}"
                _write_masked_audit(
                    trace_id=cache_trace,
                    customer_id=req.customer_id,
                    order_id=None,
                    intent="policy_qa",
                    verdict="INFO_ONLY",
                    user_query=req.query,
                    reply_text=cached.reply,
                    latency_ms=elapsed,
                )
                return {
                    "cache_hit": True,
                    "trace_id": cache_trace,
                    "intent": "policy_qa",
                    "verdict": "INFO_ONLY",
                    "reply": cached.reply,
                    "citations": cached.citations,
                }

        out = workflow.run(
            user_input=req.query,
            customer_id=req.customer_id,
            tenant_id=req.tenant_id,
            order=order_dict,
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        _record_latency(elapsed)

        if order_dict is None and out.get("intent") == "policy_qa":
            sem_cache.store(
                tenant_id=req.tenant_id,
                query=req.query,
                intent="policy_qa",
                reply=str(out.get("reply") or ""),
                citations=list(out.get("citations") or []),
            )

        _write_masked_audit(
            trace_id=str(out.get("trace_id") or ""),
            customer_id=req.customer_id,
            order_id=req.order_id,
            intent=str(out.get("intent") or ""),
            verdict=str(out.get("verdict") or ""),
            user_query=req.query,
            reply_text=str(out.get("reply") or ""),
            latency_ms=elapsed,
        )

        return {
            "cache_hit": False,
            "trace_id": out.get("trace_id"),
            "intent": out.get("intent"),
            "verdict": out.get("verdict"),
            "reply": out.get("reply"),
            "citations": out.get("citations") or [],
            "agent_suggestion": out.get("agent_suggestion"),
        }

    # 接口 3：买家主动取消售后
    @app.post("/api/v2/after-sales/{ticket_id}/cancel")
    def api_cancel(
        ticket_id: str,
        req: CancelRequest,
        authorization: str | None = Depends(optional_auth_header),
    ) -> dict[str, Any]:
        identity = resolve_identity(authorization, app_env=cfg.env)
        assert_customer_scope(identity, req.customer_id)
        with session_factory() as s:
            try:
                t = cancel_after_sale(s, ticket_id=ticket_id, customer_id=req.customer_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {"ticket_id": t.ticket_id, "status": t.status, "note": t.review_note}

    # 接口 4：人工坐席最终审核退款/赔付（赔付必经人工 + RBAC 严禁买家自审）
    @app.post("/api/v2/after-sales/{ticket_id}/review")
    def api_review(
        ticket_id: str,
        req: ReviewRequest,
        authorization: str | None = Depends(optional_auth_header),
    ) -> dict[str, Any]:
        identity = resolve_identity(authorization, app_env=cfg.env)
        assert_agent_role(identity)
        effective_reviewer = identity.sub if identity is not None else req.reviewer_id
        with session_factory() as s:
            try:
                t = review_after_sale(
                    s,
                    ticket_id=ticket_id,
                    reviewer_id=effective_reviewer,
                    approve=req.approve,
                    note=req.note,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {
                "ticket_id": t.ticket_id,
                "status": t.status,
                "reviewer_id": t.reviewer_id,
                "review_note": t.review_note,
            }

    # 接口 5：政策知识库热更新（重建 BGE 向量索引 + 清空对应租户语义缓存，仅坐席且限本租户）
    @app.post("/api/v2/kb/reload")
    def api_kb_reload(
        tenant_id: str = "default",
        authorization: str | None = Depends(optional_auth_header),
    ) -> dict[str, Any]:
        identity = resolve_identity(authorization, app_env=cfg.env)
        assert_agent_role(identity)
        assert_tenant_scope(identity, tenant_id)
        with session_factory() as s:
            count = retriever.index_docs(parse_policy_markdown(PROJECT_ROOT / "data" / "policies"), session=s)
        sem_cache.clear_tenant(tenant_id)
        rule_engine.reload()
        return {"reloaded_clauses": count, "embedding_model": embedder.model_name}

    # 运维清理接口：按 TTL 清理过期审计日志（仅坐席/运维角色可触发）
    @app.post("/api/v2/admin/audit/purge")
    def api_purge_audit(
        authorization: str | None = Depends(optional_auth_header),
    ) -> dict[str, Any]:
        identity = resolve_identity(authorization, app_env=cfg.env)
        assert_agent_role(identity)
        with session_factory() as s:
            deleted = purge_expired_audit_logs(s)
        return {"purged_count": deleted}

    # 接口 6：健康检查与 Prometheus 指标暴露
    @app.get("/health")
    def api_health() -> dict[str, Any]:
        return {"status": "ok", "env": cfg.env, "embedding_model": embedder.model_name}

    @app.get("/metrics")
    def api_metrics() -> Response:
        with metrics_lock:
            lats = sorted(metrics_state["latencies_ms"])
            req_total = metrics_state["requests_total"]
            err_5xx = metrics_state["errors_5xx_total"]
            err_4xx = metrics_state["errors_4xx_total"]
            hit_total = metrics_state["cache_hits_total"]
        p95 = lats[min(len(lats) - 1, int(len(lats) * 0.95))] if lats else 0.0
        body = "\n".join(
            [
                f"aftersale_requests_total {req_total}",
                f"aftersale_http_errors_total {err_5xx}",
                f"aftersale_http_5xx_errors_total {err_5xx}",
                f"aftersale_http_4xx_errors_total {err_4xx}",
                f"aftersale_cache_hits_total {hit_total}",
                f"aftersale_agent_latency_p95_ms {p95:.2f}",
            ]
        ) + "\n"
        return Response(content=body, media_type="text/plain; version=0.0.4")

    frontend_dir = PROJECT_ROOT / "frontend"
    if frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app
