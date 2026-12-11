"""Copilot v2 只读 MCP 服务端（stdio transport）。

仅暴露三个只读查询/校验工具，绝不暴露写库、建单、审批或取消接口，
与后端「短事务行锁 + 原子条件更新保护终态」的写侧边界保持严格隔离。
"""
from __future__ import annotations

import argparse
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from sqlalchemy import select

from app.db import build_engine, build_session_factory, init_db
from app.models import AfterSaleTicket, Order
from app.order_flow import REOPEN_ALLOWED_STATUSES
from app.rag.embedder import build_embedder
from app.rag.hybrid_retriever import HybridPolicyRetriever, parse_policy_markdown
from app.rag.reranker import build_reranker
from app.rule_engine import AfterSaleRuleEngine
from app.seed import seed_demo_orders
from app.settings import PROJECT_ROOT, AppSettings, load_settings

_READONLY_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)


def build_mcp_server(
    settings: AppSettings | None = None,
    *,
    seed_demo: bool = False,
) -> FastMCP:
    """构建并绑定只读工具集的 FastMCP 实例。"""
    cfg = settings or load_settings()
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
    with session_factory() as session:
        if seed_demo:
            seed_demo_orders(session)
        retriever.index_docs(parse_policy_markdown(PROJECT_ROOT / "data" / "policies"), session=session)

    mcp = FastMCP("after-sale-copilot-v2-readonly")

    @mcp.tool(
        name="lookup_order",
        description="按 order_id 与 customer_id 只读查询本人订单与当前活跃售后单状态（严格校验归属）。",
        annotations=_READONLY_ANNOTATIONS,
    )
    def lookup_order(order_id: str, customer_id: str) -> dict[str, Any]:
        oid = str(order_id or "").strip()
        cid = str(customer_id or "").strip()
        if not oid or not cid:
            return {"found": False, "authorized": False, "error": "order_id 与 customer_id 均不能为空"}

        with session_factory() as session:
            order = session.get(Order, oid)
            if order is None or order.customer_id != cid:
                return {"found": False, "authorized": False, "error": "订单不存在或无权查看该订单"}
            active_ticket = session.execute(
                select(AfterSaleTicket)
                .where(AfterSaleTicket.order_id == order.order_id)
                .where(AfterSaleTicket.status.notin_(REOPEN_ALLOWED_STATUSES))
                .limit(1)
            ).scalar_one_or_none()
            return {
                "found": True,
                "authorized": True,
                "order": {
                    "order_id": order.order_id,
                    "status": order.status,
                    "carrier": order.carrier,
                    "category": order.category,
                    "amount_cents": order.amount_cents,
                    "days_since_delivery": order.days_since_delivery(),
                    "active_ticket_id": active_ticket.ticket_id if active_ticket else None,
                    "active_ticket_status": active_ticket.status if active_ticket else None,
                },
            }

    @mcp.tool(
        name="search_policy",
        description="基于 BM25 + 向量召回 + RRF 融合 + Rerank 精排只读检索售后政策条款及引用。",
        annotations=_READONLY_ANNOTATIONS,
    )
    def search_policy(query: str, top_k: int = 3) -> dict[str, Any]:
        q = str(query or "").strip()
        if not q:
            return {"query": "", "count": 0, "citations": []}
        limit = max(1, min(10, int(top_k)))
        docs = retriever.search(q, top_k=limit)
        citations = [
            {
                "clause_id": d.clause_id,
                "title": d.title,
                "content": d.content,
                "score": round(float(d.score), 4),
            }
            for d in docs
        ]
        return {"query": q, "count": len(citations), "citations": citations}

    @mcp.tool(
        name="check_rule",
        description="使用声明式 YAML 规则引擎只读校验输入风控与售后资格底线（不修改数据库状态）。",
        annotations=_READONLY_ANNOTATIONS,
    )
    def check_rule(
        order_status: str,
        reason: str = "七天无理由",
        days_since_delivery: int | None = None,
        amount_cents: int = 0,
        category: str = "普通服饰",
        user_text: str = "",
    ) -> dict[str, Any]:
        input_res = rule_engine.check_input(user_text) if user_text else None
        if input_res and input_res.blocked:
            return {
                "verdict": "BLOCKED",
                "rule_id": input_res.hit_rules[0] if input_res.hit_rules else "SEC-BLOCK",
                "reason": input_res.reason,
                "input_blocked": True,
                "input_escalated": False,
                "hit_rules": input_res.hit_rules,
            }
        if input_res and input_res.escalate:
            return {
                "verdict": "NEED_HUMAN",
                "rule_id": input_res.hit_rules[0] if input_res.hit_rules else "SEC-ESCALATE",
                "reason": input_res.reason,
                "input_blocked": False,
                "input_escalated": True,
                "hit_rules": input_res.hit_rules,
            }
        elig = rule_engine.evaluate_return_eligibility(
            order_status=order_status,
            reason=reason,
            days_since_delivery=days_since_delivery,
            amount_cents=amount_cents,
            category=category,
        )
        return {
            "verdict": elig.verdict,
            "rule_id": elig.rule_id,
            "reason": elig.reason,
            "input_blocked": False,
            "input_escalated": False,
            "hit_rules": [elig.rule_id],
        }

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Copilot v2 只读 MCP 服务端 (stdio)")
    parser.add_argument("--seed-demo", action="store_true", help="初始化演示订单后启动服务")
    args = parser.parse_args()
    server = build_mcp_server(seed_demo=args.seed_demo)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
