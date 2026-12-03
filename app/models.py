"""精简数据模型（核心 5 张表）：Order / AfterSaleTicket / PolicyChunk / AuditLog / EvalRun。

生产环境统一基于 PostgreSQL 16 (+ pgvector 扩展)，结构清晰易讲透。
"""
from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import DateTime, Float, Index, Integer, String, Text, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


class Base(DeclarativeBase):
    pass


class Order(Base):
    """订单主表：记录订单物流状态、品类、金额与真实签收时间。"""

    __tablename__ = "orders"

    order_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_id: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)  # PAID / SHIPPED / DELIVERED / REFUNDED
    carrier: Mapped[str] = mapped_column(String(32), default="YTO")  # JD / SF / YTO / ZTO
    category: Mapped[str] = mapped_column(String(64), default="普通服饰")
    amount_cents: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    delivered_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def days_since_delivery(self, now: dt.datetime | None = None) -> int | None:
        if self.delivered_at is None:
            return None
        ref = now or utc_now()
        delivered = self.delivered_at
        if delivered.tzinfo is None:
            delivered = delivered.replace(tzinfo=dt.timezone.utc)
        delta = ref - delivered
        return max(0, delta.days)


class AfterSaleTicket(Base):
    """售后工单与审核建议表：完整承接售后状态流转（赔付必经人工审核，库级约束单订单至多一条活跃售后单）。"""

    __tablename__ = "after_sale_tickets"
    __table_args__ = (
        Index(
            "uq_after_sale_tickets_active_order",
            "order_id",
            unique=True,
            sqlite_where=text("status NOT IN ('CANCELLED', 'REJECTED', 'REJECTED_BY_POLICY')"),
            postgresql_where=text("status NOT IN ('CANCELLED', 'REJECTED', 'REJECTED_BY_POLICY')"),
        ),
    )

    ticket_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("AS"))
    order_id: Mapped[str] = mapped_column(String(64), index=True)
    customer_id: Mapped[str] = mapped_column(String(64), index=True)
    reason: Mapped[str] = mapped_column(String(64), default="")
    # 状态流转：PENDING -> INTERCEPTING / PENDING_REVIEW / REJECTED_BY_POLICY / ESCALATED -> APPROVED / REJECTED / CANCELLED
    status: Mapped[str] = mapped_column(String(32), index=True, default="PENDING")
    # AI 判责结论：ELIGIBLE / INELIGIBLE / NEED_HUMAN / INFO_ONLY / BLOCKED / NOT_APPLICABLE
    ai_verdict: Mapped[str] = mapped_column(String(32), default="NOT_APPLICABLE")
    ai_evidence: Mapped[str] = mapped_column(Text, default="")
    agent_suggestion: Mapped[str] = mapped_column(Text, default="")
    reviewer_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    review_note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class PolicyChunk(Base):
    """政策条款向量表：存储店铺政策原文及 BGE Embedding 向量 JSON（PG 生产环境可映射为 pgvector 列）。"""

    __tablename__ = "policy_chunks"

    clause_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    title: Mapped[str] = mapped_column(String(128))
    content: Mapped[str] = mapped_column(Text)
    embedding_model: Mapped[str] = mapped_column(String(64), default="BAAI/bge-m3")
    embedding_json: Mapped[str] = mapped_column(Text, default="[]")
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AuditLog(Base):
    """问答与判责审计日志表：内置 expires_at 过期字段，支持定期清理防表膨胀。"""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(64), index=True)
    customer_id: Mapped[str] = mapped_column(String(64), index=True)
    order_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    intent: Mapped[str] = mapped_column(String(32))
    verdict: Mapped[str] = mapped_column(String(32))
    user_query: Mapped[str] = mapped_column(Text)
    reply_text: Mapped[str] = mapped_column(Text)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    expires_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), index=True)


class EvalRun(Base):
    """离线评测记录表：持久化每次模型/检索迭代的北极星指标。"""

    __tablename__ = "eval_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("EVAL"))
    target_model: Mapped[str] = mapped_column(String(64))
    judge_model: Mapped[str] = mapped_column(String(64))
    total_cases: Mapped[int] = mapped_column(Integer)
    intent_accuracy: Mapped[float] = mapped_column(Float)
    retrieval_recall_at_k: Mapped[float] = mapped_column(Float)
    judgment_accuracy: Mapped[float] = mapped_column(Float)
    hallucination_block_rate: Mapped[float] = mapped_column(Float)
    p95_latency_ms: Mapped[float] = mapped_column(Float)
    summary_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
