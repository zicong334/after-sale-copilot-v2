"""0001 initial schema for after-sale-copilot v2 (5 core tables).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-03
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "orders",
        sa.Column("order_id", sa.String(length=64), primary_key=True),
        sa.Column("customer_id", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("carrier", sa.String(length=32), nullable=False, server_default="YTO"),
        sa.Column("category", sa.String(length=64), nullable=False, server_default="普通服饰"),
        sa.Column("amount_cents", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_orders_customer_id", "orders", ["customer_id"])
    op.create_index("ix_orders_status", "orders", ["status"])

    op.create_table(
        "after_sale_tickets",
        sa.Column("ticket_id", sa.String(length=64), primary_key=True),
        sa.Column("order_id", sa.String(length=64), nullable=False),
        sa.Column("customer_id", sa.String(length=64), nullable=False),
        sa.Column("reason", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="PENDING"),
        sa.Column("ai_verdict", sa.String(length=32), nullable=False, server_default="NOT_APPLICABLE"),
        sa.Column("ai_evidence", sa.Text(), nullable=False, server_default=""),
        sa.Column("agent_suggestion", sa.Text(), nullable=False, server_default=""),
        sa.Column("reviewer_id", sa.String(length=64), nullable=True),
        sa.Column("review_note", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_after_sale_tickets_order_id", "after_sale_tickets", ["order_id"])
    op.create_index("ix_after_sale_tickets_customer_id", "after_sale_tickets", ["customer_id"])
    op.create_index("ix_after_sale_tickets_status", "after_sale_tickets", ["status"])

    op.create_table(
        "policy_chunks",
        sa.Column("clause_id", sa.String(length=32), primary_key=True),
        sa.Column("title", sa.String(length=128), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding_model", sa.String(length=64), nullable=False, server_default="BAAI/bge-m3"),
        sa.Column("embedding_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "audit_logs",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("trace_id", sa.String(length=64), nullable=False),
        sa.Column("customer_id", sa.String(length=64), nullable=False),
        sa.Column("order_id", sa.String(length=64), nullable=True),
        sa.Column("intent", sa.String(length=32), nullable=False),
        sa.Column("verdict", sa.String(length=32), nullable=False),
        sa.Column("user_query", sa.Text(), nullable=False),
        sa.Column("reply_text", sa.Text(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_audit_logs_trace_id", "audit_logs", ["trace_id"])
    op.create_index("ix_audit_logs_customer_id", "audit_logs", ["customer_id"])
    op.create_index("ix_audit_logs_expires_at", "audit_logs", ["expires_at"])

    op.create_table(
        "eval_runs",
        sa.Column("run_id", sa.String(length=64), primary_key=True),
        sa.Column("target_model", sa.String(length=64), nullable=False),
        sa.Column("judge_model", sa.String(length=64), nullable=False),
        sa.Column("total_cases", sa.Integer(), nullable=False),
        sa.Column("intent_accuracy", sa.Float(), nullable=False),
        sa.Column("retrieval_recall_at_k", sa.Float(), nullable=False),
        sa.Column("judgment_accuracy", sa.Float(), nullable=False),
        sa.Column("hallucination_block_rate", sa.Float(), nullable=False),
        sa.Column("p95_latency_ms", sa.Float(), nullable=False),
        sa.Column("summary_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("eval_runs")
    op.drop_index("ix_audit_logs_expires_at", table_name="audit_logs")
    op.drop_index("ix_audit_logs_customer_id", table_name="audit_logs")
    op.drop_index("ix_audit_logs_trace_id", table_name="audit_logs")
    op.drop_table("audit_logs")
    op.drop_table("policy_chunks")
    op.drop_index("ix_after_sale_tickets_status", table_name="after_sale_tickets")
    op.drop_index("ix_after_sale_tickets_customer_id", table_name="after_sale_tickets")
    op.drop_index("ix_after_sale_tickets_order_id", table_name="after_sale_tickets")
    op.drop_table("after_sale_tickets")
    op.drop_index("ix_orders_status", table_name="orders")
    op.drop_index("ix_orders_customer_id", table_name="orders")
    op.drop_table("orders")
