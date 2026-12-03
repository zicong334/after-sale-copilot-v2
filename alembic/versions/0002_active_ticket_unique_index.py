"""0002 add partial unique index for active after-sale ticket per order.

Revision ID: 0002_active_ticket_unique_index
Revises: 0001_initial_schema
Create Date: 2026-12-03
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002_active_ticket_unique_index"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "uq_after_sale_tickets_active_order",
        "after_sale_tickets",
        ["order_id"],
        unique=True,
        sqlite_where=sa.text("status NOT IN ('CANCELLED', 'REJECTED', 'REJECTED_BY_POLICY')"),
        postgresql_where=sa.text("status NOT IN ('CANCELLED', 'REJECTED', 'REJECTED_BY_POLICY')"),
    )


def downgrade() -> None:
    op.drop_index("uq_after_sale_tickets_active_order", table_name="after_sale_tickets")
