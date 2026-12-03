"""订单售后核心状态机测试：覆盖待发货拦截、运输中拦件/拒收、已签收进AI判责、中途取消、人工终审。"""
from __future__ import annotations

import datetime as dt

import pytest

from app.db import build_engine, build_session_factory, init_db
from app.models import Order, utc_now
from app.order_flow import cancel_after_sale, initiate_after_sale, review_after_sale
from app.rule_engine import AfterSaleRuleEngine
from app.settings import load_settings


@pytest.fixture()
def db_session():
    settings = load_settings(env="test")
    engine = build_engine(settings)
    init_db(engine)
    factory = build_session_factory(engine)
    with factory() as s:
        yield s


def test_paid_order_intercepts_warehouse_without_llm(db_session):
    db_session.add(Order(order_id="ORD-PAID-1", customer_id="c1", status="PAID", carrier="JD", amount_cents=12000))
    db_session.commit()

    called = {"llm": False}

    def _ai(*_args):
        called["llm"] = True
        return {"verdict": "ELIGIBLE", "reply": "ok"}

    out = initiate_after_sale(
        db_session,
        order_id="ORD-PAID-1",
        customer_id="c1",
        reason="七天无理由",
        user_message="还没发货我要退",
        rule_engine=AfterSaleRuleEngine(),
        ai_judge_fn=_ai,
    )
    assert out.used_llm is False
    assert called["llm"] is False
    assert out.ticket_status == "PENDING_REVIEW"


def test_shipped_order_jd_intercepts_while_yto_guides_reject(db_session):
    db_session.add(Order(order_id="ORD-JD-1", customer_id="c1", status="SHIPPED", carrier="JD", amount_cents=15000))
    db_session.add(Order(order_id="ORD-YTO-1", customer_id="c1", status="SHIPPED", carrier="YTO", amount_cents=15000))
    db_session.commit()
    rules = AfterSaleRuleEngine()

    out_jd = initiate_after_sale(
        db_session, order_id="ORD-JD-1", customer_id="c1", reason="七天无理由",
        user_message="", rule_engine=rules, ai_judge_fn=lambda *a: {},
    )
    out_yto = initiate_after_sale(
        db_session, order_id="ORD-YTO-1", customer_id="c1", reason="七天无理由",
        user_message="", rule_engine=rules, ai_judge_fn=lambda *a: {},
    )
    assert out_jd.used_llm is False and out_jd.ticket_status == "INTERCEPTING"
    assert out_yto.used_llm is False and out_yto.ticket_status == "PENDING_REVIEW"
    assert "拒收" in out_yto.message


def test_delivered_order_invokes_ai_and_requires_human_review(db_session):
    now = utc_now()
    db_session.add(
        Order(
            order_id="ORD-DEL-1",
            customer_id="c1",
            status="DELIVERED",
            carrier="SF",
            amount_cents=18000,
            delivered_at=now - dt.timedelta(days=2),
        )
    )
    db_session.commit()

    out = initiate_after_sale(
        db_session,
        order_id="ORD-DEL-1",
        customer_id="c1",
        reason="七天无理由",
        user_message="刚签收2天不想要了",
        rule_engine=AfterSaleRuleEngine(),
        ai_judge_fn=lambda *a: {
            "verdict": "ELIGIBLE",
            "reply": "符合条件，已提交人工审核",
            "citations": [{"clause_id": "RP-01", "title": "七天无理由退货"}],
        },
    )
    assert out.used_llm is True
    assert out.ticket_status == "PENDING_REVIEW"
    assert db_session.get(Order, "ORD-DEL-1").status == "DELIVERED"  # AI 判责绝不自动打款

    reviewed = review_after_sale(db_session, ticket_id=out.ticket_id, reviewer_id="agent-1", approve=True, note="核实通过")
    assert reviewed.status == "APPROVED"
    assert db_session.get(Order, "ORD-DEL-1").status == "REFUNDED"

    with pytest.raises(ValueError, match="终态"):
        review_after_sale(db_session, ticket_id=out.ticket_id, reviewer_id="agent-2", approve=False)


def test_buyer_can_cancel_midway(db_session):
    db_session.add(Order(order_id="ORD-CAN-1", customer_id="c1", status="PAID", carrier="JD", amount_cents=9900))
    db_session.commit()
    out = initiate_after_sale(
        db_session, order_id="ORD-CAN-1", customer_id="c1", reason="七天无理由",
        user_message="", rule_engine=AfterSaleRuleEngine(), ai_judge_fn=lambda *a: {},
    )
    cancelled = cancel_after_sale(db_session, ticket_id=out.ticket_id, customer_id="c1")
    assert cancelled.status == "CANCELLED"
