"""极简 6 接口 FastAPI 端到端测试。"""
from __future__ import annotations

import datetime as dt

from fastapi.testclient import TestClient

from app.main import create_app
from app.models import Order, utc_now
from app.settings import load_settings


def test_six_core_endpoints_end_to_end():
    app = create_app(load_settings(env="test"))
    with app.state.session_factory() as s:
        s.add(
            Order(
                order_id="ORD-E2E-1",
                customer_id="buyer-1",
                status="DELIVERED",
                carrier="JD",
                category="普通服饰",
                amount_cents=19900,
                delivered_at=utc_now() - dt.timedelta(days=2),
            )
        )
        s.add(
            Order(
                order_id="ORD-E2E-2",
                customer_id="buyer-1",
                status="PAID",
                carrier="JD",
                category="普通服饰",
                amount_cents=9900,
            )
        )
        s.commit()

    client = TestClient(app)

    # 1. 健康检查
    assert client.get("/health").status_code == 200

    # 2. 政策问答 + 语义缓存命中
    r1 = client.post(
        "/api/v2/after-sales/consult",
        json={"customer_id": "buyer-1", "query": "七天无理由退货运费谁承担？"},
    )
    assert r1.status_code == 200
    assert r1.json()["cache_hit"] is False
    assert "买家承担" in r1.json()["reply"]

    r2 = client.post(
        "/api/v2/after-sales/consult",
        json={"customer_id": "buyer-2", "query": "七天无理由退货运费谁承担"},
    )
    assert r2.status_code == 200
    assert r2.json()["cache_hit"] is True

    # 3. 发起已签收订单售后 -> 走 AI 判责 -> 人工审核通过
    r_init = client.post(
        "/api/v2/after-sales/initiate",
        json={
            "order_id": "ORD-E2E-1",
            "customer_id": "buyer-1",
            "reason": "七天无理由",
            "user_message": "刚签收2天，吊牌完好申请退货",
        },
    )
    assert r_init.status_code == 200
    body = r_init.json()
    assert body["used_llm"] is True
    assert body["ai_verdict"] == "ELIGIBLE"
    assert body["ticket_status"] == "PENDING_REVIEW"

    r_rev = client.post(
        f"/api/v2/after-sales/{body['ticket_id']}/review",
        json={"reviewer_id": "agent-01", "approve": True, "note": "审核通过"},
    )
    assert r_rev.status_code == 200
    assert r_rev.json()["status"] == "APPROVED"

    # 4. 发起未发货订单售后 -> 买家主动取消
    r_paid = client.post(
        "/api/v2/after-sales/initiate",
        json={"order_id": "ORD-E2E-2", "customer_id": "buyer-1", "reason": "七天无理由"},
    )
    assert r_paid.status_code == 200 and r_paid.json()["used_llm"] is False
    r_cancel = client.post(
        f"/api/v2/after-sales/{r_paid.json()['ticket_id']}/cancel",
        json={"customer_id": "buyer-1"},
    )
    assert r_cancel.status_code == 200 and r_cancel.json()["status"] == "CANCELLED"

    # 5. 知识库热更新（自动清理语义缓存）
    r_kb = client.post("/api/v2/kb/reload")
    assert r_kb.status_code == 200 and r_kb.json()["reloaded_clauses"] == 18

    # 6. Prometheus 指标暴露
    r_met = client.get("/metrics")
    assert r_met.status_code == 200 and "aftersale_requests_total" in r_met.text
