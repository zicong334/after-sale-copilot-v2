"""幂等演示订单初始化脚本（python -m app.seed）。

覆盖核心售后主流程全部分支，便于本地/一键演示：
- 待发货 (PAID)          -> 仓库直接拦截
- 运输中 (SHIPPED, JD)   -> 支持在途拦件
- 运输中 (SHIPPED, YTO)  -> 不支持拦件，引导拒收
- 已签收 2 天 普通服饰    -> AI 判责 ELIGIBLE（提交人工审核）
- 已签收 10 天 普通服饰   -> AI 判责 INELIGIBLE（超 7 天无理由）
- 已签收 3 天 贴身衣物    -> 无理由 INELIGIBLE / 质量问题 ELIGIBLE
- 已签收 2 天 899 元大衣  -> 高客单 NEED_HUMAN（禁止 AI 放行初判，强制专席复核）
"""
from __future__ import annotations

import datetime as dt

from sqlalchemy.orm import Session

from app.db import build_engine, build_session_factory, init_db
from app.models import Order, utc_now
from app.settings import load_settings


def seed_demo_orders(session: Session) -> int:
    """幂等写入演示订单，已存在的订单跳过不覆盖。返回本次新增条数。"""
    now = utc_now()
    demo_orders = [
        Order(
            order_id="ORD-DEMO-PAID",
            customer_id="buyer-1",
            status="PAID",
            carrier="JD",
            category="普通服饰",
            amount_cents=15900,
            created_at=now - dt.timedelta(hours=3),
            delivered_at=None,
        ),
        Order(
            order_id="ORD-DEMO-JD",
            customer_id="buyer-1",
            status="SHIPPED",
            carrier="JD",
            category="普通服饰",
            amount_cents=23900,
            created_at=now - dt.timedelta(days=1),
            delivered_at=None,
        ),
        Order(
            order_id="ORD-DEMO-YTO",
            customer_id="buyer-1",
            status="SHIPPED",
            carrier="YTO",
            category="普通服饰",
            amount_cents=12900,
            created_at=now - dt.timedelta(days=2),
            delivered_at=None,
        ),
        Order(
            order_id="ORD-DEMO-OK",
            customer_id="buyer-1",
            status="DELIVERED",
            carrier="SF",
            category="普通服饰",
            amount_cents=19900,
            created_at=now - dt.timedelta(days=5),
            delivered_at=now - dt.timedelta(days=2),
        ),
        Order(
            order_id="ORD-DEMO-EXPIRED",
            customer_id="buyer-1",
            status="DELIVERED",
            carrier="SF",
            category="普通服饰",
            amount_cents=16800,
            created_at=now - dt.timedelta(days=14),
            delivered_at=now - dt.timedelta(days=10),
        ),
        Order(
            order_id="ORD-DEMO-UNDERWEAR",
            customer_id="buyer-1",
            status="DELIVERED",
            carrier="JD",
            category="贴身衣物",
            amount_cents=8900,
            created_at=now - dt.timedelta(days=6),
            delivered_at=now - dt.timedelta(days=3),
        ),
        Order(
            order_id="ORD-DEMO-HIGHVAL",
            customer_id="buyer-1",
            status="DELIVERED",
            carrier="SF",
            category="普通服饰",
            amount_cents=89900,
            created_at=now - dt.timedelta(days=4),
            delivered_at=now - dt.timedelta(days=2),
        ),
        Order(
            order_id="ORD-DEMO-OTHER",
            customer_id="buyer-2",
            status="DELIVERED",
            carrier="SF",
            category="普通服饰",
            amount_cents=29900,
            created_at=now - dt.timedelta(days=5),
            delivered_at=now - dt.timedelta(days=2),
        ),
    ]

    inserted = 0
    for order in demo_orders:
        if session.get(Order, order.order_id) is None:
            session.add(order)
            inserted += 1
    if inserted:
        session.commit()
    return inserted


if __name__ == "__main__":
    cfg = load_settings()
    engine = build_engine(cfg)
    init_db(engine)
    factory = build_session_factory(engine)
    with factory() as s:
        added = seed_demo_orders(s)
    print(f"[seed] env={cfg.env}, inserted_demo_orders={added}")
