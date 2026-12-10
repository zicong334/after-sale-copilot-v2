"""核心后端订单售后状态机（短事务拆解 + 行锁 + 库级部分唯一索引防并发重复建单）。

主流程：
1. 买家发起售后 -> 短事务锁定订单、校验归属与活跃单唯一性 -> 落 PENDING 占位（或直出拦截单）并立即提交释放连接；
2. 按订单物流状态分流：
   - PAID（待发货）    -> 后端直接拦截仓库发货 -> 转人工极速退款审核 (PENDING_REVIEW)，不调大模型
   - SHIPPED（运输中） -> 判断快递是否支持在途拦件（如 JD/SF）：
                          支持 -> 发起拦件 (INTERCEPTING)
                          不支持 -> 提示买家收货时当面拒收 (PENDING_REVIEW)
   - DELIVERED（已签收）-> 脱离 DB 事务调用大模型判责 -> 再开短事务行锁回写判责结果（若期间已被取消则不覆盖）
3. 任意非终态下买家主动取消售后 -> 行锁校验并置 CANCELLED，终止后续流程
4. 涉及退款/赔付的售后单 -> 行锁校验，最终必须由人工坐席审核批准或驳回
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import AfterSaleTicket, Order, utc_now
from app.rule_engine import AfterSaleRuleEngine

TERMINAL_TICKET_STATUSES = {"APPROVED", "REJECTED", "CANCELLED"}
REOPEN_ALLOWED_STATUSES = {"CANCELLED", "REJECTED", "REJECTED_BY_POLICY"}


@dataclass
class FlowOutcome:
    ticket_id: str
    order_id: str
    order_status: str
    ticket_status: str
    used_llm: bool
    ai_verdict: str
    message: str
    citations: list[dict[str, Any]]


@dataclass
class ReservedTicket:
    """短事务 1 的提交产物：非已签收订单直接携带 outcome，已签收订单携带脱敏/快照字段供脱离事务调用 LLM。"""

    ticket_id: str
    order_snapshot: Order
    immediate_outcome: FlowOutcome | None = None


def reserve_after_sale(
    session: Session,
    *,
    order_id: str,
    customer_id: str,
    reason: str,
    rule_engine: AfterSaleRuleEngine,
) -> ReservedTicket:
    """短事务 1：行锁订单 + 活跃单唯一性占位并立即提交，绝不持锁等待外部 LLM。"""
    order = session.execute(
        select(Order).where(Order.order_id == order_id).with_for_update()
    ).scalar_one_or_none()
    if order is None or order.customer_id != customer_id:
        raise ValueError("订单不存在或无权操作该订单")

    if order.status not in {"PAID", "SHIPPED", "DELIVERED"}:
        raise ValueError(f"当前订单状态 {order.status} 无法发起新的售后申请")

    existing = session.execute(
        select(AfterSaleTicket)
        .where(AfterSaleTicket.order_id == order.order_id)
        .where(AfterSaleTicket.status.notin_(REOPEN_ALLOWED_STATUSES))
        .limit(1)
    ).scalar_one_or_none()
    if existing is not None:
        raise ValueError(
            f"订单 {order.order_id} 已存在状态为 {existing.status} 的售后单({existing.ticket_id})，请勿重复提交"
        )

    ticket = AfterSaleTicket(
        order_id=order.order_id,
        customer_id=customer_id,
        reason=reason,
        status="PENDING",
    )

    immediate: FlowOutcome | None = None
    if order.status == "PAID":
        ticket.status = "PENDING_REVIEW"
        ticket.ai_verdict = "NOT_APPLICABLE"
        ticket.agent_suggestion = "订单尚未发货，已触发仓库拦截出库，请人工确认极速退款。"
        immediate = FlowOutcome(
            ticket_id="",
            order_id=order.order_id,
            order_status=order.status,
            ticket_status=ticket.status,
            used_llm=False,
            ai_verdict=ticket.ai_verdict,
            message="您的订单尚未发货，系统已自动拦截仓库出库并提交人工极速退款审核。",
            citations=[],
        )
    elif order.status == "SHIPPED":
        if rule_engine.supports_transit_intercept(order.carrier):
            ticket.status = "INTERCEPTING"
            ticket.ai_verdict = "NOT_APPLICABLE"
            ticket.agent_suggestion = f"快递({order.carrier})支持在途拦截，已发起拦件指令，退回仓库后审核退款。"
            msg = f"您的包裹正在运输中（{order.carrier} 支持在途拦截），系统已发起物流拦件，拦截退回后将为您审核退款。"
        else:
            ticket.status = "PENDING_REVIEW"
            ticket.ai_verdict = "NOT_APPLICABLE"
            ticket.agent_suggestion = f"快递({order.carrier})不支持在途拦截，已引导买家当面拒收。"
            msg = f"您的包裹正在运输中，当前快递（{order.carrier}）暂不支持中途拦截，建议您在派送时当面拒收，包裹退回后为您办理退款。"
        immediate = FlowOutcome(
            ticket_id="",
            order_id=order.order_id,
            order_status=order.status,
            ticket_status=ticket.status,
            used_llm=False,
            ai_verdict=ticket.ai_verdict,
            message=msg,
            citations=[],
        )

    # 拷贝脱游离态快照，确保脱离事务后调用 LLM 不触发任何数据库懒加载
    order_snapshot = Order(
        order_id=order.order_id,
        customer_id=order.customer_id,
        status=order.status,
        carrier=order.carrier,
        category=order.category,
        amount_cents=order.amount_cents,
        created_at=order.created_at,
        delivered_at=order.delivered_at,
    )

    session.add(ticket)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise ValueError(f"订单 {order_id} 已存在活跃售后单，请勿重复提交") from exc

    if immediate is not None:
        immediate.ticket_id = ticket.ticket_id
    return ReservedTicket(ticket_id=ticket.ticket_id, order_snapshot=order_snapshot, immediate_outcome=immediate)


def finalize_delivered_after_sale(
    session: Session,
    *,
    ticket_id: str,
    order_status: str,
    ai_out: dict[str, Any],
) -> FlowOutcome:
    """短事务 2：行锁工单回写大模型判责结果；若期间买家已取消则尊重终态不覆盖。"""
    ticket = session.execute(
        select(AfterSaleTicket).where(AfterSaleTicket.ticket_id == ticket_id).with_for_update()
    ).scalar_one_or_none()
    if ticket is None:
        raise ValueError("售后单不存在")

    verdict = str(ai_out.get("verdict", "NEED_HUMAN"))
    reply = str(ai_out.get("reply", ""))
    citations = list(ai_out.get("citations") or [])

    if ticket.status in TERMINAL_TICKET_STATUSES:
        return FlowOutcome(
            ticket_id=ticket.ticket_id,
            order_id=ticket.order_id,
            order_status=order_status,
            ticket_status=ticket.status,
            used_llm=True,
            ai_verdict=ticket.ai_verdict,
            message=f"售后单已处于终态({ticket.status})，未覆盖既有状态。",
            citations=[],
        )

    if verdict == "ELIGIBLE":
        ticket.status = "PENDING_REVIEW"
    elif verdict == "INELIGIBLE":
        ticket.status = "REJECTED_BY_POLICY"
    else:
        ticket.status = "ESCALATED"

    ticket.ai_verdict = verdict
    ticket.ai_evidence = str(ai_out.get("evidence_summary") or "")
    ticket.agent_suggestion = str(ai_out.get("agent_suggestion") or reply)
    ticket.updated_at = utc_now()
    session.commit()
    return FlowOutcome(
        ticket_id=ticket.ticket_id,
        order_id=ticket.order_id,
        order_status=order_status,
        ticket_status=ticket.status,
        used_llm=True,
        ai_verdict=verdict,
        message=reply,
        citations=citations,
    )


def initiate_after_sale(
    session: Session,
    *,
    order_id: str,
    customer_id: str,
    reason: str,
    user_message: str,
    rule_engine: AfterSaleRuleEngine,
    ai_judge_fn: Callable[[Order, str, str], dict[str, Any]],
) -> FlowOutcome:
    """买家发起售后统一入口（内部按短事务 1 占位 -> 脱离事务调用 LLM -> 短事务 2 回写执行）。"""
    reserved = reserve_after_sale(
        session,
        order_id=order_id,
        customer_id=customer_id,
        reason=reason,
        rule_engine=rule_engine,
    )
    if reserved.immediate_outcome is not None:
        return reserved.immediate_outcome

    try:
        ai_out = ai_judge_fn(reserved.order_snapshot, reason, user_message)
    except Exception:
        # 若外部 LLM 链路抛出非预期异常，立即回写 ESCALATED 防止工单永久卡在 PENDING
        finalize_delivered_after_sale(
            session,
            ticket_id=reserved.ticket_id,
            order_status=reserved.order_snapshot.status,
            ai_out={
                "verdict": "NEED_HUMAN",
                "reply": "智能判责服务暂不可用，已自动转交人工坐席处理。",
                "evidence_summary": "",
                "agent_suggestion": "AI 判责调用异常，已降级转人工审核。",
                "citations": [],
            },
        )
        raise

    return finalize_delivered_after_sale(
        session,
        ticket_id=reserved.ticket_id,
        order_status=reserved.order_snapshot.status,
        ai_out=ai_out,
    )


def cancel_after_sale(session: Session, *, ticket_id: str, customer_id: str) -> AfterSaleTicket:
    """买家在中途主动取消售后（行锁防并发审单撞车），终止后续拦截或审核流程。"""
    ticket = session.execute(
        select(AfterSaleTicket).where(AfterSaleTicket.ticket_id == ticket_id).with_for_update()
    ).scalar_one_or_none()
    if ticket is None or ticket.customer_id != customer_id:
        raise ValueError("售后单不存在或无权操作")
    if ticket.status in TERMINAL_TICKET_STATUSES:
        raise ValueError(f"售后单当前状态为 {ticket.status}，无法取消")
    ticket.status = "CANCELLED"
    ticket.review_note = "买家主动取消售后，系统已终止后续流程。"
    ticket.updated_at = utc_now()
    session.commit()
    return ticket


def review_after_sale(
    session: Session,
    *,
    ticket_id: str,
    reviewer_id: str,
    approve: bool,
    note: str = "",
) -> AfterSaleTicket:
    """人工坐席最终审核（行锁防并发重复审单或与买家取消撞车，赔付必经人工）。"""
    ticket = session.execute(
        select(AfterSaleTicket).where(AfterSaleTicket.ticket_id == ticket_id).with_for_update()
    ).scalar_one_or_none()
    if ticket is None:
        raise ValueError("售后单不存在")
    if ticket.status in TERMINAL_TICKET_STATUSES:
        raise ValueError(f"售后单已处于终态 {ticket.status}，禁止重复审核")

    # SQLite 方言会忽略 FOR UPDATE，读-检-写存在竞态窗口（50 并发压测实测 3 线程穿窗）；
    # 权威写入一律改为带终态守卫的条件 UPDATE，由受影响行数裁决胜负，两种后端下均原子。
    new_status = "APPROVED" if approve else "REJECTED"
    guard = session.execute(
        update(AfterSaleTicket)
        .where(AfterSaleTicket.ticket_id == ticket_id)
        .where(AfterSaleTicket.status.notin_(TERMINAL_TICKET_STATUSES))
        .values(
            reviewer_id=reviewer_id,
            review_note=note,
            status=new_status,
            updated_at=utc_now(),
        )
    )
    if guard.rowcount != 1:
        session.rollback()
        raise ValueError("售后单已被其他坐席先行审核，禁止重复审核")

    if approve:
        order = session.execute(
            select(Order).where(Order.order_id == ticket.order_id).with_for_update()
        ).scalar_one_or_none()
        if order is not None:
            order.status = "REFUNDED"

    session.commit()
    session.refresh(ticket)
    return ticket
