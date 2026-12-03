"""核心后端订单售后状态机（清晰区分确定性后端流程与大模型介入环节）。

主流程：
1. 买家发起售后 -> 校验订单归属 -> 创建售后单 (PENDING)
2. 按订单物流状态分流：
   - PAID（待发货）    -> 后端直接拦截仓库发货 -> 转人工极速退款审核 (PENDING_REVIEW)，不调大模型
   - SHIPPED（运输中） -> 判断快递是否支持在途拦件（如 JD/SF）：
                          支持 -> 发起拦件 (INTERCEPTING)
                          不支持 -> 提示买家收货时当面拒收 (PENDING_REVIEW)
   - DELIVERED（已签收）-> 进入【大模型核心介入点：售后协商与智能判责】
3. 任意非终态下买家主动取消售后 -> 立即置 CANCELLED 并撤销拦截
4. 涉及退款/赔付的售后单，最终必须由人工坐席调用 review_ticket 审核批准或驳回
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from sqlalchemy import select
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
    """买家发起售后主入口（内置同订单防重复活跃售后单幂等护栏）。"""
    order = session.get(Order, order_id)
    if order is None or order.customer_id != customer_id:
        raise ValueError("订单不存在或无权操作该订单")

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

    # 分支 1：待发货 -> 纯后端仓库拦截，无需调用大模型
    if order.status == "PAID":
        ticket.status = "PENDING_REVIEW"
        ticket.ai_verdict = "NOT_APPLICABLE"
        ticket.agent_suggestion = "订单尚未发货，已触发仓库拦截出库，请人工确认极速退款。"
        session.add(ticket)
        session.commit()
        return FlowOutcome(
            ticket_id=ticket.ticket_id,
            order_id=order.order_id,
            order_status=order.status,
            ticket_status=ticket.status,
            used_llm=False,
            ai_verdict=ticket.ai_verdict,
            message="您的订单尚未发货，系统已自动拦截仓库出库并提交人工极速退款审核。",
            citations=[],
        )

    # 分支 2：运输中 -> 纯后端快递拦件判断，无需调用大模型
    if order.status == "SHIPPED":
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
        session.add(ticket)
        session.commit()
        return FlowOutcome(
            ticket_id=ticket.ticket_id,
            order_id=order.order_id,
            order_status=order.status,
            ticket_status=ticket.status,
            used_llm=False,
            ai_verdict=ticket.ai_verdict,
            message=msg,
            citations=[],
        )

    # 分支 3：已签收 -> 进入大模型核心判责与协商工作流
    if order.status == "DELIVERED":
        ai_out = ai_judge_fn(order, reason, user_message)
        verdict = str(ai_out.get("verdict", "NEED_HUMAN"))
        reply = str(ai_out.get("reply", ""))
        citations = list(ai_out.get("citations") or [])

        if verdict == "ELIGIBLE":
            ticket.status = "PENDING_REVIEW"
        elif verdict == "INELIGIBLE":
            ticket.status = "REJECTED_BY_POLICY"
        else:
            ticket.status = "ESCALATED"

        ticket.ai_verdict = verdict
        ticket.ai_evidence = str(ai_out.get("evidence_summary") or "")
        ticket.agent_suggestion = str(ai_out.get("agent_suggestion") or reply)
        session.add(ticket)
        session.commit()
        return FlowOutcome(
            ticket_id=ticket.ticket_id,
            order_id=order.order_id,
            order_status=order.status,
            ticket_status=ticket.status,
            used_llm=True,
            ai_verdict=verdict,
            message=reply,
            citations=citations,
        )

    raise ValueError(f"当前订单状态 {order.status} 无法发起新的售后申请")


def cancel_after_sale(session: Session, *, ticket_id: str, customer_id: str) -> AfterSaleTicket:
    """买家在中途主动取消售后，终止后续拦截或审核流程。"""
    ticket = session.get(AfterSaleTicket, ticket_id)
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
    """人工坐席最终审核：涉及退款/赔付的环节必须经人工确认，永不自动打款。"""
    ticket = session.get(AfterSaleTicket, ticket_id)
    if ticket is None:
        raise ValueError("售后单不存在")
    if ticket.status in TERMINAL_TICKET_STATUSES:
        raise ValueError(f"售后单已处于终态 {ticket.status}，禁止重复审核")

    ticket.reviewer_id = reviewer_id
    ticket.review_note = note
    ticket.status = "APPROVED" if approve else "REJECTED"
    ticket.updated_at = utc_now()

    if approve:
        order = session.get(Order, ticket.order_id)
        if order is not None:
            order.status = "REFUNDED"

    session.commit()
    return ticket
