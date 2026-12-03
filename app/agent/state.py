"""LangGraph 强类型状态定义（只存可序列化字段，方便检查点持久化与排查）。"""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    trace_id: str
    tenant_id: str
    customer_id: str
    user_input: str
    order: dict[str, Any] | None

    # 节点 1：Intent 节点输出
    intent: str                # policy_qa / order_judge / handoff / blocked
    reason: str                # 七天无理由 / 质量问题 / 错发漏发 / 物流破损 / 尺码不符
    rule_hits: list[str]
    block_reason: str

    # 节点 2：Retrieve 节点输出
    rewritten_query: str
    retrieved_docs: list[dict[str, Any]]

    # 节点 3：Judge 节点（判责 Agent）输出
    verdict: str               # ELIGIBLE / INELIGIBLE / NEED_HUMAN / INFO_ONLY / BLOCKED
    verdict_reason: str
    evidence_summary: str
    draft_reply: str

    # 节点 4：Verify 节点（反思校验 Agent）输出
    verify_passed: bool
    verify_fixes: list[str]
    verified_reply: str

    # 节点 5：Respond 节点最终输出
    reply: str
    citations: list[dict[str, Any]]
    agent_suggestion: str
