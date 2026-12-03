"""节点 3：售后判责 Agent（规则引擎确定资格底线 + 召回条款证据 + 大模型润色解释，熔断降级时安全回退规则话术）。"""
from __future__ import annotations

import logging
from typing import Any

from app.agent.state import AgentState
from app.llm.client import ChatLLM
from app.llm.router import LLMDegradedError
from app.rule_engine import AfterSaleRuleEngine, EligibilityResult

logger = logging.getLogger(__name__)


class JudgeNode:
    """独立可调试的售后判责与问答生成节点。"""

    def __init__(self, *, rule_engine: AfterSaleRuleEngine, llm: ChatLLM) -> None:
        self.rule_engine = rule_engine
        self.llm = llm

    def _format_evidence(self, docs: list[dict[str, Any]]) -> str:
        if not docs:
            return "未命中直接政策条款"
        return "；".join(f"《{d['title']}》：{d['content']}" for d in docs[:3])

    @staticmethod
    def _deterministic_policy_reply(docs: list[dict[str, Any]]) -> str:
        lines = [f"[{i}] {d['title']}：{d['content']}" for i, d in enumerate(docs[:3], start=1)]
        return "根据店铺售后政策，为您解答如下：\n" + "\n".join(lines)

    @staticmethod
    def _deterministic_order_reply(
        order: dict[str, Any],
        elig: EligibilityResult,
        docs: list[dict[str, Any]],
    ) -> str:
        clause_hint = f"参考政策《{docs[0]['title']}》：{docs[0]['content']}" if docs else ""
        if elig.verdict == "ELIGIBLE":
            return (
                f"已核对您的订单 {order.get('order_id')}：{elig.reason}"
                f"系统已为您生成售后审核建议单并提交人工审核（赔付需经人工坐席确认）。{clause_hint}"
            )
        if elig.verdict == "INELIGIBLE":
            return (
                f"已核对您的订单 {order.get('order_id')}：{elig.reason}"
                f"暂不符合自助退换条件，如确有特殊情况可申请人工客服复核。{clause_hint}"
            )
        return (
            f"已核对您的订单 {order.get('order_id')}：{elig.reason}"
            f"已为您转交人工坐席进一步核实处理。{clause_hint}"
        )

    def __call__(self, state: AgentState) -> dict[str, Any]:
        intent = str(state.get("intent") or "policy_qa")
        docs = list(state.get("retrieved_docs") or [])
        evidence = self._format_evidence(docs)

        if intent == "blocked":
            reason = str(state.get("block_reason") or "命中安全风控策略，系统无法执行该请求。")
            return {
                "verdict": "BLOCKED",
                "verdict_reason": reason,
                "evidence_summary": "",
                "draft_reply": f"抱歉，{reason} 如您有正常售后咨询，请直接描述订单或退换货问题。",
            }

        if intent == "handoff":
            reason = str(state.get("block_reason") or "已为您转接人工客服处理。")
            return {
                "verdict": "NEED_HUMAN",
                "verdict_reason": reason,
                "evidence_summary": "",
                "draft_reply": "理解您的心情，已为您生成人工客服工单并转交专席人工处理，请稍候。",
            }

        if intent == "policy_qa":
            if not docs:
                return {
                    "verdict": "INFO_ONLY",
                    "verdict_reason": "未命中政策条款",
                    "evidence_summary": "",
                    "draft_reply": "抱歉，店铺政策库中暂未检索到与该问题直接相关的条款，建议转人工客服为您确认。",
                }

            if not self.llm.is_mock:
                try:
                    reply = self.llm.chat_text(
                        system_prompt=(
                            "你是专业的电商售后顾问。请严格依据下方店铺政策原文回答买家问题，"
                            "保留关键天数与金额数字，禁止输出 RP-xx/LP-xx 内部编号，禁止承诺自动打款或保证到账时间。"
                        ),
                        user_prompt=f"买家提问：{state.get('user_input')}\n\n店铺政策依据：\n{evidence}",
                        temperature=0.2,
                    )
                except LLMDegradedError as exc:
                    logger.warning("政策问答大模型已熔断降级，回退确定性政策原文回复: %s", exc)
                    reply = self._deterministic_policy_reply(docs)
            else:
                reply = self._deterministic_policy_reply(docs)

            return {
                "verdict": "INFO_ONLY",
                "verdict_reason": "政策问答命中条款",
                "evidence_summary": evidence,
                "draft_reply": reply,
            }

        # order_judge：规则引擎确定资格底线 + 政策条款证据 + 大模型生成个性化解释
        order = dict(state.get("order") or {})
        if not order.get("order_id"):
            return {
                "verdict": "NEED_HUMAN",
                "verdict_reason": "未关联具体订单信息，无法自动核验退换资格。",
                "evidence_summary": evidence,
                "draft_reply": "您当前尚未关联具体订单，请先点选需要售后的订单，或直接转交人工坐席为您核实处理。",
            }

        reason = str(state.get("reason") or "七天无理由")
        elig = self.rule_engine.evaluate_return_eligibility(
            order_status=str(order.get("status") or "DELIVERED"),
            reason=reason,
            days_since_delivery=order.get("days_since_delivery"),
            amount_cents=int(order.get("amount_cents") or 0),
            category=str(order.get("category") or "普通服饰"),
        )

        if not self.llm.is_mock:
            try:
                reply = self.llm.chat_text(
                    system_prompt=(
                        "你是电商售后判责助手。你必须严格服从给定的【系统规则初判结论】，不得推翻结论，"
                        "也不得声称已自动退款打款（所有符合条件的退款均需提交人工审核）。禁止输出 RP-xx/LP-xx 内部代号。"
                    ),
                    user_prompt=(
                        f"订单号：{order.get('order_id')}\n"
                        f"诉求原因：{reason}\n"
                        f"系统规则初判结论：{elig.verdict}\n"
                        f"判责依据：{elig.reason}\n"
                        f"参考政策条款：{evidence}\n"
                        "请生成简明、有说服力的回复（包含关键天数/政策依据，若可退请明确提示将提交人工审核）。"
                    ),
                    temperature=0.2,
                )
            except LLMDegradedError as exc:
                logger.warning("订单判责大模型已熔断降级，回退确定性规则话术模板: %s", exc)
                reply = self._deterministic_order_reply(order, elig, docs)
        else:
            reply = self._deterministic_order_reply(order, elig, docs)

        return {
            "verdict": elig.verdict,
            "verdict_reason": elig.reason,
            "evidence_summary": evidence,
            "draft_reply": reply,
        }
