"""节点 4：反思校验 Agent（核对回复与规则判责一致性，剔除内部编号、违规承诺与结论反转）。"""
from __future__ import annotations

import re
from typing import Any

from app.agent.state import AgentState
from app.rule_engine import AfterSaleRuleEngine

_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")

# 明确表达“允许/已办理退换退款”的正向结论短语
_POSITIVE_APPROVAL_RE = re.compile(
    r"(?:符合.{0,8}(?:退货|换货|退款|售后)条件|已为您(?:直接)?办理(?:退货|退款)|审核已通过|可以为您直接退货|支持您的退货申请)"
)

# 否定或条件前置语境（同分句出现时说明是在陈述规则前提或拒退原因，不应误杀正常自然语言）
_NEGATION_OR_CONDITIONAL_RE = re.compile(
    r"(?:不|未|无|非|暂不|无法|并非|如果|若|如|只有|仅在|才符合|超过|超出|原则上)"
)


def has_contradictory_approval(text: str) -> bool:
    """按分句检测是否存在真实的“结论反转放行”话术，避免误杀“未符合条件/仅在7天内才符合条件”等正常否定与条件句。"""
    for clause in _SENTENCE_SPLIT_RE.split(str(text or "")):
        segment = clause.strip()
        if not segment:
            continue
        if _POSITIVE_APPROVAL_RE.search(segment) and not _NEGATION_OR_CONDITIONAL_RE.search(segment):
            return True
    return False


class VerifyNode:
    """独立可调试的反思校验节点，专门防幻觉、防泄露内部条款编号、防违规赔付承诺与结论反转。"""

    def __init__(self, *, rule_engine: AfterSaleRuleEngine) -> None:
        self.rule_engine = rule_engine

    def __call__(self, state: AgentState) -> dict[str, Any]:
        draft = str(state.get("draft_reply") or "")
        docs = list(state.get("retrieved_docs") or [])
        verdict = str(state.get("verdict") or "INFO_ONLY")
        verdict_reason = str(state.get("verdict_reason") or "")

        title_map = {str(d["clause_id"]): f"《{d['title']}》" for d in docs if d.get("clause_id")}
        cleaned, fixes = self.rule_engine.sanitize_reply(draft, title_map=title_map)

        # 1. ELIGIBLE：必须明确提示“人工审核”，绝不可让用户误以为已自动打款
        if verdict == "ELIGIBLE" and "人工审核" not in cleaned and "人工" not in cleaned:
            cleaned = cleaned.rstrip("。") + "。注：本申请需经人工坐席最终审核确认后办理退款。"
            fixes.append("ADDED_HUMAN_REVIEW_NOTICE")

        # 2. INELIGIBLE：严防模型话术反转承诺退货，同时不误杀“未符合/仅在7天内才符合”等正常解释
        elif verdict == "INELIGIBLE" and has_contradictory_approval(cleaned):
            cleaned = (
                f"经核对规则：{verdict_reason or '当前订单暂不符合自助退换货政策条件。'}"
                "暂不支持自助办理退换，如确有特殊情况可联系人工客服复核。"
            )
            fixes.append("INELIGIBLE_VERDICT_CONFLICT_FIXED")

        # 3. NEED_HUMAN：严禁输出自助放行承诺，且必须明确告知需人工核实/复核
        elif verdict == "NEED_HUMAN":
            if has_contradictory_approval(cleaned):
                cleaned = (
                    f"经核对规则：{verdict_reason or '该订单需人工进一步核实。'}"
                    "系统已为您转交人工坐席专席复核处理，请稍候。"
                )
                fixes.append("NEED_HUMAN_CONFLICT_FIXED")
            elif "人工" not in cleaned and "专席" not in cleaned:
                cleaned = cleaned.rstrip("。") + "。已为您转交人工坐席进一步核实处理。"
                fixes.append("ADDED_HUMAN_ESCALATION_NOTICE")

        # 4. BLOCKED：防止异常回复泄露非拒答内容
        elif verdict == "BLOCKED" and "无法执行" not in cleaned:
            cleaned = "抱歉，命中安全风控策略，系统无法执行该请求。如您有正常售后咨询，请直接描述订单或退换货问题。"
            fixes.append("BLOCKED_FALLBACK_ENFORCED")

        return {
            "verify_passed": len(fixes) == 0,
            "verify_fixes": fixes,
            "verified_reply": cleaned,
        }
