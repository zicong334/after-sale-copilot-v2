"""节点 4：反思校验 Agent（核对结论与条款/事实一致性，剔除内部编号与违规承诺）。"""
from __future__ import annotations

from typing import Any

from app.agent.state import AgentState
from app.rule_engine import AfterSaleRuleEngine


class VerifyNode:
    """独立可调试的反思校验节点，专门防幻觉、防泄露内部条款编号、防违规赔付承诺。"""

    def __init__(self, *, rule_engine: AfterSaleRuleEngine) -> None:
        self.rule_engine = rule_engine

    def __call__(self, state: AgentState) -> dict[str, Any]:
        draft = str(state.get("draft_reply") or "")
        docs = list(state.get("retrieved_docs") or [])
        verdict = str(state.get("verdict") or "INFO_ONLY")

        title_map = {str(d["clause_id"]): f"《{d['title']}》" for d in docs if d.get("clause_id")}
        cleaned, fixes = self.rule_engine.sanitize_reply(draft, title_map=title_map)

        # 一致性硬校验：符合退货条件时必须明确提示“人工审核”，绝不可让用户误以为已自动打款
        if verdict == "ELIGIBLE" and "人工审核" not in cleaned and "人工" not in cleaned:
            cleaned = cleaned.rstrip("。") + "。注：本申请需经人工坐席最终审核确认后办理退款。"
            fixes.append("ADDED_HUMAN_REVIEW_NOTICE")

        return {
            "verify_passed": len(fixes) == 0,
            "verify_fixes": fixes,
            "verified_reply": cleaned,
        }
