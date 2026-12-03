"""节点 5：结果组装节点（输出对客最终回复、前端引用标题卡片及坐席审核建议摘要）。"""
from __future__ import annotations

from typing import Any

from app.agent.state import AgentState


class RespondNode:
    """组装面向买家与面向坐席的双视图结构化输出。"""

    def __call__(self, state: AgentState) -> dict[str, Any]:
        reply = str(state.get("verified_reply") or state.get("draft_reply") or "")
        docs = list(state.get("retrieved_docs") or [])
        verdict = str(state.get("verdict") or "INFO_ONLY")
        verdict_reason = str(state.get("verdict_reason") or "")

        citations = [
            {
                "index": idx,
                "clause_id": d["clause_id"],
                "title": d["title"],
                "snippet": str(d["content"])[:120],
                "score": d.get("score", 0.0),
            }
            for idx, d in enumerate(docs[:3], start=1)
        ]

        agent_suggestion = (
            f"【AI 判责建议：{verdict}】{verdict_reason} | "
            f"参考条款：{'、'.join(c['title'] for c in citations) or '无'}。"
        )
        return {
            "reply": reply,
            "citations": citations,
            "agent_suggestion": agent_suggestion,
        }
