"""节点 2：口语 Query 改写 + BGE 向量/BM25 混合召回 + BGE Reranker 精排。"""
from __future__ import annotations

from typing import Any

from app.agent.state import AgentState
from app.rag.hybrid_retriever import HybridPolicyRetriever

# 口语到标准政策术语的轻量同义扩展，提升口语化提问召回率
_COLLOQUIAL_EXPANSIONS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("套麻袋", "裹粽子", "太肥", "太紧", "买大了", "买小了", "不合身", "换大一号", "换小一号", "换码"), "尺码不符 换货"),
    (("压瘪", "压扁", "摔烂", "摔碎", "外箱破", "快递盒", "运输损坏"), "物流破损 质量问题"),
    (("拉链", "崩了", "开线", "掉色", "起球", "污渍", "无法开机", "异响", "漏水"), "质量问题"),
    (("少了一件", "缺件", "漏寄", "少寄", "颜色不对", "发成别的"), "发错货 质量问题"),
    (("邮费",), "运费"),
    (("退钱",), "退款"),
    (("改地址",), "修改收货地址"),
    (("剪吊牌", "洗过了", "穿过"), "不予退货 影响二次销售"),
)


class RetrieveNode:
    """独立可调试的混合检索节点。"""

    def __init__(self, *, retriever: HybridPolicyRetriever) -> None:
        self.retriever = retriever

    @staticmethod
    def rewrite_query(text: str, intent: str, reason: str, order: dict[str, Any] | None) -> str:
        raw = text.strip()
        parts = [raw]
        for triggers, expansion in _COLLOQUIAL_EXPANSIONS:
            if any(t in raw for t in triggers):
                parts.append(expansion)
        if intent == "order_judge":
            if reason:
                parts.append(reason)
            if order and order.get("category") and order.get("category") != "普通服饰":
                parts.append(str(order["category"]))
                parts.append("不予退货")
        return " ".join(p for p in parts if p)

    def __call__(self, state: AgentState) -> dict[str, Any]:
        intent = str(state.get("intent") or "policy_qa")
        if intent in {"blocked", "handoff"}:
            return {"rewritten_query": "", "retrieved_docs": []}

        rewritten = self.rewrite_query(
            text=str(state.get("user_input") or ""),
            intent=intent,
            reason=str(state.get("reason") or ""),
            order=state.get("order"),
        )
        ranked = self.retriever.search(rewritten)
        docs = [
            {
                "clause_id": d.clause_id,
                "title": d.title,
                "content": d.content,
                "score": d.score,
            }
            for d in ranked
        ]
        return {"rewritten_query": rewritten, "retrieved_docs": docs}
