"""LangGraph 模块化五节点工作流装配（零闭包，支持 PostgresSaver 持久化）。

拓扑：START -> intent -> retrieve -> judge -> verify -> respond -> END
（当 intent 为 blocked / handoff 时直接跳过检索进入 judge/respond，节省延迟与开销）
"""
from __future__ import annotations

import uuid
from time import perf_counter
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from app.agent.nodes import IntentNode, JudgeNode, RespondNode, RetrieveNode, VerifyNode
from app.agent.state import AgentState
from app.llm.client import ChatLLM
from app.rag.hybrid_retriever import HybridPolicyRetriever
from app.rule_engine import AfterSaleRuleEngine


def _route_after_intent(state: AgentState) -> str:
    if state.get("intent") in {"blocked", "handoff"}:
        return "judge"
    return "retrieve"


class AfterSaleWorkflow:
    """清晰、易调试的售后判责 LangGraph 编排器。"""

    def __init__(
        self,
        *,
        rule_engine: AfterSaleRuleEngine,
        retriever: HybridPolicyRetriever,
        llm: ChatLLM,
        checkpointer: Any = None,
        observe_node: Callable[[str, float], None] | None = None,
    ) -> None:
        self.intent_node = IntentNode(rule_engine=rule_engine, llm=llm)
        self.retrieve_node = RetrieveNode(retriever=retriever)
        self.judge_node = JudgeNode(rule_engine=rule_engine, llm=llm)
        self.verify_node = VerifyNode(rule_engine=rule_engine)
        self.respond_node = RespondNode()

        graph = StateGraph(AgentState)
        def timed(name, node):
            def invoke(state: AgentState):
                start = perf_counter()
                try:
                    return node(state)
                finally:
                    observe_node(name, (perf_counter() - start) * 1000)
            return invoke

        for name in ("intent", "retrieve", "judge", "verify", "respond"):
            node = getattr(self, f"{name}_node")
            graph.add_node(name, timed(name, node) if observe_node else node)

        graph.add_edge(START, "intent")
        graph.add_conditional_edges("intent", _route_after_intent, {"retrieve": "retrieve", "judge": "judge"})
        graph.add_edge("retrieve", "judge")
        graph.add_edge("judge", "verify")
        graph.add_edge("verify", "respond")
        graph.add_edge("respond", END)

        self._compiled = graph.compile(checkpointer=checkpointer)

    def run(
        self,
        *,
        user_input: str,
        customer_id: str,
        tenant_id: str = "default",
        order: dict[str, Any] | None = None,
        thread_id: str | None = None,
    ) -> AgentState:
        init_state: AgentState = {
            "trace_id": f"tr-{uuid.uuid4().hex[:12]}",
            "tenant_id": tenant_id,
            "customer_id": customer_id,
            "user_input": user_input,
            "order": order,
        }
        config = {"configurable": {"thread_id": thread_id or init_state["trace_id"]}}
        return self._compiled.invoke(init_state, config=config)
