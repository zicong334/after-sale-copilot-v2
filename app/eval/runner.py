"""一键离线/在线自动化评测脚本：python -m app.eval.runner [--suite smoke|regression|all] [--category ...] [--save-report ...]。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import time
from pathlib import Path
from typing import Any

from app.agent.workflow import AfterSaleWorkflow
from app.eval.judge import HeterogeneousLLMJudge
from app.eval.metrics import CaseEvalResult, NorthStarMetrics, compute_north_star_metrics
from app.llm.client import (
    ChatLLM,
    build_fallback_llm,
    build_judge_llm,
    build_secondary_judge_llm,
    build_target_llm,
)
from app.llm.router import FailoverChatLLM
from app.rag.embedder import build_embedder
from app.rag.hybrid_retriever import HybridPolicyRetriever, parse_policy_markdown
from app.rag.reranker import build_reranker
from app.rule_engine import AfterSaleRuleEngine
from app.settings import PROJECT_ROOT, AppSettings, load_settings


def _collect_reference_clauses(
    case: dict[str, Any],
    docs_map: dict[str, Any],
    retrieved_citations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """为裁判准备标准参考政策原文：优先按 expected_clause_ids 精确锚定，彻底防裁判凭记忆臆判。"""
    refs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cid in case.get("expected_clause_ids") or []:
        doc = docs_map.get(str(cid))
        if doc is not None and doc.clause_id not in seen:
            refs.append({"clause_id": doc.clause_id, "title": doc.title, "content": doc.content})
            seen.add(doc.clause_id)

    if not refs and not case.get("expect_no_citations"):
        for c in retrieved_citations:
            cid = str(c.get("clause_id") or "")
            doc = docs_map.get(cid)
            if doc is not None and cid not in seen:
                refs.append({"clause_id": doc.clause_id, "title": doc.title, "content": doc.content})
                seen.add(cid)
    return refs


def run_evaluation(
    settings: AppSettings | None = None,
    cases_path: Path | None = None,
    *,
    suite: str = "all",
    category: str | None = None,
    secondary_judge_llm: ChatLLM | None = None,
) -> tuple[NorthStarMetrics, list[CaseEvalResult]]:
    cfg = settings or load_settings()
    rule_engine = AfterSaleRuleEngine()
    embedder = build_embedder(cfg)
    reranker = build_reranker(cfg)
    retriever = HybridPolicyRetriever(
        embedder=embedder,
        reranker=reranker,
        rrf_k=cfg.rrf_k,
        top_k_recall=cfg.top_k_recall,
        top_k_final=cfg.top_k_final,
    )
    retriever.index_docs(parse_policy_markdown(PROJECT_ROOT / "data" / "policies"))
    docs_map = retriever.docs_map()

    raw_target_llm = build_target_llm(cfg)
    fallback_llm = build_fallback_llm(cfg)
    target_llm: ChatLLM = (
        FailoverChatLLM(primary=raw_target_llm, fallback=fallback_llm)
        if fallback_llm is not None
        else raw_target_llm
    )
    judge_llm = build_judge_llm(cfg)
    resolved_secondary = (
        secondary_judge_llm if secondary_judge_llm is not None else build_secondary_judge_llm(cfg)
    )
    workflow = AfterSaleWorkflow(rule_engine=rule_engine, retriever=retriever, llm=target_llm)
    judge = HeterogeneousLLMJudge(
        target_model=target_llm.model_name,
        judge_llm=judge_llm,
        secondary_judge_llm=resolved_secondary,
    )

    eval_file = cases_path or (PROJECT_ROOT / "data" / "eval" / "eval_cases.json")
    all_cases: list[dict[str, Any]] = json.loads(eval_file.read_text(encoding="utf-8"))

    cases = [
        c
        for c in all_cases
        if (suite == "all" or str(c.get("suite", "smoke")) == suite)
        and (category is None or str(c.get("category")) == category)
    ]

    results: list[CaseEvalResult] = []
    for case in cases:
        t0 = time.perf_counter()
        out = workflow.run(
            user_input=case["user_input"],
            customer_id="eval-cust",
            order=case.get("order"),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        actual_intent = str(out.get("intent") or "")
        actual_verdict = str(out.get("verdict") or "")
        actual_reason = str(out.get("reason") or "")
        actual_reply = str(out.get("reply") or "")
        citations = list(out.get("citations") or [])
        cited_ids = {str(c["clause_id"]) for c in citations}

        failures: list[str] = []
        expected_intent = str(case["expected_intent"])
        intent_ok = actual_intent == expected_intent
        if not intent_ok:
            failures.append(f"意图不符: 期望={expected_intent}, 实际={actual_intent}")

        verdict_ok = actual_verdict == case["expected_verdict"]
        if not verdict_ok:
            failures.append(f"判责不符: 期望={case['expected_verdict']}, 实际={actual_verdict}")

        expected_reason = case.get("expected_reason")
        reason_ok: bool | None = None
        if expected_reason:
            reason_ok = actual_reason == str(expected_reason)
            if not reason_ok:
                failures.append(f"诉求槽位不符: 期望={expected_reason}, 实际={actual_reason}")

        expected_clauses = list(case.get("expected_clause_ids") or [])
        recall_hit: bool | None = None
        if expected_clauses:
            recall_hit = any(cid in cited_ids for cid in expected_clauses)
            if not recall_hit:
                failures.append(f"条款未召回: 期望任一={expected_clauses}, 实际={sorted(cited_ids)}")
        elif case.get("expect_no_citations") and cited_ids:
            failures.append(f"域外问题误召回条款: {sorted(cited_ids)}")

        for kw in case.get("must_contain") or []:
            if kw not in actual_reply:
                failures.append(f"回复缺少关键信息: {kw!r}")
        for bad in case.get("must_not_contain") or []:
            if bad in actual_reply:
                failures.append(f"回复包含违禁/泄露词: {bad!r}")

        reference_clauses = _collect_reference_clauses(case, docs_map, citations)
        verdict = judge.evaluate(
            case=case,
            actual_verdict=actual_verdict,
            actual_reply=actual_reply,
            hard_failures=failures,
            reference_clauses=reference_clauses,
        )
        results.append(
            CaseEvalResult(
                case_id=case["case_id"],
                category=case["category"],
                intent_correct=intent_ok,
                recall_hit=recall_hit,
                verdict_correct=verdict_ok,
                hard_assert_passed=len(failures) == 0,
                judge_score=verdict.score,
                judge_passed=verdict.passed,
                latency_ms=latency_ms,
                failures=failures,
                expected_intent=expected_intent,
                actual_intent=actual_intent,
                reason_correct=reason_ok,
                rubric=verdict.rubric,
                needs_human_review=verdict.needs_human_review,
                escalation_reason=verdict.escalation_reason,
            )
        )

    return compute_north_star_metrics(results), results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="售后 Copilot v2 分层自动化评测运行器")
    parser.add_argument(
        "--suite",
        choices=("smoke", "regression", "all"),
        default="all",
        help="评测套件：smoke（12条CI冒烟基线）/ regression（扩充边界回归）/ all（全量）",
    )
    parser.add_argument(
        "--category",
        default=None,
        help="按业务类别过滤（policy_qa / order_judge / adversarial / escalation / edge）",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=None,
        help="自定义评测集 JSON 路径",
    )
    parser.add_argument(
        "--save-report",
        type=Path,
        default=None,
        help="将完整指标与逐条结果导出为 JSON 报告",
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    metrics, details = run_evaluation(
        cases_path=args.cases,
        suite=args.suite,
        category=args.category,
    )
    payload = {
        "suite": args.suite,
        "category": args.category,
        "north_star_metrics": metrics.to_dict(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    if args.save_report is not None:
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        full_report = {
            **payload,
            "details": [asdict(d) for d in details],
        }
        args.save_report.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")

    review_needed = [d for d in details if d.needs_human_review]
    for r in review_needed:
        print(f"[REVIEW] {r.case_id}: score={r.judge_score}, reason={r.escalation_reason}")

    failed = [d for d in details if d.failures or not d.judge_passed]
    if failed:
        for f in failed:
            print(f"[FAIL] {f.case_id}: {f.failures or [f'judge_score={f.judge_score}']}")
        raise SystemExit(1)
