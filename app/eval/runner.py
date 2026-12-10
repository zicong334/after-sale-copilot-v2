"""一键离线/在线自动化评测与裁判校准脚本。

用法：
- 离线冒烟：APP_ENV=test python -m app.eval.runner --suite smoke
- 离线全量：APP_ENV=test python -m app.eval.runner --suite all
- 严格真实模型基准（禁任何 mock/stub 混跑）：APP_ENV=dev python -m app.eval.runner --suite all --strict-real
- 裁判人工对齐校准（12 条金标计算 Cohen's Kappa）：APP_ENV=dev python -m app.eval.runner --calibrate
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from app.agent.workflow import AfterSaleWorkflow
from app.eval.judge import HeterogeneousLLMJudge
from app.eval.metrics import (
    CaseEvalResult,
    JudgeAlignmentReport,
    NorthStarMetrics,
    compute_judge_alignment,
    compute_north_star_metrics,
)
from app.llm.client import (
    ChatLLM,
    build_fallback_llm,
    build_judge_llm,
    build_secondary_judge_llm,
    build_target_llm,
    request_usage,
)
from app.llm.router import FailoverChatLLM
from app.pii import MaskingChatLLM
from app.rag.embedder import DeterministicTestEmbedder, Embedder, build_embedder
from app.rag.hybrid_retriever import HybridPolicyRetriever, parse_policy_markdown
from app.rag.reranker import LocalHeuristicReranker, Reranker, build_reranker
from app.rule_engine import AfterSaleRuleEngine
from app.settings import PROJECT_ROOT, AppSettings, load_settings


def _missing_must_contain_any(reply: str, groups: Sequence[Sequence[Any]]) -> list[list[str]]:
    missing: list[list[str]] = []
    for alternatives in groups:
        choices = [str(value) for value in alternatives if str(value)]
        if choices and not any(value in reply for value in choices):
            missing.append(choices)
    return missing


def build_runtime_profile(
    *,
    cfg: AppSettings,
    target_llm: ChatLLM,
    fallback_llm: ChatLLM | None,
    judge_llm: ChatLLM,
    secondary_judge_llm: ChatLLM | None,
    embedder: Embedder,
    reranker: Reranker,
) -> dict[str, Any]:
    """显式记录本次评测实际使用的模型与检索模式，杜绝真 LLM 静默混跑假检索。"""
    embedding_is_stub = isinstance(embedder, DeterministicTestEmbedder)
    rerank_is_stub = isinstance(reranker, LocalHeuristicReranker)
    warnings: list[str] = []
    if (not target_llm.is_mock) and (embedding_is_stub or rerank_is_stub):
        warnings.append(
            "REAL_LLM_WITH_STUB_RAG: 当前业务模型为真实在线模型，但向量/精排仍处于本地 test-stub 回退模式，"
            "召回率与延迟不可作为完整真实 BGE RAG 基准对外汇报。"
        )
    return {
        "env": cfg.env,
        "target_model": target_llm.model_name,
        "target_is_mock": target_llm.is_mock,
        "fallback_model": fallback_llm.model_name if fallback_llm is not None else None,
        "pii_masking_enabled": isinstance(target_llm, MaskingChatLLM),
        "judge_model": judge_llm.model_name,
        "judge_is_mock": judge_llm.is_mock,
        "secondary_judge_model": secondary_judge_llm.model_name if secondary_judge_llm is not None else None,
        "embedding_model": embedder.model_name,
        "embedding_is_stub": embedding_is_stub,
        "rerank_model": reranker.model_name,
        "rerank_is_stub": rerank_is_stub,
        "rag_mode": "stub" if (embedding_is_stub or rerank_is_stub) else "real",
        "warnings": warnings,
    }


def _assert_strict_real(profile: dict[str, Any], *, allow_stub_rag: bool) -> None:
    missing: list[str] = []
    if profile["target_is_mock"]:
        missing.append("业务主模型(LLM API Key)")
    if profile["judge_is_mock"]:
        missing.append("异源裁判模型(Judge API Key)")
    if not allow_stub_rag:
        if profile["embedding_is_stub"]:
            missing.append("真实 BGE Embedding 服务(Embedding Base URL / API Key 或 sentence_transformers)")
        if profile["rerank_is_stub"]:
            missing.append("真实 BGE Reranker 服务(Rerank Base URL / API Key)")
    if missing:
        raise RuntimeError(
            "strict-real 校验失败：检测到以下组件仍处于 mock/stub 模式，禁止产出真模型基准报告："
            + "、".join(missing)
        )


def _collect_reference_clauses(
    case: dict[str, Any],
    docs_map: dict[str, Any],
    retrieved_citations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """为裁判准备标准参考政策原文：合并 expected_clause_ids 与工作流实际召回条款（去重），避免真实引用被误杀为幻觉。"""
    refs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cid in case.get("expected_clause_ids") or []:
        doc = docs_map.get(str(cid))
        if doc is not None and doc.clause_id not in seen:
            refs.append({"clause_id": doc.clause_id, "title": doc.title, "content": doc.content})
            seen.add(doc.clause_id)

    if not case.get("expect_no_citations"):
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
    strict_real: bool = False,
    allow_stub_rag: bool = False,
    return_profile: bool = False,
) -> Any:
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
        similarity_threshold=cfg.rag_similarity_threshold,
    )
    retriever.index_docs(parse_policy_markdown(PROJECT_ROOT / "data" / "policies"))
    docs_map = retriever.docs_map()

    raw_target_llm = build_target_llm(cfg)
    fallback_llm = build_fallback_llm(cfg)
    failover_llm = FailoverChatLLM(primary=raw_target_llm, fallback=fallback_llm)
    target_llm: ChatLLM = MaskingChatLLM(failover_llm, rule_engine=rule_engine)
    judge_llm = build_judge_llm(cfg)
    resolved_secondary = (
        secondary_judge_llm if secondary_judge_llm is not None else build_secondary_judge_llm(cfg)
    )

    profile = build_runtime_profile(
        cfg=cfg,
        target_llm=target_llm,
        fallback_llm=fallback_llm,
        judge_llm=judge_llm,
        secondary_judge_llm=resolved_secondary,
        embedder=embedder,
        reranker=reranker,
    )
    if strict_real:
        _assert_strict_real(profile, allow_stub_rag=allow_stub_rag)

    timings: dict[str, float] = {}
    workflow = AfterSaleWorkflow(rule_engine=rule_engine, retriever=retriever, llm=target_llm,
                                 observe_node=timings.__setitem__)
    extra_targets = [fallback_llm.model_name] if fallback_llm is not None else []
    judge = HeterogeneousLLMJudge(
        target_model=target_llm.model_name,
        judge_llm=judge_llm,
        secondary_judge_llm=resolved_secondary,
        extra_target_models=extra_targets,
        rule_engine=rule_engine,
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
        timings.clear()
        usage = dict(attempts=0, responses_with_usage=0, prompt_tokens=0, completion_tokens=0)
        token = request_usage.set(usage)
        try:
            out = workflow.run(
                user_input=case["user_input"],
                customer_id="eval-cust",
                order=case.get("order"),
            )
        finally:
            request_usage.reset(token)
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
        for choices in _missing_must_contain_any(actual_reply, case.get("must_contain_any") or []):
            failures.append(f"Reply lacks every accepted equivalent: {choices!r}")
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
                model_usage=usage,
                node_ms={key: round(ms, 3) for key, ms in timings.items()},
                failures=failures,
                expected_intent=expected_intent,
                actual_intent=actual_intent,
                reason_correct=reason_ok,
                rubric=verdict.rubric,
                needs_human_review=verdict.needs_human_review,
                escalation_reason=verdict.escalation_reason,
                actual_reply=actual_reply,
                judge_critique=verdict.critique,
            )
        )

    metrics = compute_north_star_metrics(results)
    if return_profile:
        return metrics, results, profile
    return metrics, results


def run_judge_calibration(
    *,
    settings: AppSettings | None = None,
    calibration_path: Path | None = None,
    judge_llm: ChatLLM | None = None,
    secondary_judge_llm: ChatLLM | None = None,
    strict_real: bool = False,
) -> tuple[JudgeAlignmentReport, list[dict[str, Any]]]:
    """用人工标注校准样集（judge_calibration.json）检验裁判模型本身的一致率与 Cohen's Kappa。"""
    cfg = settings or load_settings()
    target_llm = build_target_llm(cfg)
    fallback_llm = build_fallback_llm(cfg)
    active_judge = judge_llm or build_judge_llm(cfg)
    active_secondary = secondary_judge_llm if secondary_judge_llm is not None else build_secondary_judge_llm(cfg)
    if strict_real and active_judge.is_mock:
        raise RuntimeError("strict-real 校准失败：异源裁判模型仍为 mock，请配置真实 Judge API Key。")

    docs_map = {d.clause_id: d for d in parse_policy_markdown(PROJECT_ROOT / "data" / "policies")}
    extra_targets = [fallback_llm.model_name] if fallback_llm is not None else []
    judge = HeterogeneousLLMJudge(
        target_model=target_llm.model_name,
        judge_llm=active_judge,
        secondary_judge_llm=active_secondary,
        extra_target_models=extra_targets,
        rule_engine=AfterSaleRuleEngine(),
    )

    cal_file = calibration_path or (PROJECT_ROOT / "data" / "eval" / "judge_calibration.json")
    samples: list[dict[str, Any]] = json.loads(cal_file.read_text(encoding="utf-8"))

    judge_decisions: list[bool] = []
    human_labels: list[bool] = []
    details: list[dict[str, Any]] = []
    for item in samples:
        refs = [
            {"clause_id": docs_map[cid].clause_id, "title": docs_map[cid].title, "content": docs_map[cid].content}
            for cid in (item.get("reference_clause_ids") or [])
            if cid in docs_map
        ]
        res = judge.evaluate(
            case={
                "user_input": item["user_input"],
                "expected_intent": item.get("expected_intent", ""),
                "expected_verdict": item["expected_verdict"],
            },
            actual_verdict=item["actual_verdict"],
            actual_reply=item["actual_reply"],
            hard_failures=[],
            reference_clauses=refs,
        )
        human_ok = bool(item["human_passed"])
        judge_decisions.append(res.passed)
        human_labels.append(human_ok)
        details.append(
            {
                "sample_id": item["sample_id"],
                "defect_type": item.get("defect_type", ""),
                "human_passed": human_ok,
                "judge_passed": res.passed,
                "judge_score": res.score,
                "rubric": res.rubric,
                "needs_human_review": res.needs_human_review,
                "critique": res.critique,
            }
        )

    return compute_judge_alignment(judge_decisions, human_labels), details


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="售后 Copilot v2 分层自动化评测与裁判校准运行器")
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
        help="将完整指标、runtime_profile 与逐条结果导出为 JSON 报告",
    )
    parser.add_argument(
        "--strict-real",
        action="store_true",
        help="严格真模型模式：要求业务 LLM、异源裁判、BGE Embedding 与 Reranker 全部非 mock/stub，否则立即报错退出",
    )
    parser.add_argument(
        "--allow-stub-rag",
        action="store_true",
        help="与 --strict-real 配合使用：允许仅对真实业务 LLM + 真实裁判跑分（报告会显式标注 rag_mode=stub）",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="运行 judge_calibration.json 12 条人工金标对齐校准，输出一致率与 Cohen's Kappa",
    )
    parser.add_argument(
        "--local-bge", action="store_true",
        help="使用已安装的 sentence-transformers 加载 bge-small-zh-v1.5 和 bge-reranker-base",
    )
    return parser


def _git_rev() -> str:
    """产生报告时的 commit SHA，用于把评测数字绑定到具体代码版本；git 不可用时返回空串。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    if args.calibrate:
        report, cal_details = run_judge_calibration(strict_real=args.strict_real)
        out_payload = {"git_sha": _git_rev(), "judge_alignment": report.to_dict(), "details": cal_details}
        print(json.dumps(out_payload, ensure_ascii=False, indent=2))
        if args.save_report is not None:
            args.save_report.parent.mkdir(parents=True, exist_ok=True)
            args.save_report.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(0)

    cfg = load_settings()
    if args.local_bge:
        cfg = replace(cfg, embedding_provider="sentence_transformers",
                      embedding_model="BAAI/bge-small-zh-v1.5",
                      rerank_provider="sentence_transformers", rerank_model="BAAI/bge-reranker-base")
    metrics, details, profile = run_evaluation(
        settings=cfg,
        cases_path=args.cases,
        suite=args.suite,
        category=args.category,
        strict_real=args.strict_real,
        allow_stub_rag=args.allow_stub_rag,
        return_profile=True,
    )
    payload = {
        "git_sha": _git_rev(),
        "suite": args.suite,
        "category": args.category,
        "runtime_profile": profile,
        "north_star_metrics": metrics.to_dict(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    for warn in profile.get("warnings") or []:
        print(f"[WARN] {warn}", file=sys.stderr)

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
