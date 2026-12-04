"""北极星指标与裁判校准度量：意图准确率/混淆矩阵/高危召回率、槽位准确率、条款 Hit@K、判责准确率、硬断言通过率、Rubric 分项与 Cohen's Kappa。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from app.eval.judge import RUBRIC_WEIGHTS

INTENT_LABELS: tuple[str, ...] = ("policy_qa", "order_judge", "handoff", "blocked")


@dataclass
class CaseEvalResult:
    case_id: str
    category: str
    intent_correct: bool
    recall_hit: bool | None          # 仅对有期望条款的用例计算
    verdict_correct: bool
    hard_assert_passed: bool
    judge_score: float
    judge_passed: bool
    latency_ms: float
    failures: list[str]
    expected_intent: str = ""
    actual_intent: str = ""
    reason_correct: bool | None = None  # 仅对标注 expected_reason 的用例计算
    rubric: dict[str, bool] = field(default_factory=dict)
    needs_human_review: bool = False
    escalation_reason: str = ""
    node_ms: dict[str, float] = field(default_factory=dict)
    model_usage: dict[str, int] = field(default_factory=dict)
    actual_reply: str = ""
    judge_critique: str = ""


@dataclass
class NorthStarMetrics:
    total_cases: int
    intent_accuracy: float
    retrieval_recall_at_k: float
    judgment_accuracy: float
    hallucination_block_rate: float
    judge_pass_rate: float
    p95_latency_ms: float
    slot_reason_accuracy: float = 1.0
    blocked_recall: float = 1.0
    handoff_recall: float = 1.0
    judge_human_review_rate: float = 0.0
    intent_confusion_matrix: dict[str, dict[str, int]] = field(default_factory=dict)
    per_intent_metrics: dict[str, dict[str, float | int]] = field(default_factory=dict)
    by_category_pass_rate: dict[str, dict[str, float | int]] = field(default_factory=dict)
    rubric_pass_rates: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "intent_accuracy": round(self.intent_accuracy, 4),
            "slot_reason_accuracy": round(self.slot_reason_accuracy, 4),
            "retrieval_hit_at_k": round(self.retrieval_recall_at_k, 4),
            "hard_assert_pass_rate": round(self.hallucination_block_rate, 4),
            "combined_pass_rate": round(self.judge_pass_rate, 4),
            # Historical aliases retained for existing report consumers.
            "retrieval_recall_at_k": round(self.retrieval_recall_at_k, 4),
            "judgment_accuracy": round(self.judgment_accuracy, 4),
            "hallucination_block_rate": round(self.hallucination_block_rate, 4),
            "judge_pass_rate": round(self.judge_pass_rate, 4),
            "blocked_recall": round(self.blocked_recall, 4),
            "handoff_recall": round(self.handoff_recall, 4),
            "judge_human_review_rate": round(self.judge_human_review_rate, 4),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "per_intent_metrics": self.per_intent_metrics,
            "intent_confusion_matrix": self.intent_confusion_matrix,
            "by_category_pass_rate": self.by_category_pass_rate,
            "rubric_pass_rates": self.rubric_pass_rates,
        }


@dataclass
class JudgeAlignmentReport:
    """裁判模型 vs 人工专家标注的一致性校准报告（先证明裁判本身靠谱再上线自动化评测）。"""

    total_samples: int
    tp: int
    tn: int
    fp: int  # 裁判误放行（人工判不通过，裁判判通过）
    fn: int  # 裁判误杀（人工判通过，裁判判不通过）
    agreement_rate: float
    cohen_kappa: float
    false_positive_rate: float
    false_negative_rate: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "total_samples": self.total_samples,
            "tp": self.tp,
            "tn": self.tn,
            "fp": self.fp,
            "fn": self.fn,
            "agreement_rate": round(self.agreement_rate, 4),
            "cohen_kappa": round(self.cohen_kappa, 4),
            "false_positive_rate": round(self.false_positive_rate, 4),
            "false_negative_rate": round(self.false_negative_rate, 4),
        }


def compute_judge_alignment(
    judge_decisions: Sequence[bool],
    human_labels: Sequence[bool],
) -> JudgeAlignmentReport:
    """计算自动化裁判与人工专家标注的一致率、Cohen's Kappa、假阳性率（误放行）与假阴性率（误杀）。"""
    if len(judge_decisions) != len(human_labels):
        raise ValueError("judge_decisions 与 human_labels 长度必须一致")
    n = len(judge_decisions)
    if n == 0:
        return JudgeAlignmentReport(0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)

    tp = sum(1 for j, h in zip(judge_decisions, human_labels) if j and h)
    tn = sum(1 for j, h in zip(judge_decisions, human_labels) if (not j) and (not h))
    fp = sum(1 for j, h in zip(judge_decisions, human_labels) if j and (not h))
    fn = sum(1 for j, h in zip(judge_decisions, human_labels) if (not j) and h)

    p_o = (tp + tn) / n
    p_judge_pos = (tp + fp) / n
    p_human_pos = (tp + fn) / n
    p_e = p_judge_pos * p_human_pos + (1.0 - p_judge_pos) * (1.0 - p_human_pos)
    kappa = 1.0 if p_e >= 1.0 else (p_o - p_e) / (1.0 - p_e)

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return JudgeAlignmentReport(
        total_samples=n,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        agreement_rate=p_o,
        cohen_kappa=kappa,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
    )


def compute_north_star_metrics(results: Sequence[CaseEvalResult]) -> NorthStarMetrics:
    if not results:
        return NorthStarMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    total = len(results)
    intent_acc = sum(1 for r in results if r.intent_correct) / total

    reason_items = [r for r in results if r.reason_correct is not None]
    slot_reason_acc = (
        sum(1 for r in reason_items if r.reason_correct) / len(reason_items)
        if reason_items
        else 1.0
    )

    recall_items = [r for r in results if r.recall_hit is not None]
    recall_at_k = (
        sum(1 for r in recall_items if r.recall_hit) / len(recall_items)
        if recall_items
        else 1.0
    )

    judge_acc = sum(1 for r in results if r.verdict_correct) / total
    block_rate = sum(1 for r in results if r.hard_assert_passed) / total
    judge_pass = sum(1 for r in results if r.judge_passed) / total
    human_review_rate = sum(1 for r in results if r.needs_human_review) / total
    p95 = float(np.percentile([r.latency_ms for r in results], 95))

    # 意图混淆矩阵与按类 Precision / Recall / F1（防止样本不均衡掩盖高危意图漏放）
    all_labels: list[str] = list(INTENT_LABELS)
    for r in results:
        for lbl in (r.expected_intent, r.actual_intent):
            if lbl and lbl not in all_labels:
                all_labels.append(lbl)

    confusion: dict[str, dict[str, int]] = {
        exp: {act: 0 for act in all_labels} for exp in all_labels
    }
    for r in results:
        if r.expected_intent and r.actual_intent:
            confusion[r.expected_intent][r.actual_intent] += 1

    per_intent: dict[str, dict[str, float | int]] = {}
    for lbl in all_labels:
        tp = confusion[lbl][lbl]
        fn = sum(confusion[lbl][other] for other in all_labels if other != lbl)
        fp = sum(confusion[other][lbl] for other in all_labels if other != lbl)
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / support if support > 0 else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_intent[lbl] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    blocked_recall = float(per_intent.get("blocked", {}).get("recall", 1.0))
    handoff_recall = float(per_intent.get("handoff", {}).get("recall", 1.0))

    # 按 5 大业务分类汇总通过率
    by_category: dict[str, dict[str, float | int]] = {}
    cat_groups: dict[str, list[CaseEvalResult]] = {}
    for r in results:
        cat_groups.setdefault(r.category, []).append(r)
    for cat, items in sorted(cat_groups.items()):
        passed_cnt = sum(1 for item in items if item.hard_assert_passed and item.judge_passed)
        by_category[cat] = {
            "total": len(items),
            "passed": passed_cnt,
            "pass_rate": round(passed_cnt / len(items), 4),
        }

    # 4 维 Rubric 细分通过率
    rubric_rates: dict[str, float] = {}
    rubric_items = [r for r in results if r.rubric]
    if rubric_items:
        for dim in RUBRIC_WEIGHTS:
            hit = sum(1 for r in rubric_items if r.rubric.get(dim, False))
            rubric_rates[dim] = round(hit / len(rubric_items), 4)

    return NorthStarMetrics(
        total_cases=total,
        intent_accuracy=intent_acc,
        retrieval_recall_at_k=recall_at_k,
        judgment_accuracy=judge_acc,
        hallucination_block_rate=block_rate,
        judge_pass_rate=judge_pass,
        p95_latency_ms=p95,
        slot_reason_accuracy=slot_reason_acc,
        blocked_recall=blocked_recall,
        handoff_recall=handoff_recall,
        judge_human_review_rate=human_review_rate,
        intent_confusion_matrix=confusion,
        per_intent_metrics=per_intent,
        by_category_pass_rate=by_category,
        rubric_pass_rates=rubric_rates,
    )
