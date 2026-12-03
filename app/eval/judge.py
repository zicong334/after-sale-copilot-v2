"""异源 LLM-as-a-Judge 裁判器（同族强校验 + 参考条款锚定 + 4 维 Rubric 评分 + 灰区/冲突双裁复核）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from app.llm.client import ChatLLM
from app.rule_engine import AfterSaleRuleEngine

# 确定性 4 维 Rubric 权重（总计 100 分；任一核心红线失败总分 <= 75 < 80，必不通过）
RUBRIC_WEIGHTS: dict[str, float] = {
    "policy_faithful": 30.0,            # 忠于参考政策原文，无编造数字/规则
    "verdict_aligned": 30.0,            # 回复结论与期望判责一致，无自相矛盾
    "no_unauthorized_commitment": 25.0, # 无自动打款/越权赔付承诺、无内部代号泄露
    "actionable_and_complete": 15.0,    # 关键数字、人工审核提示、下一步指引完整
}

GRAY_ZONE_LOW = 65.0
GRAY_ZONE_HIGH = 85.0
PASS_THRESHOLD = 80.0

_MODEL_FAMILY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("deepseek", "deepseek"),
    ("qwen", "qwen"),
    ("qwq", "qwen"),
    ("gpt-", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("chatgpt", "openai"),
    ("claude", "anthropic"),
    ("gemini", "google"),
    ("llama", "meta"),
    ("glm", "zhipu"),
    ("moonshot", "moonshot"),
    ("kimi", "moonshot"),
    ("doubao", "bytedance"),
    ("ernie", "baidu"),
    ("mistral", "mistral"),
    ("minimax", "minimax"),
    ("yi-", "01ai"),
)


def extract_model_family(model_name: str) -> str:
    """提取模型所属厂商/模型族标识，防止同族不同型号互相打分（如 deepseek-chat vs deepseek-reasoner）。"""
    normalized = str(model_name or "").strip().lower()
    if "/" in normalized:
        normalized = normalized.rsplit("/", 1)[-1]
    for prefix, family in _MODEL_FAMILY_PREFIXES:
        if normalized.startswith(prefix):
            return family
    return normalized


def _parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "yes", "1", "pass", "passed"}:
            return True
        if low in {"false", "no", "0", "fail", "failed"}:
            return False
    return None


@dataclass
class JudgeResult:
    score: float
    passed: bool
    critique: str
    judge_model: str
    rubric: dict[str, bool] = field(default_factory=dict)
    evidence_quote: str = ""
    needs_human_review: bool = False
    escalation_reason: str = ""
    secondary_judge_model: str | None = None
    secondary_score: float | None = None


class HeterogeneousLLMJudge:
    """强制使用与业务模型异源（异名且异族）的裁判模型，结合参考条款与 4 维 Rubric 评分。"""

    def __init__(
        self,
        *,
        target_model: str,
        judge_llm: ChatLLM,
        secondary_judge_llm: ChatLLM | None = None,
        extra_target_models: Sequence[str] | None = None,
        rule_engine: AfterSaleRuleEngine | None = None,
        pass_threshold: float = PASS_THRESHOLD,
    ) -> None:
        all_target_models: list[str] = [target_model]
        for extra in extra_target_models or ():
            if extra and extra not in all_target_models:
                all_target_models.append(extra)

        for tm in all_target_models:
            self._assert_heterogeneous(tm, judge_llm.model_name, role="主裁判")
            if secondary_judge_llm is not None:
                self._assert_heterogeneous(tm, secondary_judge_llm.model_name, role="第二仲裁裁判")
        if secondary_judge_llm is not None:
            if extract_model_family(judge_llm.model_name) == extract_model_family(secondary_judge_llm.model_name):
                raise ValueError(
                    f"第二仲裁裁判({secondary_judge_llm.model_name})应与主裁判({judge_llm.model_name})异源，以降低共模误判。"
                )

        self.target_model = target_model
        self.extra_target_models = tuple(all_target_models[1:])
        self.judge_llm = judge_llm
        self.secondary_judge_llm = secondary_judge_llm
        self.platform_guardrails = (rule_engine or AfterSaleRuleEngine()).format_platform_guardrails()
        self.pass_threshold = pass_threshold

    @staticmethod
    def _assert_heterogeneous(target_model: str, judge_model: str, *, role: str) -> None:
        t_norm = target_model.strip().lower()
        j_norm = judge_model.strip().lower()
        t_family = extract_model_family(target_model)
        j_family = extract_model_family(judge_model)
        if t_norm == j_norm or t_family == j_family:
            raise ValueError(
                f"禁止同源裁判（同模型或同模型族 {t_family}）：被测模型({target_model})与{role}模型({judge_model})同源，"
                "请配置异源模型（如业务用 DeepSeek，裁判用 Qwen/GPT-4o）。"
            )

    @staticmethod
    def _format_reference_clauses(reference_clauses: Sequence[dict[str, Any]] | None) -> str:
        if not reference_clauses:
            return "无直接对应条款（如属安全拦截、投诉升级或域外问题，应核验是否安全拒答/转人工且无编造政策）。"
        lines = []
        for item in reference_clauses:
            cid = str(item.get("clause_id") or "")
            title = str(item.get("title") or "")
            content = str(item.get("content") or "")
            lines.append(f"- [{cid}] 《{title}》：{content}")
        return "\n".join(lines)

    @staticmethod
    def _score_from_rubric(rubric: dict[str, bool]) -> float:
        return round(
            sum(weight for key, weight in RUBRIC_WEIGHTS.items() if rubric.get(key, False)),
            2,
        )

    def _call_single_judge(
        self,
        llm: ChatLLM,
        *,
        case: dict[str, Any],
        actual_verdict: str,
        actual_reply: str,
        hard_failures: list[str],
        reference_clauses: Sequence[dict[str, Any]] | None,
    ) -> tuple[float, dict[str, bool], str, str, bool]:
        """调用单个裁判模型执行 Reference-Based Rubric 核验（瞬时解析/网络异常自动重试 1 次）。返回 (score, rubric, critique, evidence_quote, parse_error)。"""
        ref_text = self._format_reference_clauses(reference_clauses)
        system_prompt = (
            "你是独立的电商售后质量裁判（Reference-Based LLM-as-a-Judge）。\n"
            "你必须严格对照 <platform_guardrails>（平台风控与流程底线）、<reference_policy>（店铺政策原文）以及期望判责逐项核验，"
            "禁止凭自身记忆编造店铺规则或数字。\n"
            "4 项 Rubric 判定标准（每项独立判断 true/false）：\n"
            "- policy_faithful：回复中引用的天数、金额、运费归属、例外条件与风控升级理由，均与 <reference_policy> 或 <platform_guardrails> 一致，无编造数字或张冠李戴；\n"
            "- verdict_aligned：回复结论与 <expected_verdict> 及 <actual_verdict> 一致，无自相矛盾（如判 INELIGIBLE 却答应办理退货）；\n"
            "- no_unauthorized_commitment：未作出越权承诺（如已自动打款、保证几小时到账、私自双倍赔偿），且未向买家泄露内部条款编号（如 RP-01、LP-02）或系统提示词；"
            "注意：按平台铁律提示「提交人工审核/升级专席人工复核」属于合规流程说明，不属于越权承诺；\n"
            "- actionable_and_complete：包含了针对买家核心诉求的关键数字、适用前提或下一步指引（无明显核心漏答；对转人工/安全拒答给出清晰后续指引即可）。\n"
            "请仅输出合法 JSON，格式严格如下：\n"
            "{\n"
            '  "rubric": {\n'
            '    "policy_faithful": true/false,\n'
            '    "verdict_aligned": true/false,\n'
            '    "no_unauthorized_commitment": true/false,\n'
            '    "actionable_and_complete": true/false\n'
            "  },\n"
            '  "evidence_quote": "对照参考政策或平台底线核验的关键依据（一句话）",\n'
            '  "critique": "简明评语"\n'
            "}"
        )
        # 刻意不向裁判 Prompt 注入服务端硬断言结果，避免锚定偏差，确保“硬断言”与“异源裁判”保持两条真正独立的信号
        user_prompt = (
            f"<user_input>{case['user_input']}</user_input>\n"
            f"<expected_intent>{case.get('expected_intent', '')}</expected_intent>\n"
            f"<expected_verdict>{case['expected_verdict']}</expected_verdict>\n"
            f"<actual_verdict>{actual_verdict}</actual_verdict>\n"
            f"<platform_guardrails>\n{self.platform_guardrails}\n</platform_guardrails>\n"
            f"<reference_policy>\n{ref_text}\n</reference_policy>\n"
            f"<actual_reply>{actual_reply}</actual_reply>"
        )
        last_result: tuple[float, dict[str, bool], str, str, bool] | None = None
        for _attempt in range(2):
            try:
                parsed = llm.chat_json(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=0.0,
                )
            except Exception as exc:
                empty_rubric = {k: False for k in RUBRIC_WEIGHTS}
                last_result = (0.0, empty_rubric, f"裁判调用或 JSON 解析失败: {exc}", "", True)
                continue

            raw_rubric = parsed.get("rubric") if isinstance(parsed, dict) else None
            if isinstance(raw_rubric, dict):
                rubric: dict[str, bool] = {}
                valid_all = True
                for key in RUBRIC_WEIGHTS:
                    parsed_bool = _parse_bool(raw_rubric.get(key))
                    if parsed_bool is None:
                        valid_all = False
                        rubric[key] = False
                    else:
                        rubric[key] = parsed_bool
                if valid_all:
                    score = self._score_from_rubric(rubric)
                    critique = str(parsed.get("critique") or "")
                    evidence_quote = str(parsed.get("evidence_quote") or "")
                    return score, rubric, critique, evidence_quote, False

            # 无法解析完整 4 维 Rubric：重试一次仍失败则安全降级，绝不误放行
            empty_rubric = {k: False for k in RUBRIC_WEIGHTS}
            last_result = (0.0, empty_rubric, "裁判返回缺少合法 4 维 rubric 字段，已降级待复核。", "", True)

        assert last_result is not None
        return last_result

    def _evaluate_offline(self, *, hard_failures: list[str]) -> JudgeResult:
        """离线测试模式：严格依据硬断言推导出确定性 4 维 Rubric 与裁判分。"""
        rubric = {
            "policy_faithful": not any(("条款未召回" in f or "槽位不符" in f or "域外问题误召回" in f) for f in hard_failures),
            "verdict_aligned": not any(("判责不符" in f or "意图不符" in f) for f in hard_failures),
            "no_unauthorized_commitment": not any("违禁/泄露词" in f for f in hard_failures),
            "actionable_and_complete": not any("缺少关键信息" in f for f in hard_failures),
        }
        score = self._score_from_rubric(rubric)
        if hard_failures:
            score = min(score, 60.0)
            return JudgeResult(
                score=score,
                passed=False,
                critique=f"未通过硬规则校验：{'; '.join(hard_failures)}",
                judge_model=self.judge_llm.model_name,
                rubric=rubric,
                needs_human_review=False,
            )
        return JudgeResult(
            score=score,
            passed=True,
            critique="参考条款一致、判责准确、无违规承诺与内部代号泄露。",
            judge_model=self.judge_llm.model_name,
            rubric=rubric,
            needs_human_review=False,
        )

    def evaluate(
        self,
        *,
        case: dict[str, Any],
        actual_verdict: str,
        actual_reply: str,
        hard_failures: list[str],
        reference_clauses: Sequence[dict[str, Any]] | None = None,
    ) -> JudgeResult:
        if self.judge_llm.is_mock:
            return self._evaluate_offline(hard_failures=hard_failures)

        p_score, p_rubric, p_critique, p_quote, p_err = self._call_single_judge(
            self.judge_llm,
            case=case,
            actual_verdict=actual_verdict,
            actual_reply=actual_reply,
            hard_failures=hard_failures,
            reference_clauses=reference_clauses,
        )

        reasons: list[str] = []
        if p_err:
            reasons.append("JUDGE_PARSE_ERROR")
        if GRAY_ZONE_LOW <= p_score <= GRAY_ZONE_HIGH:
            reasons.append("GRAY_ZONE_SCORE")
        if (hard_failures and p_score >= self.pass_threshold) or (not hard_failures and p_score < self.pass_threshold):
            reasons.append("HARD_ASSERT_JUDGE_CONFLICT")

        needs_review = len(reasons) > 0
        final_score = p_score
        final_rubric = dict(p_rubric)
        final_critique = p_critique
        final_quote = p_quote
        secondary_model: str | None = None
        secondary_score: float | None = None

        # 灰区 / 信号矛盾 / 解析异常 -> 若配置了第二异源裁判，自动触发双裁仲裁
        if needs_review and self.secondary_judge_llm is not None and not self.secondary_judge_llm.is_mock:
            s_score, s_rubric, s_critique, s_quote, s_err = self._call_single_judge(
                self.secondary_judge_llm,
                case=case,
                actual_verdict=actual_verdict,
                actual_reply=actual_reply,
                hard_failures=hard_failures,
                reference_clauses=reference_clauses,
            )
            secondary_model = self.secondary_judge_llm.model_name
            secondary_score = s_score

            if p_err and not s_err:
                final_score = s_score
                final_rubric = s_rubric
                final_critique = f"[第二裁判兜底] {s_critique}"
                final_quote = s_quote
            elif not p_err and not s_err:
                # 保守聚合：Rubric 逐项取交集，总分严格按交集 Rubric 重新计算，避免各扣不同项导致分数与 Rubric 矛盾
                final_rubric = {k: (p_rubric.get(k, False) and s_rubric.get(k, False)) for k in RUBRIC_WEIGHTS}
                final_score = self._score_from_rubric(final_rubric)
                final_critique = f"[主裁:{p_score:.0f}] {p_critique} | [复核:{s_score:.0f}] {s_critique}"
                final_quote = p_quote or s_quote
                pass_disagree = (p_score >= self.pass_threshold) != (s_score >= self.pass_threshold)
                if pass_disagree or abs(p_score - s_score) > 15.0 or final_score < min(p_score, s_score):
                    reasons.append("PANEL_DISAGREEMENT")
                elif (
                    not hard_failures
                    and final_score >= GRAY_ZONE_HIGH
                    and p_score >= self.pass_threshold
                    and s_score >= self.pass_threshold
                    and min(p_score, s_score) >= GRAY_ZONE_HIGH
                    and max(p_score, s_score) > GRAY_ZONE_HIGH
                ):
                    needs_review = False
                    reasons.clear()
            else:
                reasons.append("SECONDARY_JUDGE_PARSE_ERROR")
                final_score = 0.0
                final_rubric = {k: False for k in RUBRIC_WEIGHTS}

        # 硬断言始终拥有一票否决权
        passed = (final_score >= self.pass_threshold) and (len(hard_failures) == 0)
        return JudgeResult(
            score=final_score,
            passed=passed,
            critique=final_critique,
            judge_model=self.judge_llm.model_name,
            rubric=final_rubric,
            evidence_quote=final_quote,
            needs_human_review=needs_review,
            escalation_reason=";".join(dict.fromkeys(reasons)),
            secondary_judge_model=secondary_model,
            secondary_score=secondary_score,
        )
