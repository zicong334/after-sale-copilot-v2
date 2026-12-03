"""节点 1：意图识别 + 槽位抽取 + YAML 规则引擎安全/风控初筛。"""
from __future__ import annotations

import logging
import re
from typing import Any

from app.agent.state import AgentState
from app.llm.client import ChatLLM
from app.rule_engine import AfterSaleRuleEngine

logger = logging.getLogger(__name__)

VALID_INTENTS: frozenset[str] = frozenset({"policy_qa", "order_judge", "handoff"})
VALID_REASONS: frozenset[str] = frozenset(
    {"七天无理由", "质量问题", "错发漏发", "物流破损", "尺码不符"}
)

# 明确指向“当前这笔订单”的指代模式（配合退换词时应判为 order_judge，避免误归为泛政策问答）
_ORDER_REF_RE = re.compile(r"(?:这单|这一单|这个订单|这笔订单|该订单|本订单|我的订单|\bORD-[A-Za-z0-9-]{2,}\b)", re.I)
_ORDER_RETURN_TOPICS: tuple[str, ...] = ("退货", "退款", "换货", "退换", "售后", "能退", "可以退", "支持退")

# 剥离否定语境（如“不是质量问题，只是不喜欢”），防止朴素子串误判把 7 天窗口放宽到 15 天
_NEGATED_REASON_RE = re.compile(
    r"(?:不是|并非|非|没有|没|并无|毫无|无任何|不算|不属于|无(?=质量|破损|瑕疵|故障))"
    r"[^\s，。；！？、]{0,3}"
    r"(?:质量问题|质量|破损|瑕疵|故障|开胶|脱线|错发|漏发|发错|少发|物流破损)"
)

# 按特异度从高到低匹配（物流破损必须在质量问题之前，避免“破损”被提前吞掉）
_REASON_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "物流破损",
        ("物流破损", "快递破", "外包装破", "快递摔", "箱子压", "外箱破", "压瘪", "压扁", "运输破损", "运输损坏", "快递盒"),
    ),
    (
        "错发漏发",
        ("错发", "漏发", "发错", "少发", "漏寄", "少寄", "缺件", "少了一件", "颜色不对", "发成别的"),
    ),
    (
        "质量问题",
        ("质量", "开胶", "脱线", "破损", "故障", "坏了", "瑕疵", "崩了", "开线", "掉色", "起球", "污渍", "无法开机", "异响", "漏水"),
    ),
    (
        "尺码不符",
        ("尺码", "偏大", "偏小", "穿不了", "换码", "套麻袋", "裹粽子", "太肥", "太紧", "太大", "太小", "买大了", "买小了", "不合身", "换大一号", "换小一号"),
    ),
    (
        "七天无理由",
        ("无理由", "不想要", "不喜欢", "拍错", "多拍", "退货", "退款"),
    ),
)

# 通用政策咨询特征词（即便会话关联了订单，纯咨询此类问题也应路由到 policy_qa）
_POLICY_QA_HINTS: tuple[str, ...] = (
    "包邮",
    "运费谁",
    "谁承担",
    "谁出运费",
    "运费怎么算",
    "运费补贴",
    "运费险",
    "偏远地区",
    "新疆",
    "西藏",
    "内蒙古",
    "港澳台",
    "海外",
    "多久到账",
    "多久能到账",
    "几天到账",
    "退款到账",
    "到账时效",
    "多久发货",
    "什么时候发货",
    "预售",
    "修改地址",
    "改地址",
    "换货流程",
    "换货周期",
    "满减",
    "优惠券",
    "怎么算",
    "怎么计算",
    "支持无理由吗",
    "能无理由退吗",
    "能退吗",
    "政策",
    "规定",
)

# 明确针对当前订单发起售后判责/退换操作的特征词
_ORDER_ACTION_HINTS: tuple[str, ...] = (
    "申请退货",
    "申请退款",
    "申请换货",
    "申请售后",
    "我要退",
    "我想退",
    "想退货",
    "想退款",
    "想换货",
    "要退货",
    "要退款",
    "要换货",
    "帮我退",
    "给我退",
    "办理退货",
    "走无理由",
    "退掉",
    "退钱",
    "不想要了",
    "不喜欢了",
    "开胶",
    "脱线",
    "坏了",
    "瑕疵",
    "崩了",
    "开线",
    "错发",
    "漏发",
    "发错",
    "少发",
    "少了一件",
    "缺件",
    "摔烂",
    "摔碎",
    "压瘪",
    "破损了",
    "套麻袋",
    "裹粽子",
    "穿不了",
    "换码",
    "偏大了",
    "偏小了",
    "买大了",
    "买小了",
    "拆封试穿",
    "签收时间查不到",
    "已经签收",
    "刚签收",
    "签收",
    "破例",
)


class IntentNode:
    """独立可调试的意图与风控初筛节点。"""

    def __init__(self, *, rule_engine: AfterSaleRuleEngine, llm: ChatLLM) -> None:
        self.rule_engine = rule_engine
        self.llm = llm

    def _infer_reason(self, text: str, order: dict[str, Any] | None) -> str:
        if order and order.get("reason"):
            explicit = str(order["reason"]).strip()
            if explicit in VALID_REASONS:
                return explicit
        sanitized = _NEGATED_REASON_RE.sub("", str(text or ""))
        for reason, keywords in _REASON_HINTS:
            if any(kw in sanitized for kw in keywords):
                return reason
        return "七天无理由"

    def _classify_offline(self, text: str, order: dict[str, Any] | None) -> str:
        """离线测试与 LLM 异常时的确定性兜底路由。"""
        if order is None:
            return "policy_qa"
        if order.get("force_judge"):
            return "order_judge"

        has_order_action = any(kw in text for kw in _ORDER_ACTION_HINTS)
        has_order_targeted_return = bool(_ORDER_REF_RE.search(text)) and any(
            kw in text for kw in _ORDER_RETURN_TOPICS
        )
        has_policy_question = any(kw in text for kw in _POLICY_QA_HINTS)

        # 明确指代当前订单询问退换资格（如“这单我能退货吗？”），路由至 order_judge
        if has_order_action or has_order_targeted_return:
            return "order_judge"
        # 即使带了订单上下文，若仅咨询通用政策且未对当前订单提出退换/售后诉求，路由至 policy_qa
        if has_policy_question:
            return "policy_qa"

        # 既无明确售后动作也无政策词时，若文本为疑问句且未显式指定售后原因，优先按咨询处理
        if not order.get("reason") and any(ch in text for ch in ("?", "？", "吗")):
            return "policy_qa"
        return "order_judge"

    def __call__(self, state: AgentState) -> dict[str, Any]:
        text = str(state.get("user_input") or "").strip()
        order = state.get("order")

        # 1. YAML 规则引擎安全与升级初筛（最高优先级，不受是否携带订单影响）
        check = self.rule_engine.check_input(text)
        if check.blocked:
            return {
                "intent": "blocked",
                "verdict": "BLOCKED",
                "rule_hits": check.hit_rules,
                "block_reason": check.reason,
            }
        if check.escalate:
            return {
                "intent": "handoff",
                "verdict": "NEED_HUMAN",
                "rule_hits": check.hit_rules,
                "block_reason": check.reason,
            }

        # 2. 诉求槽位抽取 + 显式售后发起入口短路
        reason = self._infer_reason(text, order)
        if order is not None and order.get("force_judge"):
            return {
                "intent": "order_judge",
                "reason": reason,
                "rule_hits": [],
                "block_reason": "",
            }

        # 3. 区分「订单判责」「政策问答」与「人工升级」
        if not self.llm.is_mock:
            try:
                order_hint = (
                    f"是（订单号 {order.get('order_id') or '未知'}，状态 {order.get('status') or '未知'}）"
                    if order is not None
                    else "否"
                )
                parsed = self.llm.chat_json(
                    system_prompt=(
                        "你是电商售后意图与槽位分类器。请仅输出 JSON："
                        '{"intent": "policy_qa|order_judge|handoff", "reason": "七天无理由|质量问题|错发漏发|物流破损|尺码不符"}。'
                        "判断原则：\n"
                        "1. 若当前未关联订单（是否关联订单：否），且买家咨询退换货规则、运费、包邮、时效、流程或域外闲聊，intent 必须为 policy_qa；\n"
                        "2. 即使当前会话关联了订单，如果买家只是询问通用规则/政策（如包邮门槛、偏远地区、退款到账时效、发货时效、改地址、满减计算等），而非对本订单发起退换或售后申请，intent 必须为 policy_qa；\n"
                        "3. 仅当买家针对具体订单发起退货、换货、退款或质量/错发/破损/尺码售后诉求时，intent 为 order_judge；\n"
                        "4. 买家情绪升级、要求维权/投诉/转人工时，intent 为 handoff；\n"
                        "5. 注意否定表达（如“不是质量问题，只是不喜欢”应抽取 reason 为 七天无理由）。"
                    ),
                    user_prompt=f"是否关联订单：{order_hint}\n买家输入：{text}",
                    temperature=0.0,
                )
                intent = str(parsed.get("intent") or "").strip()
                if order is None and intent == "order_judge":
                    logger.warning("未关联订单但在线意图分类返回 order_judge，已代码级硬钳制为 policy_qa。")
                    intent = "policy_qa"
                llm_reason = str(parsed.get("reason") or "").strip()
                final_reason = (
                    str(order["reason"]).strip()
                    if (order and order.get("reason") and str(order["reason"]).strip() in VALID_REASONS)
                    else (llm_reason if llm_reason in VALID_REASONS else reason)
                )
                if intent in VALID_INTENTS:
                    return {
                        "intent": intent,
                        "reason": final_reason,
                        "rule_hits": [],
                        "block_reason": "",
                    }
            except Exception as exc:
                logger.warning("在线意图分类调用失败，已回退确定性兜底路由: %s", exc)

        offline_intent = self._classify_offline(text, order)
        return {
            "intent": offline_intent,
            "reason": reason,
            "rule_hits": [],
            "block_reason": "",
        }
