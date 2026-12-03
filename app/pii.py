"""PII 脱敏管道：出网前与审计落库前 mask，对客展示前按轮次 restore。

核心约束：
1. 单一事实源：PII 正则直接从 AfterSaleRuleEngine (config/rules.yaml) 派生，避免多处定义口径分叉；
2. 同形字面量防撞号：若用户输入原文中原本就有 "[PHONE_1]" 字样，发号时自动跳过，避免还原改写原文；
3. 括号变体容错还原：兼容外部大模型偶发把 "[ORDER_1]" 改写为全角 "【ORDER_1】" 的场景；
4. 内存态映射：mapping 仅在单轮请求内存存活，绝不落库、不跨用户共享。
"""
from __future__ import annotations

import re
from typing import Any

from app.llm.client import ChatLLM
from app.rule_engine import AfterSaleRuleEngine

_PLACEHOLDER_RE = re.compile(r"\[([A-Z_]+)_(\d+)\]")
# 兼容大模型回复中偶发将半角方括号转为全角中文方括号的情况（如 【ORDER_1】）
_RESTORE_RE = re.compile(r"[\[\u3010]([A-Z_]+)_(\d+)[\]\u3011]")

_KIND_MAP: dict[str, str] = {
    "id_card": "ID",
    "phone": "PHONE",
    "order_id": "ORDER",
}


class PIIMasker:
    """单轮隐私脱敏与还原器。"""

    def __init__(self, rule_engine: AfterSaleRuleEngine | None = None) -> None:
        engine = rule_engine or AfterSaleRuleEngine()
        self._patterns: list[tuple[str, re.Pattern[str]]] = [
            (_KIND_MAP.get(name, name.upper()), pattern)
            for name, pattern in engine.pii_patterns.items()
        ]
        self.mapping: dict[str, str] = {}
        self._reverse: dict[str, str] = {}
        self._counters: dict[str, int] = {}
        self._reserved: set[str] = set()

    def mask(self, text: str) -> str:
        """将文本中的身份证 / 手机号 / 订单号替换为占位符；无 PII 时原样返回。"""
        body = str(text or "")
        if not body:
            return body
        # 先登记原文中本来就存在的同形占位符，发号时跳过（防撞号改写原文）
        self._reserved.update(m.group(0) for m in _PLACEHOLDER_RE.finditer(body))
        for kind, pattern in self._patterns:
            body = pattern.sub(lambda m, k=kind: self._alloc_placeholder(k, m.group(0)), body)
        return body

    def restore(self, text: str) -> str:
        """将本轮分配的占位符（含半角/全角括号变体）还原为原文；未分配的占位符原样保留。"""
        body = str(text or "")
        if not body or not self.mapping:
            return body

        def _replace(match: re.Match[str]) -> str:
            canonical = f"[{match.group(1)}_{match.group(2)}]"
            return self.mapping.get(canonical, match.group(0))

        return _RESTORE_RE.sub(_replace, body)

    def has_pii(self) -> bool:
        return bool(self.mapping)

    def _alloc_placeholder(self, kind: str, raw_value: str) -> str:
        existing = self._reverse.get(raw_value)
        if existing is not None:
            return existing
        idx = self._counters.get(kind, 0)
        while True:
            idx += 1
            token = f"[{kind}_{idx}]"
            if token not in self._reserved:
                break
        self._counters[kind] = idx
        self.mapping[token] = raw_value
        self._reverse[raw_value] = token
        return token


class MaskingChatLLM:
    """ChatLLM 透明脱敏装饰器：请求外部大模型前自动 mask，收到回复后按轮次还原。"""

    def __init__(self, inner: ChatLLM, *, rule_engine: AfterSaleRuleEngine | None = None) -> None:
        self.inner = inner
        self._rule_engine = rule_engine or AfterSaleRuleEngine()

    @property
    def model_name(self) -> str:
        return self.inner.model_name

    @property
    def is_mock(self) -> bool:
        return self.inner.is_mock

    def chat_text(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        masker = PIIMasker(self._rule_engine)
        masked_user = masker.mask(user_prompt)
        raw = self.inner.chat_text(
            system_prompt=system_prompt,
            user_prompt=masked_user,
            temperature=temperature,
        )
        return masker.restore(raw)

    def chat_json(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict[str, Any]:
        masker = PIIMasker(self._rule_engine)
        masked_user = masker.mask(user_prompt)
        parsed = self.inner.chat_json(
            system_prompt=system_prompt,
            user_prompt=masked_user,
            temperature=temperature,
        )
        return self._restore_obj(parsed, masker)

    @classmethod
    def _restore_obj(cls, obj: Any, masker: PIIMasker) -> Any:
        if isinstance(obj, str):
            return masker.restore(obj)
        if isinstance(obj, list):
            return [cls._restore_obj(item, masker) for item in obj]
        if isinstance(obj, dict):
            return {k: cls._restore_obj(v, masker) for k, v in obj.items()}
        return obj
