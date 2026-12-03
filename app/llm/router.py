"""大模型主备热备与指数退避熔断网关（源自旧版 W10/R12 审计成果，精简适配 v2 ChatLLM）。

设计要点：
1. 三档容灾：primary（主模型）-> fallback（备胎异源模型）-> degraded（MockChatClient 规则兜底）；
2. 精确熔断判定：仅对 5xx / 429 / 超时 / 网络异常计入熔断；401 / 402 / 403 等鉴权或余额配置错误直接上抛，不隐藏故障；
3. 指数退避恢复：closed -> open（连续 N 次失败）-> half-open（放行探针）；若探针失败则冷却翻倍（上限 max_recovery_timeout），防止下游长期故障时反复撞满超时。
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable

import httpx

from app.llm.client import ChatLLM, MockChatClient


def is_circuit_failure(exc: BaseException) -> bool:
    """仅将可恢复的下游波动（5xx / 429 / 超时 / 网络错误）计入熔断，4xx 配置/鉴权错误直接上抛。"""
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError, TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code == 429 or code >= 500
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code == 429 or status_code >= 500
    return False


class CircuitBreaker:
    """三态熔断器（closed / open / half-open），半开失败支持指数退避。"""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half-open"

    def __init__(
        self,
        *,
        name: str = "primary",
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        max_recovery_timeout: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout = float(recovery_timeout)
        self.max_recovery_timeout = max(float(max_recovery_timeout), float(recovery_timeout))
        self._current_recovery_timeout = float(recovery_timeout)
        self._clock = clock
        self._state = self.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self.transitions: list[dict[str, Any]] = []

    @property
    def state(self) -> str:
        return self._state

    @property
    def failure_count(self) -> int:
        return self._failure_count

    @property
    def current_recovery_timeout(self) -> float:
        return self._current_recovery_timeout

    def allow_request(self) -> bool:
        if self._state == self.CLOSED:
            return True
        if self._state == self.OPEN:
            elapsed = max(0.0, self._clock() - (self._opened_at or 0.0))
            if elapsed < self._current_recovery_timeout:
                return False
            self._transition(self.HALF_OPEN, f"冷却满 {self._current_recovery_timeout:.0f}s，转半开探测")
            return True
        return True

    def record_success(self) -> None:
        self._failure_count = 0
        if self._state == self.HALF_OPEN:
            self._current_recovery_timeout = self.recovery_timeout
            self._transition(self.CLOSED, "半开探针成功，恢复闭合")

    def record_failure(self, reason: str = "") -> None:
        if self._state == self.HALF_OPEN:
            self._failure_count = self.failure_threshold
            self._current_recovery_timeout = min(self.max_recovery_timeout, self._current_recovery_timeout * 2.0)
            self._opened_at = self._clock()
            self._transition(
                self.OPEN,
                f"半开探针失败({reason})，冷却翻倍至 {self._current_recovery_timeout:.0f}s",
            )
            return
        if self._state == self.OPEN:
            return
        self._failure_count += 1
        if self._failure_count >= self.failure_threshold:
            self._opened_at = self._clock()
            self._transition(self.OPEN, f"连续 {self._failure_count} 次熔断失败({reason})")

    def _transition(self, to_state: str, reason: str) -> None:
        self.transitions.append({"from": self._state, "to": to_state, "reason": reason})
        self._state = to_state


@dataclass
class FailoverEvent:
    from_tier: str
    to_tier: str
    reason: str


class FailoverChatLLM:
    """三档容灾 ChatLLM：primary -> fallback -> degraded（离线规则兜底）。"""

    def __init__(
        self,
        *,
        primary: ChatLLM,
        fallback: ChatLLM | None = None,
        degraded: ChatLLM | None = None,
        primary_breaker: CircuitBreaker | None = None,
        fallback_breaker: CircuitBreaker | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.degraded = degraded or MockChatClient(model_name=f"{primary.model_name}-degraded")
        self.primary_breaker = primary_breaker or CircuitBreaker(name="primary")
        self.fallback_breaker = fallback_breaker or CircuitBreaker(name="fallback")
        self.failover_events: list[FailoverEvent] = []
        self.last_tier: str = "primary"

    @property
    def model_name(self) -> str:
        return self.primary.model_name

    @property
    def is_mock(self) -> bool:
        return self.primary.is_mock and (self.fallback is None or self.fallback.is_mock)

    def _invoke(self, method: str, **kwargs: Any) -> Any:
        # 1. 主模型
        if self.primary_breaker.allow_request():
            try:
                result = getattr(self.primary, method)(**kwargs)
                self.primary_breaker.record_success()
                self.last_tier = "primary"
                return result
            except Exception as exc:
                if not is_circuit_failure(exc):
                    raise
                self.primary_breaker.record_failure(type(exc).__name__)
                self.failover_events.append(FailoverEvent("primary", "fallback", str(exc)))
        else:
            self.failover_events.append(FailoverEvent("primary", "fallback", "primary_breaker_open"))

        # 2. 备胎模型
        if self.fallback is not None and self.fallback_breaker.allow_request():
            try:
                result = getattr(self.fallback, method)(**kwargs)
                self.fallback_breaker.record_success()
                self.last_tier = "fallback"
                return result
            except Exception as exc:
                if not is_circuit_failure(exc):
                    raise
                self.fallback_breaker.record_failure(type(exc).__name__)
                self.failover_events.append(FailoverEvent("fallback", "degraded", str(exc)))
        elif self.fallback is not None:
            self.failover_events.append(FailoverEvent("fallback", "degraded", "fallback_breaker_open"))

        # 3. 确定性降级兜底
        self.last_tier = "degraded"
        return getattr(self.degraded, method)(**kwargs)

    def chat_text(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        return str(self._invoke("chat_text", system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature))

    def chat_json(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict[str, Any]:
        return dict(self._invoke("chat_json", system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature))
