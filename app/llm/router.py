"""大模型主备热备与指数退避熔断网关。

设计要点：
1. 三档容灾：primary（主模型）-> fallback（异源热备模型）-> degraded（显式降级异常或确定性规则兜底）；
2. 精确熔断判定：仅对 5xx / 429 / 超时 / 网络异常计入熔断；401 / 402 / 403 等鉴权或余额配置错误直接上抛；
3. 并发安全与单探针防惊群：通过 threading.Lock 保护全部状态转移，HALF_OPEN 状态下同时仅放行 1 个探针请求；
4. 有界内存：transitions 与 failover_events 均使用固定容量 deque，避免长跑服务内存泄漏。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Any, Callable

import httpx

from app.llm.client import ChatLLM


class LLMDegradedError(RuntimeError):
    """主备在线模型均熔断或不可用时抛出，通知上层节点平滑切换至确定性规则话术模板。"""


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
    """线程安全的三态熔断器（closed / open / half-open），半开仅放行单探针并支持失败指数退避。"""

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
        max_transitions: int = 200,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout = float(recovery_timeout)
        self.max_recovery_timeout = max(float(max_recovery_timeout), float(recovery_timeout))
        self._current_recovery_timeout = float(recovery_timeout)
        self._clock = clock
        self._lock = threading.Lock()
        self._state = self.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False
        self.transitions: deque[dict[str, Any]] = deque(maxlen=max_transitions)

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count

    @property
    def current_recovery_timeout(self) -> float:
        with self._lock:
            return self._current_recovery_timeout

    def allow_request(self) -> bool:
        with self._lock:
            if self._state == self.CLOSED:
                return True
            if self._state == self.OPEN:
                elapsed = max(0.0, self._clock() - (self._opened_at or 0.0))
                if elapsed < self._current_recovery_timeout:
                    return False
                self._transition_locked(
                    self.HALF_OPEN,
                    f"冷却满 {self._current_recovery_timeout:.0f}s，转半开单探针试探",
                )
                self._probe_in_flight = True
                return True
            # HALF_OPEN：严格限制单探针，防止并发惊群压垮刚恢复的下游模型
            if self._probe_in_flight:
                return False
            self._probe_in_flight = True
            return True

    def release_probe(self) -> None:
        """非熔断类异常（如 401/403 配置错误或业务解析异常）发生时释放半开探针锁，防止熔断器永久卡死。"""
        with self._lock:
            self._probe_in_flight = False

    def record_success(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._probe_in_flight = False
            if self._state == self.HALF_OPEN:
                self._current_recovery_timeout = self.recovery_timeout
                self._transition_locked(self.CLOSED, "半开探针成功，恢复闭合")

    def record_failure(self, reason: str = "") -> None:
        with self._lock:
            self._probe_in_flight = False
            if self._state == self.HALF_OPEN:
                self._failure_count = self.failure_threshold
                self._current_recovery_timeout = min(self.max_recovery_timeout, self._current_recovery_timeout * 2.0)
                self._opened_at = self._clock()
                self._transition_locked(
                    self.OPEN,
                    f"半开探针失败({reason})，冷却翻倍至 {self._current_recovery_timeout:.0f}s",
                )
                return
            if self._state == self.OPEN:
                return
            self._failure_count += 1
            if self._failure_count >= self.failure_threshold:
                self._opened_at = self._clock()
                self._transition_locked(self.OPEN, f"连续 {self._failure_count} 次熔断失败({reason})")

    def _transition_locked(self, to_state: str, reason: str) -> None:
        self.transitions.append({"from": self._state, "to": to_state, "reason": reason})
        self._state = to_state


@dataclass
class FailoverEvent:
    from_tier: str
    to_tier: str
    reason: str


class FailoverChatLLM:
    """三档容灾 ChatLLM：primary -> fallback -> degraded（抛 LLMDegradedError 交由上层走规则模板，或调用自定义兜底）。"""

    def __init__(
        self,
        *,
        primary: ChatLLM,
        fallback: ChatLLM | None = None,
        degraded: ChatLLM | None = None,
        primary_breaker: CircuitBreaker | None = None,
        fallback_breaker: CircuitBreaker | None = None,
        max_events: int = 200,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.degraded = degraded
        self.primary_breaker = primary_breaker or CircuitBreaker(name="primary")
        self.fallback_breaker = fallback_breaker or CircuitBreaker(name="fallback")
        self._event_lock = threading.Lock()
        self.failover_events: deque[FailoverEvent] = deque(maxlen=max_events)
        self.last_tier: str = "primary"

    @property
    def model_name(self) -> str:
        return self.primary.model_name

    @property
    def is_mock(self) -> bool:
        return self.primary.is_mock and (self.fallback is None or self.fallback.is_mock)

    def _record_event(self, from_tier: str, to_tier: str, reason: str) -> None:
        with self._event_lock:
            self.failover_events.append(FailoverEvent(from_tier, to_tier, reason))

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
                    self.primary_breaker.release_probe()
                    raise
                self.primary_breaker.record_failure(type(exc).__name__)
                self._record_event("primary", "fallback" if self.fallback is not None else "degraded", str(exc))
        else:
            self._record_event("primary", "fallback" if self.fallback is not None else "degraded", "primary_breaker_open")

        # 2. 异源热备模型
        if self.fallback is not None:
            if self.fallback_breaker.allow_request():
                try:
                    result = getattr(self.fallback, method)(**kwargs)
                    self.fallback_breaker.record_success()
                    self.last_tier = "fallback"
                    return result
                except Exception as exc:
                    if not is_circuit_failure(exc):
                        self.fallback_breaker.release_probe()
                        raise
                    self.fallback_breaker.record_failure(type(exc).__name__)
                    self._record_event("fallback", "degraded", str(exc))
            else:
                self._record_event("fallback", "degraded", "fallback_breaker_open")

        # 3. 降级模式：优先由上层节点捕获 LLMDegradedError 回退确定性规则话术，绝不原样吐 Prompt
        self.last_tier = "degraded"
        if self.degraded is not None:
            return getattr(self.degraded, method)(**kwargs)
        raise LLMDegradedError("主备在线大模型均不可用，已触发确定性规则话术降级。")

    def chat_text(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        return str(self._invoke("chat_text", system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature))

    def chat_json(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict[str, Any]:
        return dict(self._invoke("chat_json", system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature))
