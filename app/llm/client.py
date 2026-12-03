"""OpenAI 兼容大模型客户端（支持业务主模型、异源裁判模型与离线测试 Mock）。"""
from __future__ import annotations

import json
from typing import Any, Protocol

import httpx

from app.settings import AppSettings


class ChatLLM(Protocol):
    model_name: str
    is_mock: bool

    def chat_json(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict[str, Any]:
        ...

    def chat_text(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        ...


class OpenAICompatibleChatClient:
    """标准 OpenAI 兼容 Chat Completions 客户端（DeepSeek / Qwen / GPT-4o 等）。"""

    def __init__(self, *, model_name: str, base_url: str, api_key: str, timeout_seconds: int = 45) -> None:
        self.model_name = model_name
        self.is_mock = False
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout_seconds

    def _call(self, *, system_prompt: str, user_prompt: str, temperature: float, json_mode: bool) -> str:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        resp = httpx.post(
            f"{self._base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"] or "").strip()

    def chat_text(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        return self._call(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            json_mode=False,
        )

    def chat_json(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict[str, Any]:
        raw = self._call(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            json_mode=True,
        )
        return json.loads(raw)


class MockChatClient:
    """离线测试用确定性模型替身（仅 APP_ENV=test 或未配 API Key 时使用）。"""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.is_mock = True

    def chat_text(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        return user_prompt

    def chat_json(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict[str, Any]:
        return {"ok": True, "model": self.model_name}


def build_target_llm(settings: AppSettings) -> ChatLLM:
    if settings.llm_provider == "openai_compatible" and settings.llm_api_key and settings.llm_base_url:
        return OpenAICompatibleChatClient(
            model_name=settings.llm_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return MockChatClient(model_name=settings.llm_model)


def build_judge_llm(settings: AppSettings) -> ChatLLM:
    if settings.judge_provider == "openai_compatible" and settings.judge_api_key and settings.judge_base_url:
        return OpenAICompatibleChatClient(
            model_name=settings.judge_model,
            base_url=settings.judge_base_url,
            api_key=settings.judge_api_key,
            timeout_seconds=settings.judge_timeout_seconds,
        )
    return MockChatClient(model_name=settings.judge_model)
