"""从旧版精简迁入的核心工程护栏测试：PII 脱敏、RBAC 鉴权、指数退避熔断容灾、坏例回流、Seed 与前端交付物守卫。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import inspect

from app.db import build_engine
from app.eval.badcases import promote_badcase_to_draft
from app.llm.router import CircuitBreaker, FailoverChatLLM
from app.main import create_app
from app.pii import MaskingChatLLM, PIIMasker
from app.security import create_access_token
from app.seed import seed_demo_orders
from app.settings import PROJECT_ROOT, load_settings


class _EchoChatLLM:
    def __init__(self, model_name: str = "deepseek-chat") -> None:
        self.model_name = model_name
        self.is_mock = False
        self.seen_prompts: list[str] = []

    def chat_text(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        self.seen_prompts.append(user_prompt)
        return f"已收到：{user_prompt}"

    def chat_json(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict[str, Any]:
        self.seen_prompts.append(user_prompt)
        return {"echo": user_prompt}


class _FailingChatLLM:
    def __init__(self, model_name: str, exc: Exception) -> None:
        self.model_name = model_name
        self.is_mock = False
        self._exc = exc
        self.calls = 0

    def chat_text(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        self.calls += 1
        raise self._exc

    def chat_json(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict[str, Any]:
        self.calls += 1
        raise self._exc


def test_pii_masker_and_b3_placeholder_collision_guard():
    # B3：用户原文已包含字面量 [PHONE_1] 时，真实手机号必须跳过 1 号分配为 [PHONE_2]，还原时不得改写原文 [PHONE_1]
    raw = "模板 [PHONE_1] 手机号 13800138000 订单 ORD-9988"
    masker = PIIMasker()
    masked = masker.mask(raw)
    assert "13800138000" not in masked
    assert "ORD-9988" not in masked
    assert "[PHONE_1]" in masked
    assert "[PHONE_2]" in masked
    assert "[ORDER_1]" in masked
    assert masker.restore(masked) == raw

    inner = _EchoChatLLM()
    wrapped = MaskingChatLLM(inner)
    reply = wrapped.chat_text(system_prompt="sys", user_prompt=raw)
    assert "13800138000" not in inner.seen_prompts[0]
    assert "ORD-9988" not in inner.seen_prompts[0]
    assert "13800138000" in reply and "ORD-9988" in reply


def test_rbac_enforcement_blocks_buyer_self_approve_and_cross_customer_access(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "enforce")
    app = create_app(load_settings(env="test"))
    with app.state.session_factory() as s:
        assert seed_demo_orders(s) == 8
        assert seed_demo_orders(s) == 0  # 幂等

    client = TestClient(app)

    # 1. 匿名访问直接 401
    assert client.get("/api/v2/orders").status_code == 401

    # 2. 获取演示买家与坐席 Token
    buyer_tok = client.post("/api/v2/auth/demo-token", json={"account_id": "buyer-1"}).json()["token"]
    agent_tok = client.post("/api/v2/auth/demo-token", json={"account_id": "agent-01"}).json()["token"]
    buyer_hdr = {"Authorization": f"Bearer {buyer_tok}"}
    agent_hdr = {"Authorization": f"Bearer {agent_tok}"}

    # 3. 伪造/过期 Token 401
    expired_tok = create_access_token(sub="buyer-1", role="buyer", ttl_seconds=-10)
    assert client.get("/api/v2/orders", headers={"Authorization": f"Bearer {expired_tok}"}).status_code == 401

    # 4. 买家只能看到自己的订单（看不到 buyer-2 的 ORD-DEMO-OTHER）
    my_orders = client.get("/api/v2/orders", headers=buyer_hdr).json()["orders"]
    assert all(o["customer_id"] == "buyer-1" for o in my_orders)
    assert not any(o["order_id"] == "ORD-DEMO-OTHER" for o in my_orders)

    # 5. 买家冒充他人发起售后 -> 403
    r_other = client.post(
        "/api/v2/after-sales/initiate",
        headers=buyer_hdr,
        json={"order_id": "ORD-DEMO-OTHER", "customer_id": "buyer-2", "reason": "七天无理由"},
    )
    assert r_other.status_code == 403

    # 6. 买家正常对本人订单发起售后 -> 200
    r_init = client.post(
        "/api/v2/after-sales/initiate",
        headers=buyer_hdr,
        json={"order_id": "ORD-DEMO-OK", "customer_id": "buyer-1", "reason": "七天无理由"},
    )
    assert r_init.status_code == 200
    ticket_id = r_init.json()["ticket_id"]

    # 7. 买家企图自审退款或热更新知识库 -> 403
    assert (
        client.post(
            f"/api/v2/after-sales/{ticket_id}/review",
            headers=buyer_hdr,
            json={"reviewer_id": "agent-01", "approve": True, "note": "自审"},
        ).status_code
        == 403
    )
    assert client.post("/api/v2/kb/reload", headers=buyer_hdr).status_code == 403

    # 8. 坐席审核通过 -> 200，且 reviewer_id 强制来自令牌而非请求体伪造
    r_rev = client.post(
        f"/api/v2/after-sales/{ticket_id}/review",
        headers=agent_hdr,
        json={"reviewer_id": "forged-id", "approve": True, "note": "核实通过"},
    )
    assert r_rev.status_code == 200
    assert r_rev.json()["status"] == "APPROVED"
    assert r_rev.json()["reviewer_id"] == "agent-01"


def test_circuit_breaker_exponential_backoff_and_failover():
    now = [0.0]
    breaker = CircuitBreaker(
        name="primary",
        failure_threshold=2,
        recovery_timeout=30.0,
        max_recovery_timeout=120.0,
        clock=lambda: now[0],
    )
    primary = _FailingChatLLM("deepseek-chat", httpx.ReadTimeout("timeout"))
    fallback = _EchoChatLLM("qwen-plus")
    router = FailoverChatLLM(primary=primary, fallback=fallback, primary_breaker=breaker)

    # 连续 2 次超时触发开路，自动切备胎
    assert "hello" in router.chat_text(system_prompt="s", user_prompt="hello")
    assert router.last_tier == "fallback"
    assert breaker.state == CircuitBreaker.CLOSED

    assert "hello2" in router.chat_text(system_prompt="s", user_prompt="hello2")
    assert breaker.state == CircuitBreaker.OPEN
    assert primary.calls == 2

    # 冷却未满时直接跳过 primary，不白撞超时
    router.chat_text(system_prompt="s", user_prompt="hello3")
    assert primary.calls == 2

    # 冷却满 30s -> 半开探针再次失败 -> 重新开路且冷却翻倍至 60s
    now[0] = 31.0
    router.chat_text(system_prompt="s", user_prompt="hello4")
    assert primary.calls == 3
    assert breaker.state == CircuitBreaker.OPEN
    assert breaker.current_recovery_timeout == 60.0

    # 401 鉴权错误绝不计入熔断，必须直接上抛
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    resp_401 = httpx.Response(401, request=req)
    auth_bad = _FailingChatLLM("deepseek-chat", httpx.HTTPStatusError("401", request=req, response=resp_401))
    router_401 = FailoverChatLLM(primary=auth_bad, fallback=fallback)
    with pytest.raises(httpx.HTTPStatusError):
        router_401.chat_text(system_prompt="s", user_prompt="hi")
    assert router_401.primary_breaker.failure_count == 0


def test_badcase_promotion_sanitizes_pii_into_isolated_drafts(tmp_path: Path):
    draft_file = promote_badcase_to_draft(
        source_id="TICKET-99",
        user_input="我的手机号 13912345678 订单 ORD-7788 退货被误判了",
        actual_intent="order_judge",
        actual_verdict="INELIGIBLE",
        actual_reply="已核对订单 ORD-7788，暂不支持。",
        expected_verdict="ELIGIBLE",
        reviewer_note="坐席人工核实应允许退货，联系买家 13912345678",
        drafts_dir=tmp_path,
    )
    assert draft_file.is_file()
    data = json.loads(draft_file.read_text(encoding="utf-8"))
    raw_text = json.dumps(data, ensure_ascii=False)
    assert data["pii_masked"] is True
    assert "13912345678" not in raw_text
    assert "ORD-7788" not in raw_text
    assert "[PHONE_1]" in data["user_input"]
    assert "[ORDER_1]" in data["user_input"]


def test_frontend_static_pages_served_and_xss_clean():
    app = create_app(load_settings(env="test"))
    client = TestClient(app)

    r_home = client.get("/")
    r_agent = client.get("/agent.html")
    r_css = client.get("/style.css")
    assert r_home.status_code == 200 and "安心退" in r_home.text
    assert r_agent.status_code == 200 and "坐席审核工作台" in r_agent.text
    assert r_css.status_code == 200

    # XSS 静态守卫：前端代码禁止使用 innerHTML / eval / document.write
    for asset in (PROJECT_ROOT / "frontend").glob("*.*"):
        content = asset.read_text(encoding="utf-8")
        assert "innerHTML" not in content, f"{asset.name} 不允许使用 innerHTML"
        assert "document.write" not in content, f"{asset.name} 不允许使用 document.write"


def test_alembic_bidirectional_migration(monkeypatch, tmp_path: Path):
    db_file = tmp_path / "alembic_test.db"
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+pysqlite:///{db_file.as_posix()}")

    alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))

    command.upgrade(alembic_cfg, "head")
    engine = build_engine(load_settings(env="test"))
    tables = set(inspect(engine).get_table_names())
    assert {"orders", "after_sale_tickets", "policy_chunks", "audit_logs", "eval_runs"} <= tables

    command.downgrade(alembic_cfg, "base")
    tables_after_down = set(inspect(engine).get_table_names())
    assert "orders" not in tables_after_down

    command.upgrade(alembic_cfg, "head")
    tables_reup = set(inspect(engine).get_table_names())
    assert {"orders", "after_sale_tickets", "policy_chunks", "audit_logs", "eval_runs"} <= tables_reup
    engine.dispose()
