"""轻量接入安全与 RBAC 角色/租户隔离（基于标准库实现 HS256 JWT）。

权限原则：
1. 角色与租户分离：buyer（买家）仅可操作同租户下的本人订单与售后单；agent（坐席）可查看同租户工单、执行审核批准/驳回与热更新知识库；
2. 环境隔离与 Fail-Fast：uat / prod 环境默认强制开启 AUTH_MODE=enforce，且缺失或使用开发缺省 JWT_SECRET 时直接拒绝启动；
3. 零外部依赖：基于 Python 标准库 hmac + hashlib + base64 实现 HS256 签名校验。
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import hmac
import json
import logging
import os
import time

from fastapi import Header, HTTPException

logger = logging.getLogger(__name__)

JWT_ALG = "HS256"
DEFAULT_JWT_TTL_SECONDS = 2 * 3600
DEV_JWT_SECRET = "dev-v2-insecure-jwt-secret-change-me"
_SECRET_WARNED = False

VALID_ROLES: frozenset[str] = frozenset({"buyer", "agent"})
STRICT_SECRET_ENVS: frozenset[str] = frozenset({"uat", "prod"})

# 演示账号（仅用于 dev/test 环境前端一键切换演示；uat/prod 禁用演示签发接口）
DEMO_ACCOUNTS: dict[str, dict[str, str]] = {
    "buyer-1": {"role": "buyer", "display_name": "演示买家-林女士", "tenant_id": "default"},
    "buyer-2": {"role": "buyer", "display_name": "演示买家-陈先生", "tenant_id": "default"},
    "agent-01": {"role": "agent", "display_name": "售后坐席-工号01", "tenant_id": "default"},
}


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64d(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode((text + pad).encode("ascii"))


def validate_security_config(app_env: str) -> None:
    """启动期强校验：uat / prod 必须通过环境变量注入高强度 JWT_SECRET，禁止静默回退到开发密钥。"""
    if app_env not in STRICT_SECRET_ENVS:
        return
    secret = (os.environ.get("JWT_SECRET") or "").strip()
    if not secret or secret == DEV_JWT_SECRET or len(secret) < 16:
        raise RuntimeError(
            f"安全配置校验失败：运行环境 APP_ENV={app_env!r} 必须通过环境变量注入长度 >= 16 且非默认值的 JWT_SECRET。"
        )


def jwt_secret(app_env: str = "dev") -> bytes:
    global _SECRET_WARNED
    if app_env in STRICT_SECRET_ENVS:
        validate_security_config(app_env)
        return os.environ["JWT_SECRET"].strip().encode("utf-8")
    secret = (os.environ.get("JWT_SECRET") or "").strip()
    if secret:
        return secret.encode("utf-8")
    if not _SECRET_WARNED:
        _SECRET_WARNED = True
        logger.warning("JWT_SECRET 未配置，当前 dev/test 环境使用开发缺省密钥；uat/prod 必须注入独立强密钥。")
    return DEV_JWT_SECRET.encode("utf-8")


def is_auth_enforced(app_env: str) -> bool:
    override = (os.environ.get("AUTH_MODE") or "").strip().lower()
    if override == "enforce":
        return True
    if override == "optional":
        return False
    return app_env in STRICT_SECRET_ENVS


@dataclass(frozen=True)
class Identity:
    sub: str        # buyer-1 / agent-01
    role: str       # buyer / agent
    tenant_id: str = "default"


def create_access_token(
    *,
    sub: str,
    role: str,
    tenant_id: str = "default",
    ttl_seconds: int = DEFAULT_JWT_TTL_SECONDS,
    now: int | None = None,
    app_env: str = "dev",
) -> str:
    if role not in VALID_ROLES:
        raise ValueError(f"不支持的角色: {role!r}")
    issued = int(now if now is not None else time.time())
    header = {"alg": JWT_ALG, "typ": "JWT"}
    payload = {
        "sub": sub,
        "role": role,
        "tenant_id": tenant_id,
        "iat": issued,
        "exp": issued + int(ttl_seconds),
    }
    h_seg = _b64e(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_seg = _b64e(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_seg}.{p_seg}".encode("ascii")
    sig = hmac.new(jwt_secret(app_env), signing_input, hashlib.sha256).digest()
    return f"{h_seg}.{p_seg}.{_b64e(sig)}"


def decode_access_token(token: str, *, now: int | None = None, app_env: str = "dev") -> Identity:
    parts = str(token or "").split(".")
    if len(parts) != 3:
        raise HTTPException(status_code=401, detail="无效的访问令牌格式")
    h_seg, p_seg, s_seg = parts
    try:
        header = json.loads(_b64d(h_seg))
        payload = json.loads(_b64d(p_seg))
        sig = _b64d(s_seg)
    except Exception as exc:
        raise HTTPException(status_code=401, detail="访问令牌解码失败") from exc

    if header.get("alg") != JWT_ALG:
        raise HTTPException(status_code=401, detail="不支持的令牌签名算法")

    expected_sig = hmac.new(jwt_secret(app_env), f"{h_seg}.{p_seg}".encode("ascii"), hashlib.sha256).digest()
    if not hmac.compare_digest(sig, expected_sig):
        raise HTTPException(status_code=401, detail="访问令牌签名校验失败")

    current = int(now if now is not None else time.time())
    exp = int(payload.get("exp") or 0)
    if exp <= current:
        raise HTTPException(status_code=401, detail="访问令牌已过期")

    sub = str(payload.get("sub") or "").strip()
    role = str(payload.get("role") or "").strip()
    tenant_id = str(payload.get("tenant_id") or "default").strip()
    if not sub or role not in VALID_ROLES:
        raise HTTPException(status_code=401, detail="访问令牌缺少有效身份声明")
    return Identity(sub=sub, role=role, tenant_id=tenant_id)


def resolve_identity(authorization: str | None, *, app_env: str) -> Identity | None:
    """解析 Bearer Token：携带令牌时始终强校验；未携带时按 AUTH_MODE 决定是否 401 拦截。"""
    raw = str(authorization or "").strip()
    if raw:
        if not raw.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Authorization 头必须采用 Bearer Token 格式")
        return decode_access_token(raw[7:].strip(), app_env=app_env)
    if is_auth_enforced(app_env):
        raise HTTPException(status_code=401, detail="缺少身份认证令牌（Authorization: Bearer ...）")
    return None


def assert_customer_scope(identity: Identity | None, target_customer_id: str) -> None:
    """防止买家越权访问/操作他人订单与售后单（坐席可跨客户处理工单）。"""
    if identity is None or identity.role == "agent":
        return
    if identity.sub != target_customer_id:
        raise HTTPException(status_code=403, detail="无权操作其他买家的订单或售后单")


def assert_tenant_scope(identity: Identity | None, target_tenant_id: str) -> None:
    """防止携带令牌的请求通过伪造 tenant_id 参数跨租户读写缓存或重载知识库。"""
    if identity is None:
        return
    if identity.tenant_id != str(target_tenant_id or "").strip():
        raise HTTPException(status_code=403, detail="无权跨租户访问或操作数据")


def assert_agent_role(identity: Identity | None) -> None:
    """敏感管理与资金审核接口（审核退款、热更新知识库、审计清理）仅允许坐席角色调用。"""
    if identity is None:
        return
    if identity.role != "agent":
        raise HTTPException(status_code=403, detail="权限不足：该操作仅限售后人工坐席执行")


def optional_auth_header(authorization: str | None = Header(default=None)) -> str | None:
    return authorization
