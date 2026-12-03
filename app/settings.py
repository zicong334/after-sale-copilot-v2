"""多环境配置加载器：application.yml + application-{dev,test,uat,prod}.yml。

遵循企业标准环境隔离规范：
- 全局 config/application.yml 定义公共参数与默认 active_env；
- 通过 APP_ENV 环境变量切换 dev / test / uat / prod；
- 生产/预发环境的数据库密码、Redis 凭据、模型 API Key 统一从环境变量解析，绝不与开发混用。
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"
_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _resolve_placeholders(obj: Any) -> Any:
    if isinstance(obj, str):
        return _ENV_VAR_RE.sub(lambda m: os.environ.get(m.group(1), ""), obj)
    if isinstance(obj, dict):
        return {k: _resolve_placeholders(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_placeholders(v) for v in obj]
    return obj


@dataclass(frozen=True)
class AppSettings:
    env: str
    app_name: str
    graceful_shutdown_seconds: int
    audit_retention_days: int
    database_url: str
    db_pool_size: int
    db_max_overflow: int
    redis_url: str
    redis_key_prefix: str
    llm_provider: str
    llm_model: str
    llm_base_url: str
    llm_api_key: str
    llm_timeout_seconds: int
    fallback_llm_provider: str
    fallback_llm_model: str
    fallback_llm_base_url: str
    fallback_llm_api_key: str
    fallback_llm_timeout_seconds: int
    judge_provider: str
    judge_model: str
    judge_base_url: str
    judge_api_key: str
    judge_timeout_seconds: int
    secondary_judge_provider: str
    secondary_judge_model: str
    secondary_judge_base_url: str
    secondary_judge_api_key: str
    secondary_judge_timeout_seconds: int
    embedding_provider: str
    embedding_model: str
    embedding_base_url: str
    embedding_api_key: str
    rerank_provider: str
    rerank_model: str
    rerank_base_url: str
    rerank_api_key: str
    top_k_recall: int
    top_k_final: int
    rrf_k: int
    rag_similarity_threshold: float
    cache_similarity_threshold: float
    cache_ttl_seconds: int
    cache_ttl_jitter_ratio: float


def load_settings(env: str | None = None, config_dir: Path = CONFIG_DIR) -> AppSettings:
    base_path = config_dir / "application.yml"
    base_cfg = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}

    active_env = (env or os.environ.get("APP_ENV") or base_cfg.get("app", {}).get("active_env") or "dev").strip().lower()
    if active_env not in {"dev", "test", "uat", "prod"}:
        raise ValueError(f"不支持的运行环境 APP_ENV={active_env!r}，仅允许 dev/test/uat/prod")

    env_path = config_dir / f"application-{active_env}.yml"
    if not env_path.is_file():
        raise FileNotFoundError(f"缺少环境配置文件: {env_path}")
    env_cfg = yaml.safe_load(env_path.read_text(encoding="utf-8")) or {}

    merged = _resolve_placeholders(_deep_merge(base_cfg, env_cfg))

    app_cfg = merged.get("app", {})
    audit_cfg = merged.get("audit", {})
    db_cfg = merged.get("database", {})
    redis_cfg = merged.get("redis", {})
    llm_cfg = merged.get("llm", {})
    fallback_cfg = merged.get("fallback_llm", {})
    judge_cfg = merged.get("judge_llm", {})
    secondary_judge_cfg = merged.get("secondary_judge_llm", {})
    rag_cfg = merged.get("rag", {})
    cache_cfg = merged.get("cache", {})

    def _read_key(cfg: dict[str, Any], field: str) -> str:
        env_name = str(cfg.get(field) or "").strip()
        return os.environ.get(env_name, "") if env_name else ""

    return AppSettings(
        env=active_env,
        app_name=str(app_cfg.get("name", "after-sale-copilot-v2")),
        graceful_shutdown_seconds=int(app_cfg.get("graceful_shutdown_seconds", 60)),
        audit_retention_days=int(audit_cfg.get("retention_days", 90)),
        database_url=os.environ.get("DATABASE_URL") or str(db_cfg.get("url") or ""),
        db_pool_size=int(db_cfg.get("pool_size", 5)),
        db_max_overflow=int(db_cfg.get("max_overflow", 10)),
        redis_url=os.environ.get("REDIS_URL") or str(redis_cfg.get("url") or ""),
        redis_key_prefix=str(redis_cfg.get("key_prefix") or f"{active_env}:aftersale"),
        llm_provider=str(llm_cfg.get("provider", "mock")),
        llm_model=str(llm_cfg.get("model", "deepseek-chat")),
        llm_base_url=str(llm_cfg.get("base_url") or ""),
        llm_api_key=_read_key(llm_cfg, "api_key_env"),
        llm_timeout_seconds=int(llm_cfg.get("timeout_seconds", 45)),
        fallback_llm_provider=str(fallback_cfg.get("provider", "mock")),
        fallback_llm_model=str(fallback_cfg.get("model") or ""),
        fallback_llm_base_url=str(fallback_cfg.get("base_url") or ""),
        fallback_llm_api_key=_read_key(fallback_cfg, "api_key_env"),
        fallback_llm_timeout_seconds=int(fallback_cfg.get("timeout_seconds", 45)),
        judge_provider=str(judge_cfg.get("provider", "mock")),
        judge_model=str(judge_cfg.get("model", "qwen-plus")),
        judge_base_url=str(judge_cfg.get("base_url") or ""),
        judge_api_key=_read_key(judge_cfg, "api_key_env"),
        judge_timeout_seconds=int(judge_cfg.get("timeout_seconds", 45)),
        secondary_judge_provider=str(secondary_judge_cfg.get("provider", "mock")),
        secondary_judge_model=str(secondary_judge_cfg.get("model") or ""),
        secondary_judge_base_url=str(secondary_judge_cfg.get("base_url") or ""),
        secondary_judge_api_key=_read_key(secondary_judge_cfg, "api_key_env"),
        secondary_judge_timeout_seconds=int(secondary_judge_cfg.get("timeout_seconds", 45)),
        embedding_provider=str(rag_cfg.get("embedding_provider", "local_stub")),
        embedding_model=str(rag_cfg.get("embedding_model", "BAAI/bge-m3")),
        embedding_base_url=str(rag_cfg.get("embedding_base_url") or ""),
        embedding_api_key=_read_key(rag_cfg, "embedding_api_key_env"),
        rerank_provider=str(rag_cfg.get("rerank_provider", "openai_compatible")),
        rerank_model=str(rag_cfg.get("rerank_model", "BAAI/bge-reranker-v2-m3")),
        rerank_base_url=str(rag_cfg.get("rerank_base_url") or ""),
        rerank_api_key=_read_key(rag_cfg, "rerank_api_key_env"),
        top_k_recall=int(rag_cfg.get("top_k_recall", 10)),
        top_k_final=int(rag_cfg.get("top_k_final", 3)),
        rrf_k=int(rag_cfg.get("rrf_k", 60)),
        rag_similarity_threshold=float(rag_cfg.get("similarity_threshold", 0.35)),
        cache_similarity_threshold=float(cache_cfg.get("similarity_threshold", 0.92)),
        cache_ttl_seconds=int(cache_cfg.get("ttl_seconds", 1800)),
        cache_ttl_jitter_ratio=float(cache_cfg.get("ttl_jitter_ratio", 0.2)),
    )
