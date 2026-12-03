"""数据库连接与审计过期清理（PostgreSQL 16 标准配置）。"""
from __future__ import annotations

import datetime as dt

from sqlalchemy import create_engine, delete
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.models import AuditLog, Base, utc_now
from app.settings import AppSettings


def build_engine(settings: AppSettings) -> Engine:
    url = settings.database_url
    if url.startswith("sqlite"):
        if ":memory:" in url:
            return create_engine(
                url,
                connect_args={"check_same_thread": False},
                poolclass=StaticPool,
                future=True,
            )
        return create_engine(
            url,
            connect_args={"check_same_thread": False},
            future=True,
        )
    return create_engine(
        url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_pre_ping=True,
        future=True,
    )


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    Base.metadata.create_all(bind=engine)


def purge_expired_audit_logs(session: Session, now: dt.datetime | None = None) -> int:
    """按 expires_at 清理已过期审计日志，防止全文日志无限增长。"""
    cutoff = now or utc_now()
    result = session.execute(delete(AuditLog).where(AuditLog.expires_at < cutoff))
    session.commit()
    return int(result.rowcount or 0)
