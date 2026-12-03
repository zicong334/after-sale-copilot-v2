# syntax=docker/dockerfile:1.7
# 售后 Copilot v2 后端多阶段构建镜像（非 root 运行 + 自带政策语料与前端静态页 + 健康检查）
ARG PYTHON_VERSION=3.13

FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
COPY requirements.txt ./
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r requirements.txt


FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    APP_ENV=prod

RUN groupadd --gid 10001 copilot \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin copilot

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=copilot:copilot app ./app
COPY --chown=copilot:copilot config ./config
COPY --chown=copilot:copilot data/policies ./data/policies
COPY --chown=copilot:copilot frontend ./frontend
COPY --chown=copilot:copilot alembic.ini ./alembic.ini
COPY --chown=copilot:copilot alembic ./alembic
COPY --chown=copilot:copilot deploy/entrypoint.sh /app/entrypoint.sh

RUN mkdir -p /app/.tmp \
    && chown -R copilot:copilot /app/.tmp \
    && chmod 0755 /app/entrypoint.sh

USER copilot

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"]

ENTRYPOINT ["/app/entrypoint.sh"]
