#!/usr/bin/env sh
set -eu

# 1. 自动执行 Alembic 数据库迁移（确保 5 张核心表处于最新结构）
python -m alembic upgrade head

# 2. 仅在非生产环境初始化幂等演示订单
if [ "${APP_ENV:-dev}" != "prod" ]; then
  python -m app.seed
fi

# 3. 启动 FastAPI 服务（60s 优雅停机超时，确保慢推理请求完整排空）
exec uvicorn app.main:create_app --factory \
  --host 0.0.0.0 \
  --port "${PORT:-8000}" \
  --timeout-graceful-shutdown "${GRACEFUL_SHUTDOWN_SECONDS:-60}"
