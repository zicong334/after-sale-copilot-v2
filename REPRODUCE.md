# 售后 Copilot v2 零 API Key 一键复算手册

> 在测试环境（`APP_ENV=test`）下，全部单元测试、MCP 只读服务端校验与 12/58 题评测套件均不依赖外部 LLM API Key。

```powershell
$env:APP_ENV = "test"

# 1) 仓库卫生门禁
python -m app.eval.hygiene

# 2) 全量单元测试（含 MCP 只读服务端与租户隔离测试）
python -m pytest tests -v

# 3) 离线评测门（12 题 smoke + 58 题全量回归）
python -m app.eval.runner --suite smoke
python -m app.eval.runner --suite all --save-report .tmp/offline.json

# 4) 只读 MCP 服务端本地启动（stdio）
python -m app.mcp.server --seed-demo
```
