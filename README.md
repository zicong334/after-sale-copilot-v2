# 电商售后 Copilot

买家问「不是质量问题，只是不喜欢颜色，签收第九天还能退吗？」系统先区分质量退换与七天无理由，再读取订单签收时间，由规则判断资格。买家看到解释和政策引用，坐席看到判责依据并决定是否批准退款。

## 30 秒验证表（能力 ↔ 证据文件 ↔ 复算命令）

**LangGraph 1.2.25 五节点 StateGraph · BM25/dense/RRF + bge-reranker-base · Redis 语义缓存 · 只读 MCP 服务端 · 真 PG16/Redis7 CI**

| 能力 | 证据文件 | 一条命令复算 |
|---|---|---|
| LangGraph 五节点 StateGraph + PostgresSaver | `requirements.txt`、`app/agent/workflow.py`、`app/agent/nodes/` | `python -c "import langgraph; print(langgraph.__version__)"` |
| 混合召回 + 交叉编码器精排（含五变体消融） | `app/rag/hybrid_retriever.py`、`app/rag/reranker.py`、`app/eval/retrieval_benchmark.py` | `python -m app.eval.retrieval_benchmark` |
| 只读 MCP 服务端（3 工具 + 只读负控 + 租户隔离） | `app/mcp/server.py`、`tests/test_mcp_server.py`、`docs/mcp_demo.md` | `python -m pytest tests/test_mcp_server.py -v` |
| Redis 语义缓存（hash 索引 + TTL + 隐私准入） | `app/rag/semantic_cache.py`、`app/main.py` | `python -m pytest tests -k cache -v` |
| 3 job CI（含真 PG16+pgvector / Redis7 / Alembic 双向迁移） | `.github/workflows/ci.yml` | `python -m app.eval.hygiene` |
| 40 单测 + 12 冒烟 + 58 题离线回归 | `tests/`、`app/eval/` | `python -m pytest tests -q` / `python -m app.eval.runner --suite smoke` |

> **边界与声明**：本地演示使用 seed 订单与测试桩模型，**无生产流量**；完整零密钥复算路径见 [REPRODUCE.md](REPRODUCE.md)。

| 订单阶段 | 系统如何处理 |
|---|---|
| 待发货 / 运输中 | 按订单状态处理发货拦截或物流拦件，交由坐席审核 |
| 已签收协商 | LangGraph 路由意图 → 检索政策 → 生成判责建议 → 复核 → 组装双端回复 |
| 高风险请求 | 拦截或升级人工，跳过政策检索 |

**项目证据**　历史真实模型评测共 58 题，综合通过 51 题，工作流 P95 为 12.98 秒。另用 42 道新题检验检索组件，发现固定阈值会漏掉口语化的正常咨询。[实验与逐例报告](docs/evaluation/README.md) · [业务流程图](docs/售后Copilot_核心业务主流程图_高清版.png) · [集成测试记录](https://github.com/zicong334/after-sale-copilot-v2/actions/runs/47292201360)

> 口径说明：51/58 保留历史版本口径（对应提交 2c5a725，报告未内嵌运行 SHA；后续提交扩展了同义断言），详见[实验说明](docs/evaluation/README.md)。

## 本地体验

从仓库根目录运行。Windows 下使用 Python 3.13 和 PowerShell。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\serve.bat
```

打开 [买家入口](http://127.0.0.1:8000/) 和 [坐席工作台](http://127.0.0.1:8000/agent.html)。默认演示使用 SQLite、测试模型和本地缓存，无需密钥。可先在买家端选择已签收订单提交申请，再到坐席端审核。Linux/macOS 激活虚拟环境并安装依赖后运行 `bash serve.sh`。

一键验收：Windows 运行 `.\acceptance.bat`，Linux/macOS 运行 `bash acceptance.sh`，两者均使用项目虚拟环境。加上 `--real-rag --depth5` 可复跑两档本地 BGE 检索基准。

## 设计取舍

- **退款权限。** 规则判断时效、金额和品类，模型处理自然语言意图与政策解释。坐席保留最终审核权。[工作流与节点](app/agent/)
- **模型调用期间的并发。** 短事务先占位，活跃工单唯一索引限制重复建单；事务外等待模型，回写时重新检查工单状态，处理买家已取消的情况。[状态流转](app/order_flow.py)
- **小知识库检索。** 18 条政策按条款切分，数据库保存向量 JSON，进程内 NumPy 完成向量打分，与 BM25 通过 RRF 融合，再交给交叉编码器精排。知识库更新通过快照替换。[检索实现](app/rag/hybrid_retriever.py)
- **降级与审计。** 业务模型调用支持主备切换和熔断；买家和坐席权限分开，出网请求与审计文本经过脱敏。[模型网关](app/llm/router.py) · [脱敏实现](app/pii.py)
- **运行验证。** GitHub Actions 在真实 PostgreSQL 16 与 Redis 7 上运行迁移和 API/缓存测试，另设离线回归任务。[CI 配置](.github/workflows/ci.yml)

## 业务接口
| 接口 | 权限 | 职责 |
|---|---|---|
| `POST /api/v2/after-sales/initiate` | `buyer`（本人） | 买家发起售后（自动按待发货/运输中/已签收分流；仅已签收进入 AI 判责） |
| `POST /api/v2/after-sales/consult` | `buyer`（本人） | 政策问答 / 带订单智能协商（Redis 语义缓存 + LangGraph 5 节点） |
| `POST /api/v2/after-sales/{ticket_id}/cancel` | `buyer`（本人） | 买家主动取消售后（终止流程、撤销拦截、状态回滚） |
| `POST /api/v2/after-sales/{ticket_id}/review` | `agent`（仅坐席） | 人工坐席最终审核（批准/驳回退款，赔付必经人工） |
| `POST /api/v2/kb/reload` | `agent`（仅坐席） | 政策知识库热加载与 BGE 向量索引重建 |
| `GET /health` & `GET /metrics` | 公开/内网 | 健康检查与 Prometheus 指标暴露 |


## 本地验证

```powershell
$env:APP_ENV='test'
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m app.eval.runner --suite all --save-report .tmp/offline.json
```

真实模型、留出题检索消融、指标分母与计时范围见[实验说明](docs/evaluation/README.md)。
