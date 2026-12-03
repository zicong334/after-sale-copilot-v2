# 售后 Copilot 进阶精简版（after-sale-copilot-v2）

面向电商售后场景的企业级大模型应用后端与演示系统：**清晰的核心售后状态流转 + 仅在“已签收协商判责”环节介入的大模型工作流（BGE 混合 RAG + YAML 规则引擎 + 模块化 LangGraph 5 节点 + 反幻觉异源 LLM-as-a-Judge 评测 + 轻量 RBAC/PII/熔断护栏 + 双页演示前端）**。

> 项目阶段进展与可复算测试/评测台账见 **[progress.md](./progress.md)**。

## 1. 核心架构与设计原则

本项目聚焦电商售后核心链路，严格区分**确定性规则底线**与**大模型语义理解/证据解释**：
- **统一企业级底座**：业务数据与向量存储统一使用 **PostgreSQL 16 + pgvector**（配 Alembic 双向迁移），缓存使用 **Redis 7**。
- **标准大模型 RAG**：**BGE Embedding**（`BAAI/bge-m3` / OpenAI 兼容接口）+ **BM25** 混合召回 + **RRF 融合** + **BGE Reranker** 精排，搭配口语同义 Query 改写与域外单字噪声过滤。
- **规则定底线 + 模块化工作流**：LangGraph 拆分为 `app/agent/nodes/` 下 5 个独立可单步 Debug 的非闭包节点——非结构化口语理解、否定语境消歧与多条款证据解释由大模型驱动；时效、高客单价与特殊品类的资格底线由声明式 **YAML 规则引擎**（`config/rules.yaml`）确定性兜底，`VerifyNode` 执行全结论一致性与合规复核。
- **异源反幻觉评测闭环**：`app/eval/judge.py` 强制同族模型异源校验 + 参考条款原文锚定（Reference-Based）+ 4 维 Rubric 确定性权重算分 + 灰区/冲突双裁与人工复核标记；`data/eval/eval_cases.json` 采用测试金字塔分层（12 条 CI 冒烟 + 46 条边界回归，共 58 条），配套 `judge_calibration.json` 支持 Cohen's Kappa 人工校准；北极星指标涵盖意图准确率、诉求槽位准确率、4×4 意图混淆矩阵、高危召回率（`blocked_recall` / `handoff_recall`）、条款 Recall@K、判责准确率、幻觉拦截率与 P95 延迟。
- **生产级安全与稳定性护栏**：`app/pii.py`（出网与审计落库前脱敏、展示前还原、防同形占位符撞号与全角括号容错）、`app/security.py`（HS256 JWT + buyer/agent RBAC 角色与租户隔离、uat/prod 密钥 Fail-Fast）、`app/llm/router.py`（线程安全三档热备 + 单探针半开指数退避熔断器，降级安全回退规则话术）、`app/eval/badcases.py`（脱敏回流至隔离草稿区）。
- **四环境配置隔离**：通过 `config/application.yml` + `application-{dev,test,uat,prod}.yml` 严格隔离四套环境的数据库、Redis、主备业务模型与主/仲裁裁判模型密钥。

## 2. 目录结构

```text
after-sale-copilot-v2/
├── progress.md                # 项目（每阶段改动 / 测试数 / 评测基线 / 遗留）
├── README.md
├── Dockerfile                 # 多阶段构建 + 非 root + 健康检查（自带政策语料与前端）
├── docker-compose.yml         # PostgreSQL 16 (pgvector) + Redis 7 + App + Prometheus + Alertmanager
├── alembic.ini & alembic/     # 核心 5 表双向数据库迁移
├── serve.bat / serve.sh       # 一键迁移 + 演示订单 seed + 启动服务（含前端演示页）
├── run_eval.bat / run_eval.sh # 一键分层离线/在线评测
├── .github/workflows/ci.yml   # GitHub Actions CI（lint / pytest / eval / PG+Redis 真库测试）
├── config/                    # 多环境配置隔离 (dev/test/uat/prod) + rules.yaml 规则引擎
├── data/
│   ├── policies/              # 退换货与物流政策条款（18 条）
│   └── eval/                  # 58 条分层评测集 + 12 条人工对齐校准样集 + drafts/ 隔离区
├── frontend/                  # 零构建双页演示前端（index.html 买家端 + agent.html 坐席审核台）
├── app/
│   ├── settings.py            # 多环境配置加载器
│   ├── db.py                  # PostgreSQL / SQLAlchemy 2.0 会话与审计 TTL 清理
│   ├── models.py              # 核心 5 表（Order / AfterSaleTicket / PolicyChunk / AuditLog / EvalRun）
│   ├── seed.py                # 幂等演示订单初始化（覆盖待发货/运输中/已签收/高客单/贴身衣物）
│   ├── security.py            # HS256 JWT + buyer/agent RBAC 角色隔离
│   ├── pii.py                 # 单一事实源 PII 脱敏器与 MaskingChatLLM
│   ├── order_flow.py          # 订单售后主状态机（待发货拦截/运输中拦件/已签收判责/中途取消/人工审核）
│   ├── rule_engine.py         # YAML 声明式规则引擎
│   ├── rag/                   # BGE Embedding / BGE Reranker / HybridRetriever / Redis 语义缓存
│   ├── llm/                   # OpenAI 兼容客户端 + 主备热备指数退避熔断网关
│   ├── agent/
│   │   ├── state.py           # 强类型图状态
│   │   ├── workflow.py        # LangGraph 5 节点工作流装配
│   │   └── nodes/             # 5 个独立非闭包节点（intent / retrieve / judge / verify / respond）
│   ├── eval/                  # 北极星指标 + 异源反幻觉裁判 + 评测运行器 + 坏例脱敏回流
│   └── main.py                # 核心业务接口 + 演示前端静态托管
├── deploy/                    # Prometheus + Alertmanager + 容器启动脚本
├── docs/                      # 项目指导记录、核心主流程图、工具白话详解、Word/PDF 归档
└── tests/                     # 单元、安全、容灾、迁移与端到端测试
```

## 3. 快速运行

### 3.1 本地一键演示（含买家端 + 坐席工作台，零外部费用）
```bash
# Windows
serve.bat

# Linux / macOS
./serve.sh
```
启动后访问：
- 买家售后入口：`http://127.0.0.1:8000/`
- 坐席审核工作台：`http://127.0.0.1:8000/agent.html`

### 3.2 启动企业级依赖（PostgreSQL 16 + pgvector + Redis 7 + Prometheus + Alertmanager）
```bash
docker compose up -d postgres redis prometheus alertmanager
APP_ENV=dev alembic upgrade head
APP_ENV=dev python -m app.seed
APP_ENV=dev uvicorn app.main:create_app --factory --reload --port 8000
```

### 3.3 核心业务接口一览
| 接口 | 权限 | 职责 |
|---|---|---|
| `POST /api/v2/after-sales/initiate` | `buyer`（本人） | 买家发起售后（自动按待发货/运输中/已签收分流；仅已签收进入 AI 判责） |
| `POST /api/v2/after-sales/consult` | `buyer`（本人） | 政策问答 / 带订单智能协商（Redis 语义缓存 + LangGraph 5 节点） |
| `POST /api/v2/after-sales/{ticket_id}/cancel` | `buyer`（本人） | 买家主动取消售后（终止流程、撤销拦截、状态回滚） |
| `POST /api/v2/after-sales/{ticket_id}/review` | `agent`（仅坐席） | 人工坐席最终审核（批准/驳回退款，赔付必经人工） |
| `POST /api/v2/kb/reload` | `agent`（仅坐席） | 政策知识库热加载与 BGE 向量索引重建 |
| `GET /health` & `GET /metrics` | 公开/内网 | 健康检查与 Prometheus 指标暴露 |

### 3.4 运行测试与分层离线评测
```bash
# 单元测试、安全护栏、双向迁移与端到端测试（使用 test 环境，零外部费用）
APP_ENV=test pytest tests -v

# 一键冒烟评测（12 条 CI 基线）
run_eval.bat --suite smoke

# 一键全量回归评测（58 条，输出混淆矩阵、槽位准确率、高危召回率与 Rubric 分项）
run_eval.bat --suite all

# 按类别筛选并导出评测报告 JSON
run_eval.bat --category order_judge --save-report .tmp/eval_report.json
```
