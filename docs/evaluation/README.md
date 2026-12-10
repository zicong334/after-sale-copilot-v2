# 售后 Copilot 实验记录

## 历史端到端基线

V2 在 18 条政策、58 条自建回归用例上用 DeepSeek 生成、MiniMax 独立评分，检索使用本地 bge-small-zh-v1.5 和 bge-reranker-base。按回归集预期，44 道有目标条款的题均在前三个引用中命中至少一条。硬断言通过 53/58，综合通过 51/58。工作流 P50 为 9.02 秒，P95 为 12.98 秒；计时从调用工作流到返回，不含 HTTP 排队和离线裁判。[原始报告](v2-real.json)

五条综合失败样本获得裁判满分，失败项来自字面断言。另两条是 POLICY-007（裁判 70 分）和 JUDGE-015（裁判 0 分）。旧报告缺少生成全文，无法据此还原这两条失败的完整原因。V2 记录见提交 `2c5a725`；报告未内嵌运行 SHA。后续 `c5b8358` 扩展了同义断言，当前代码会保存回复和裁判理由。51/58 保留历史版本口径。

新评测导出 `retrieval_hit_at_k`、`hard_assert_pass_rate` 和 `combined_pass_rate`；保留旧字段兼容已有消费者。三者依次计算命中任一预期条款的有标签题比例、所有硬断言满足的用例比例、通过综合判定的用例比例。V2 报告中的 `hallucination_block_rate` 按硬断言通过比例解读。

## 新题检索对照

以现有 18 条政策为唯一资料，在运行前编写并标注 42 道合成咨询，包括 36 道域内题（其中 10 道需要两条政策）和 6 道域外题。沿用既有阈值 0.35 和候选深度 10。题目按政策生成，未经过第二位标注者复核，也不代表线上流量分布。[题目与标签](../../data/eval/retrieval_holdout.json) · [逐题命中及耗时](retrieval_holdout.json)

| 方案 | 域内任一条命中 @3 | 双条款全部命中 @3 | 域外返回条款 | 检索 P95 |
|---|---:|---:|---:|---:|
| BM25 | 35/36 | 6/10 | 6/6 | 0.58 ms |
| 稠密向量 | 34/36 | 8/10 | 6/6 | 74 ms |
| RRF 混合 | 35/36 | 7/10 | 6/6 | 57 ms |
| 混合 + 重排与阈值 | 27/36 | 8/10 | 0/6 | 2.95 s |
| 查询改写 + 混合 + 重排与阈值 | 29/36 | 8/10 | 0/6 | 3.52 s |

H07 问「快递盒瘪了，人还在驿站，要当场留什么凭据？」。原句精排后没有条款通过阈值，“快递盒”触发术语扩展后命中物流破损政策。H05 问能否寄到澳门，完整管线返回空；LP-03 只写了“港澳台”，这一题暴露出相关问题也会被拒检。在这批题上，精排与阈值改善域外过滤，代价是漏检。前三个基线均无拒检阈值；表格反映整套检索策略差异，无法单独归因于重排模型。域外返回条款也不等于最终回复答错。

### 缩小候选集的实验

在同一批 42 题上，仅将候选深度从 10 改为 5。完整管线的域内命中仍为 29/36，双条款完整命中 8/10，域外返回条款 0/6。本机检索 P95 从 3.52 秒降到 1.79 秒（单次观察约下降 49%）。这个参数同时影响两路初召回深度和送入重排的条数。运行按批次先后执行，共享机器负载可能影响幅度；该结果仅代表检索阶段。服务默认仍采用 10，以保留历史基线；深度 5 是这批题上值得进一步验证的低延迟配置。[深度 5 的逐例报告](retrieval_depth5.json)

## 业务模型调用与延迟

用 DeepSeek、真实本地 BGE 和固定的 12 道冒烟题跑当前工作流。12/12 满足硬断言，独立裁判在本轮不可用。这里仅导出工作流证据，排除模拟裁判评分。[调用与节点记录](business-smoke.json)

9 道政策或订单题各发起两次业务模型调用，另外 3 道拦截或转人工样本均未调用模型。共 18 次调用，服务端回报输入 5,441 token、输出 1,424 token。9 道模型题的节点耗时中位数分别为意图识别 1.34 秒、检索 2.79 秒、判责与生成 2.17 秒。全部 12 题工作流 P95 为 9.75 秒。样本和模型版本均与 V2 全量不同，不能用两个 P95 计算优化幅度。token 统计只覆盖业务模型，费用取决于实际账单。

## 离线高并发压测（撞库）

零外部 API、确定性 Mock 判责（均匀抖动 0.5~2.0s，固定种子）下的 50/50/30 并发实测：同单发起恰好 1 单落库、49 路去重拒绝、`database is locked` 0 次；并发审核压测暴露 SQLite 下读-检-写竞态窗口（修复前 3/30 穿窗），改条件原子 UPDATE 后复跑 1/30。[报告与逐请求数据](concurrency_load_report.md) · [原始工件](concurrency_load_report.json)。

## 复现

在仓库根目录启用虚拟环境并安装 requirements.txt。真实本地 BGE 另需 sentence-transformers 和两份模型权重。本次检索实验在 i5-13400 CPU 上使用 4 个 OpenMP 线程，串行逐题计时，排除建库与权重加载。延迟为单次本机观测。

```powershell
python -m pip install sentence-transformers
$env:OMP_NUM_THREADS='4'
python -m app.eval.retrieval_benchmark --output .tmp/retrieval-depth10.json
python -m app.eval.retrieval_benchmark --recall-depth 5 --output .tmp/retrieval-depth5.json
$env:APP_ENV='test'
python -m app.eval.runner --suite all --save-report .tmp/offline.json
python -X utf8 benchmarks/copilot_concurrency_load.py
```

业务模型冒烟可在 dev 环境配置 DEV_LLM_API_KEY 后运行 `python -m app.eval.runner --local-bge --suite smoke --save-report .tmp/business-smoke-full.json`。查看 runtime_profile 以确认组件实际模式。独立裁判缺席时只使用硬断言、时延与调用量。有可用的异源裁判后配置 dev 的 judge_llm，并用 `--suite all --strict-real` 跑全链路。
