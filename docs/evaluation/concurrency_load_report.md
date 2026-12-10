# 离线高并发撞库压测报告

零外部 LLM API 依赖。压测脚本 [`benchmarks/copilot_concurrency_load.py`](../../benchmarks/copilot_concurrency_load.py)，
判责用确定性 Mock（seed 20261210，均匀抖动 0.5~2.0s），数据库为 SQLite 文件库（本机演示形态）。
复跑：`APP_ENV=test python -X utf8 benchmarks/copilot_concurrency_load.py`，
原始数据落盘 [`concurrency_load_report.json`](concurrency_load_report.json)（含 git_sha 绑定）。

## 结果汇总（本机实测，50/50/30 并发）

| 波次 | 并发 | 接受 | 去重拒绝 | 错误 | 落库活跃单 | p50/p95/p99 (ms) | 墙钟 |
|---|---:|---:|---:|---:|---:|---|---:|
| wave_a 同单已签收发起 | 50 | **1** | 49 | 0 | **1** | 141.5 / 168.7 / 2024.7 | 2.03 s |
| wave_b 同单运输中发起（拦截路径） | 50 | **1** | 49 | 0 | **1** | 122.4 / 132.4 / 132.9 | 0.17 s |
| wave_c 同工单并发审核（批准/驳回混砸） | 30 | **1** | 29 | 0 | 0（终态唯一） | 88.5 / 343.2 / 492.5 | 0.52 s |

`IntegrityError` 0 次、`database is locked` 0 次；wave_a 的 p99≈2s 即唯一胜出者等待模型抖动上限，失败路径毫秒级返回。

## 发现与处置（按实测原样记录）

1. **占位撞库成立**：短事务占位 + 活跃单部分唯一索引在 50 并发下恰好 1 单落库，49 路全部被去重拒绝，零双花。
2. **审核竞态窗口（已修复）**：修复前同一 wave_c 实测 **3/30 线程**穿过"读-检-写"终态检查完成终态写入——
   SQLAlchemy 的 SQLite 方言忽略 `FOR UPDATE`，行锁防线在 SQLite 下不成立（终态仍唯一，但 reviewer 为最后写者覆盖）。
   修复：`review_after_sale` 改为带终态守卫的条件原子 `UPDATE`，以受影响行数裁决胜负；复跑实测 **1/30**。
   PostgreSQL 下同一写法由行锁 + 写前重评估兜底（pg-redis-runtime CI 作业覆盖审核路径，
   但本压测未在 PG 上复跑，PG 侧数字为推断而非实测，如实声明）。
3. **同源后续项**：`cancel_after_sale` 仍为读-检-写模式，买家取消与坐席审核之间存在同类窗口，列为已知后续，未在本轮改动。
4. 报告中 `git_sha` 为脚本运行时的 HEAD；本份数据产生于修复所在提交的工作树。所有数字取自脚本终端原始输出与 JSON 工件，无估算。
