# Copilot v2 只读 MCP 服务端使用说明

## 1. 为什么只暴露只读工具

售后核心写链路涉及订单行锁、活跃单唯一性约束、以及基于 `WHERE status NOT IN (...)` 的原子条件更新。
通过 MCP 仅暴露 `lookup_order`、`search_policy`、`check_rule` 三个只读工具，确保外部 Agent 客户端可以安全获取订单归属校验后的上下文、检索条款引用与规则预检结果，而绝不会绕过状态机直接篡改工单终态。

## 2. 客户端配置（stdio）

```json
{
  "mcpServers": {
    "after-sale-copilot-v2": {
      "command": "python",
      "args": ["-m", "app.mcp.server", "--seed-demo"],
      "env": {
        "APP_ENV": "test"
      }
    }
  }
}
```

## 3. 三条示例调用与预期返回

### ① `lookup_order`（带归属校验）

入参：`{"order_id": "ORD-DEMO-OK", "customer_id": "buyer-1"}`

预期输出：
```json
{
  "found": true,
  "authorized": true,
  "order": {
    "order_id": "ORD-DEMO-OK",
    "status": "DELIVERED",
    "carrier": "SF",
    "category": "普通服饰",
    "amount_cents": 19900
  }
}
```
若传入他人订单（如 `ORD-DEMO-OTHER` + `buyer-1`），返回 `{"found": false, "authorized": false, "error": "订单不存在或无权查看该订单"}`。

### ② `search_policy`（混合召回 + Rerank 引用）

入参：`{"query": "七天无理由退货 贴身衣物", "top_k": 2}`

预期输出：返回带 `clause_id`（`RP-xx` / `LP-xx`）、`title`、`content`、`score` 的条款列表。

### ③ `check_rule`（YAML 规则引擎预检）

入参：`{"order_status": "DELIVERED", "reason": "七天无理由", "days_since_delivery": 2, "amount_cents": 89900, "category": "普通服饰"}`

预期输出：`{"verdict": "NEED_HUMAN", "rule_id": "RULE-HIGH-VALUE", "input_blocked": false, ...}`。
