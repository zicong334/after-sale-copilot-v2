"""售后 Copilot 离线高并发撞库压测（零外部 LLM API 依赖）。

场景（确定性种子，可复现）：
- wave_a: 50 并发对同一已签收订单发起售后 —— 验证"短事务占位 + 活跃单部分唯一索引"零双花；
- wave_b: 50 并发对同一运输中订单发起（在途拦截路径，不经 LLM）—— 纯占位提交撞库；
- wave_c: 30 并发审核同一 PENDING_REVIEW 工单（批准/驳回混合砸入）—— 观察终态唯一性与复核窗口。

判责 LLM 用确定性 Mock 模拟真实抖动（uniform 0.5~2.0s，seed 固定）。
所有数字来自本机实测并落盘 docs/evaluation/concurrency_load_report.json，禁止手改。

用法：APP_ENV=test python -X utf8 benchmarks/copilot_concurrency_load.py
退出码 0 = 双花违例 0 且终态唯一；1 = 不变量被破坏（如实报告）。
"""
from __future__ import annotations

import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("APP_ENV", "test")

from sqlalchemy import select  # noqa: E402

from app.db import build_engine, build_session_factory, init_db  # noqa: E402
from app.models import AfterSaleTicket, Order  # noqa: E402
from app.order_flow import initiate_after_sale, review_after_sale  # noqa: E402
from app.rule_engine import AfterSaleRuleEngine  # noqa: E402

N_STAMPEDE = 50
N_REVIEW = 30
JITTER_SEED = 20261210
DB_PATH = ROOT / ".tmp" / "load_bench.db"
REPORT_PATH = ROOT / "docs" / "evaluation" / "concurrency_load_report.json"
ACTIVE_STATUSES = ("PENDING", "INTERCEPTING", "PENDING_REVIEW", "ESCALATED")


def _git_rev() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=5
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q / 100 * (len(ordered) - 1))))
    return round(ordered[idx], 2)


def make_mock_judge(rng: random.Random) -> Callable[[Order, str, str], dict[str, Any]]:
    """确定性 Mock 判责：模拟真实 LLM 500ms~2s 抖动，永远判 ELIGIBLE。"""

    def _judge(order: Order, reason: str, user_message: str) -> dict[str, Any]:
        time.sleep(rng.uniform(0.5, 2.0))
        return {
            "verdict": "ELIGIBLE",
            "reply": "符合七天无理由之外的质量退换条件，已提交人工审核。",
            "evidence_summary": "mock",
            "agent_suggestion": "建议批准退款。",
            "citations": [{"title": "mock-policy", "snippet": "mock"}],
        }

    return _judge


@dataclass
class AttemptResult:
    thread: int
    latency_s: float
    outcome: str  # accepted | rejected_duplicate | error
    error_class: str = ""
    error_msg: str = ""


@dataclass
class WaveReport:
    name: str
    concurrency: int
    accepted: int = 0
    rejected_duplicate: int = 0
    errors: list[AttemptResult] = field(default_factory=list)
    latency_all_ms: dict[str, float] = field(default_factory=dict)
    wall_s: float = 0.0
    active_tickets_after: int = -1
    invariant_ok: bool = False
    notes: list[str] = field(default_factory=list)


def seed_orders(session_factory) -> dict[str, str]:
    now = datetime.now(timezone.utc)
    ids = {
        "delivered": "LOAD-DEL-001",
        "shipped": "LOAD-SHIP-001",
        "review": "LOAD-REV-001",
    }
    with session_factory() as s:
        s.add_all(
            [
                Order(
                    order_id=ids["delivered"], customer_id="load-buyer", status="DELIVERED",
                    carrier="JD", category="普通服饰", amount_cents=9900,
                    created_at=now - timedelta(days=5), delivered_at=now - timedelta(days=2),
                ),
                Order(
                    order_id=ids["shipped"], customer_id="load-buyer", status="SHIPPED",
                    carrier="JD", category="普通服饰", amount_cents=9900,
                    created_at=now - timedelta(days=1), delivered_at=None,
                ),
                Order(
                    order_id=ids["review"], customer_id="load-buyer", status="DELIVERED",
                    carrier="JD", category="普通服饰", amount_cents=9900,
                    created_at=now - timedelta(days=5), delivered_at=now - timedelta(days=2),
                ),
            ]
        )
        s.commit()
    return ids


def run_stampede_wave(
    *, name: str, session_factory, rule_engine, judge: Callable, order_id: str, n: int
) -> WaveReport:
    results: list[AttemptResult] = []
    lock = threading.Lock()

    def one(i: int) -> None:
        t0 = time.perf_counter()
        outcome, err_cls, err_msg = "accepted", "", ""
        try:
            with session_factory() as s:
                initiate_after_sale(
                    s,
                    order_id=order_id,
                    customer_id="load-buyer",
                    reason="质量退换",
                    user_message="收到商品有质量问题，要求退款。",
                    rule_engine=rule_engine,
                    ai_judge_fn=judge,
                )
        except ValueError as exc:
            msg = str(exc)
            if "请勿重复提交" in msg or "已存在" in msg:
                outcome = "rejected_duplicate"
            else:
                outcome, err_cls = "error", "ValueError"
            err_msg = msg[:200]
        except Exception as exc:  # OperationalError(locked) 等按实测记录
            outcome, err_cls, err_msg = "error", type(exc).__name__, str(exc)[:200]
        lat = (time.perf_counter() - t0) * 1000
        with lock:
            results.append(AttemptResult(i, round(lat, 2), outcome, err_cls, err_msg))

    wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as pool:
        list(pool.map(one, range(n)))
    wall = time.perf_counter() - wall0

    with session_factory() as s:
        active = s.execute(
            select(AfterSaleTicket)
            .where(AfterSaleTicket.order_id == order_id)
            .where(AfterSaleTicket.status.in_(ACTIVE_STATUSES))
        ).scalars().all()

    all_lat = [r.latency_s for r in results]
    rep = WaveReport(
        name=name,
        concurrency=n,
        accepted=sum(1 for r in results if r.outcome == "accepted"),
        rejected_duplicate=sum(1 for r in results if r.outcome == "rejected_duplicate"),
        errors=[asdict(r) for r in results if r.outcome == "error"],
        latency_all_ms={
            "p50": _percentile(all_lat, 50),
            "p95": _percentile(all_lat, 95),
            "p99": _percentile(all_lat, 99),
            "max": round(max(all_lat), 2) if all_lat else 0.0,
        },
        wall_s=round(wall, 3),
        active_tickets_after=len(active),
    )
    rep.invariant_ok = rep.active_tickets_after == 1
    return rep


def run_review_wave(*, session_factory, ticket_id: str, n: int) -> WaveReport:
    results: list[AttemptResult] = []
    lock = threading.Lock()

    def one(i: int) -> None:
        t0 = time.perf_counter()
        outcome, err_cls, err_msg = "accepted", "", ""
        try:
            with session_factory() as s:
                review_after_sale(
                    s,
                    ticket_id=ticket_id,
                    reviewer_id=f"agent-{i}",
                    approve=(i % 2 == 0),
                    note=f"load reviewer {i}",
                )
        except ValueError as exc:
            if "终态" in str(exc) or "先行审核" in str(exc):
                outcome = "rejected_duplicate"
            else:
                outcome, err_cls = "error", "ValueError"
            err_msg = str(exc)[:200]
        except Exception as exc:
            outcome, err_cls, err_msg = "error", type(exc).__name__, str(exc)[:200]
        lat = (time.perf_counter() - t0) * 1000
        with lock:
            results.append(AttemptResult(i, round(lat, 2), outcome, err_cls, err_msg))

    wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as pool:
        list(pool.map(one, range(n)))
    wall = time.perf_counter() - wall0

    with session_factory() as s:
        ticket = s.execute(
            select(AfterSaleTicket).where(AfterSaleTicket.ticket_id == ticket_id)
        ).scalar_one()
        final_status = ticket.status
        final_reviewer = ticket.reviewer_id

    accepted = sum(1 for r in results if r.outcome == "accepted")
    all_lat = [r.latency_s for r in results]
    rep = WaveReport(
        name="wave_c_review_race",
        concurrency=n,
        accepted=accepted,
        rejected_duplicate=sum(1 for r in results if r.outcome == "rejected_duplicate"),
        errors=[asdict(r) for r in results if r.outcome == "error"],
        latency_all_ms={
            "p50": _percentile(all_lat, 50),
            "p95": _percentile(all_lat, 95),
            "p99": _percentile(all_lat, 99),
            "max": round(max(all_lat), 2) if all_lat else 0.0,
        },
        wall_s=round(wall, 3),
        active_tickets_after=0 if final_status in ("APPROVED", "REJECTED", "CANCELLED", "REJECTED_BY_POLICY") else 1,
    )
    rep.notes.append(f"final_status={final_status} final_reviewer={final_reviewer}")
    # 单写者覆盖即复核窗口实测：>1 个线程成功进入终态写说明 SQLite 下 with_for_update 未生效串行
    rep.notes.append(f"review_accept_writers={accepted}")
    rep.invariant_ok = final_status in ("APPROVED", "REJECTED")
    return rep


def main() -> int:
    if DB_PATH.exists():
        DB_PATH.unlink()
    from app.settings import load_settings

    settings = load_settings()
    # 压测固定用文件库（非 :memory:），贴近默认演示形态并暴露真实锁行为
    os.environ["DATABASE_URL"] = f"sqlite:///{DB_PATH}"
    settings = load_settings()
    engine = build_engine(settings)
    init_db(engine)
    session_factory = build_session_factory(engine)
    rule_engine = AfterSaleRuleEngine()
    ids = seed_orders(session_factory)

    rng = random.Random(JITTER_SEED)
    judge = make_mock_judge(rng)
    report: dict[str, Any] = {
        "project": "After-Sale Copilot v2",
        "git_sha": _git_rev(),
        "python": sys.version.split()[0],
        "database": "sqlite-file",
        "llm": "deterministic-mock-uniform(0.5,2.0)-seed-" + str(JITTER_SEED),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "waves": [],
    }

    t0 = time.perf_counter()
    wa = run_stampede_wave(
        name="wave_a_delivered_stampede", session_factory=session_factory,
        rule_engine=rule_engine, judge=judge, order_id=ids["delivered"], n=N_STAMPEDE,
    )
    report["waves"].append(asdict(wa))

    wb = run_stampede_wave(
        name="wave_b_shipped_stampede", session_factory=session_factory,
        rule_engine=rule_engine, judge=judge, order_id=ids["shipped"], n=N_STAMPEDE,
    )
    report["waves"].append(asdict(wb))

    # 为 wave_c 单独制造一个待审核工单（单次发起，避开撞库）
    with session_factory() as s:
        solo = initiate_after_sale(
            s,
            order_id=ids["review"],
            customer_id="load-buyer",
            reason="质量退换",
            user_message="收到商品有质量问题，要求退款。",
            rule_engine=rule_engine,
            ai_judge_fn=make_mock_judge(random.Random(JITTER_SEED + 1)),
        )
    wc = run_review_wave(session_factory=session_factory, ticket_id=solo.ticket_id, n=N_REVIEW)
    report["waves"].append(asdict(wc))

    double_spend = sum(1 for w in report["waves"] if w["active_tickets_after"] != 1 and w["name"] != "wave_c_review_race")
    err_counts: dict[str, int] = {}
    for w in report["waves"]:
        for e in w["errors"]:
            err_counts[e["error_class"]] = err_counts.get(e["error_class"], 0) + 1
    report["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report["total_wall_s"] = round(time.perf_counter() - t0, 3)
    report["summary"] = {
        "double_spend_violations": double_spend,
        "ticket_invariants_ok": all(w["invariant_ok"] for w in report["waves"]),
        "error_classes": err_counts,
        "review_accept_writers": next(
            (w["notes"] for w in report["waves"] if w["name"] == "wave_c_review_race"), []
        )[-1],
    }
    report["passed"] = (
        double_spend == 0
        and all(w["invariant_ok"] for w in report["waves"])
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "summary": report["summary"]}, ensure_ascii=True, indent=2))
    print(f"report -> {REPORT_PATH.relative_to(ROOT)}")
    engine.dispose()
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
