"""线上 Badcase 坏例回流隔离区工具（源自旧版 W12/R14 审计教训）。

安全与治理铁律：
1. 隔离区原则：回流样本一律写入 data/eval/drafts/（已加入 .gitignore），严禁直接篡改冻结评测集 eval_cases.json；
2. 隐私脱敏守卫：落盘前强制经 PIIMasker 清洗手机号、身份证号、真实订单号，彻底杜绝买家真实隐私泄露进评测草稿。
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from app.pii import PIIMasker
from app.rule_engine import AfterSaleRuleEngine
from app.settings import PROJECT_ROOT

DEFAULT_DRAFTS_DIR = PROJECT_ROOT / "data" / "eval" / "drafts"


def promote_badcase_to_draft(
    *,
    source_id: str,
    user_input: str,
    actual_intent: str,
    actual_verdict: str,
    actual_reply: str,
    expected_intent: str = "",
    expected_verdict: str = "",
    reviewer_note: str = "",
    drafts_dir: Path | None = None,
    rule_engine: AfterSaleRuleEngine | None = None,
) -> Path:
    """将线上点踩 / 人工推翻 / 评测失败样本脱敏后沉淀到隔离草稿区，供周度人工评审并入回归集。"""
    masker = PIIMasker(rule_engine=rule_engine)
    target_dir = drafts_dir or DEFAULT_DRAFTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_source = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in str(source_id or "case"))
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = target_dir / f"draft_{safe_source}_{timestamp}.json"

    payload: dict[str, Any] = {
        "draft_id": f"DRAFT-{safe_source}",
        "status": "PENDING_HUMAN_CURATION",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pii_masked": False,
        "user_input": masker.mask(user_input),
        "observed": {
            "intent": actual_intent,
            "verdict": actual_verdict,
            "reply": masker.mask(actual_reply),
        },
        "suggested_expected": {
            "intent": expected_intent or actual_intent,
            "verdict": expected_verdict or actual_verdict,
        },
        "reviewer_note": masker.mask(reviewer_note),
    }
    payload["pii_masked"] = masker.has_pii()
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
