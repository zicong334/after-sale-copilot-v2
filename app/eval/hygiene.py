"""公开仓库卫生门禁（python -m app.eval.hygiene）。

对 git 索引内的全部文本文件做正则扫描，违规即退出码 1：
- 盘符形式的本机绝对路径；
- 声明为不入库的本地文件出现在追踪树中；
- 内部编排/个人用途字样。

注意：本文件自身也在扫描范围内，因此违禁字符串一律由片段拼接构造，
文档与规则名也不得出现被拦字面量；
领域业务词（如审计日志 AuditLog、客服规则话术）属于产品语义，不在禁词之列。
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 追踪树中禁止出现的路径（仅本机保留，见 .gitignore）
FORBIDDEN_PATHS = (
    "progress.md",
    "docs/evaluation/live-demo.md",
)

# 内容禁词：以片段拼接，避免本文件自匹配
FORBIDDEN_WORDS = (
    ("flagged_term_en", re.compile("inter" + "view", re.IGNORECASE)),
    ("flagged_term_zh", re.compile("面" + "试")),
    ("orchestrator_name", re.compile("T" + "3" + r"\s*[Cc]ode|[Tt]" + "3" + "code")),
    ("internal_ref", re.compile("refs/" + "t3|refs/" + "codex")),
    ("personal_folder", re.compile("大文件" + "迁移")),
    ("progress_ledger_wording", re.compile("进展" + "台账")),
)

# 单字母盘符 + 冒号 + 斜杠；前置负断言排除 https://、file:// 等 URI scheme
DRIVE_PATH_RE = re.compile(r"(?<![A-Za-z0-9:/\\])[A-Za-z]:[\\/]")

MAX_SNIPPET = 80


def tracked_files() -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=True,
    )
    return sorted(p.decode("utf-8", "replace") for p in proc.stdout.split(b"\x00") if p)


def scan(rel_paths: list[str]) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    tracked = set(rel_paths)
    for forbidden in FORBIDDEN_PATHS:
        if forbidden in tracked:
            violations.append(
                {"rule": "forbidden_path", "path": forbidden, "line": None, "snippet": ""}
            )
    rules = [(name, rx) for name, rx in FORBIDDEN_WORDS] + [("drive_path", DRIVE_PATH_RE)]
    for rel in rel_paths:
        if rel in FORBIDDEN_PATHS:
            continue
        abs_path = PROJECT_ROOT / rel
        try:
            data = abs_path.read_bytes()
        except OSError as exc:
            violations.append(
                {"rule": "unreadable", "path": rel, "line": None, "snippet": type(exc).__name__}
            )
            continue
        if b"\x00" in data:
            continue  # 二进制（图片等）不做文本扫描
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue  # 非 UTF-8 文本不猜测内容
        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule_name, rx in rules:
                m = rx.search(line)
                if m:
                    violations.append(
                        {
                            "rule": rule_name,
                            "path": rel,
                            "line": lineno,
                            "snippet": line.strip()[:MAX_SNIPPET],
                        }
                    )
    return violations


def main() -> int:
    files = tracked_files()
    violations = scan(files)
    summary = {
        "scanned_files": len(files),
        "violations": violations,
    }
    for v in violations:
        where = f"{v['path']}" + (f":{v['line']}" if v["line"] else "")
        print(f"[HYGIENE] {v['rule']} @ {where}: {v['snippet']}")
    print(f"hygiene: scanned={len(files)} violations={len(violations)}")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
