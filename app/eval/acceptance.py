"""One-command acceptance checks for local runs and CI.

Run with ``python -m app.eval.acceptance``. The default path is offline and
does not download models or call an external LLM. Local BGE retrieval is
explicitly opt-in with ``--real-rag``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

from app.settings import PROJECT_ROOT


REPORT_FILES = (
    PROJECT_ROOT / "docs/evaluation/retrieval_holdout.json",
    PROJECT_ROOT / "docs/evaluation/retrieval_depth5.json",
    PROJECT_ROOT / "docs/evaluation/business-smoke.json",
    PROJECT_ROOT / "docs/evaluation/v2-real.json",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _command_text(command: Sequence[str]) -> str:
    return " ".join(command)


def run_stage(name: str, command: Sequence[str], cwd: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Run one command and return a serialisable stage record."""
    started = perf_counter()
    env = {**os.environ, "APP_ENV": "test", "PYTHONIOENCODING": "utf-8"}
    for key in ("DATABASE_URL", "REDIS_URL", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING"):
        env.pop(key, None)
    try:
        completed = subprocess.run(
            list(command),
            cwd=cwd,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        output = completed.stdout or ""
        status = "passed" if completed.returncode == 0 else "failed"
        return {
            "name": name,
            "status": status,
            "returncode": completed.returncode,
            "duration_ms": round((perf_counter() - started) * 1000, 2),
            "command": _command_text(command),
            "output_tail": output[-4000:],
        }
    except OSError as exc:
        return {
            "name": name,
            "status": "failed",
            "returncode": None,
            "duration_ms": round((perf_counter() - started) * 1000, 2),
            "command": _command_text(command),
            "output_tail": f"{type(exc).__name__}: {exc}",
        }


def validate_reports() -> dict[str, Any]:
    """Check that committed evaluation artifacts are readable and non-empty."""
    missing: list[str] = []
    invalid: list[str] = []
    for path in REPORT_FILES:
        if not path.is_file():
            missing.append(str(path.relative_to(PROJECT_ROOT)))
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not data:
                invalid.append(str(path.relative_to(PROJECT_ROOT)))
        except (OSError, json.JSONDecodeError):
            invalid.append(str(path.relative_to(PROJECT_ROOT)))
    passed = not missing and not invalid
    return {
        "name": "evaluation_artifacts",
        "status": "passed" if passed else "failed",
        "returncode": 0 if passed else 1,
        "duration_ms": 0.0,
        "command": "internal report validation",
        "output_tail": json.dumps(
            {"missing": missing, "invalid": invalid}, ensure_ascii=False
        ),
    }


def build_stages(real_rag: bool, depth5: bool) -> list[tuple[str, Sequence[str]]]:
    python = sys.executable
    stages: list[tuple[str, Sequence[str]]] = [
        ("public_hygiene", [python, "-m", "app.eval.hygiene"]),
        ("offline_regression", [python, "-m", "pytest", "-q"]),
        ("offline_eval_smoke", [python, "-m", "app.eval.runner", "--suite", "smoke"]),
    ]
    if real_rag:
        stages.append(
            (
                "retrieval_depth10",
                [
                    python,
                    "-m",
                    "app.eval.retrieval_benchmark",
                    "--output",
                    ".tmp/live-retrieval-depth10.json",
                ],
            )
        )
        if depth5:
            stages.append(
                (
                    "retrieval_depth5",
                    [
                        python,
                        "-m",
                        "app.eval.retrieval_benchmark",
                        "--recall-depth",
                        "5",
                        "--output",
                        ".tmp/live-retrieval-depth5.json",
                    ],
                )
            )
    return stages


def run_acceptance(*, output: Path, real_rag: bool = False, depth5: bool = False) -> dict[str, Any]:
    real_rag = real_rag or depth5
    output = output if output.is_absolute() else PROJECT_ROOT / output
    report: dict[str, Any] = {
        "started_at": _utc_now(),
        "options": {"real_rag": real_rag, "depth5": depth5},
        "stages": [],
    }
    report["stages"].append(validate_reports())
    for name, command in build_stages(real_rag, depth5):
        report["stages"].append(run_stage(name, command))
    report["finished_at"] = _utc_now()
    report["passed"] = all(stage["status"] == "passed" for stage in report["stages"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".tmp/acceptance.json"))
    parser.add_argument("--real-rag", action="store_true", help="run the local BGE retrieval benchmark")
    parser.add_argument("--depth5", action="store_true", help="run local BGE at both recall depths 10 and 5")
    args = parser.parse_args()
    report = run_acceptance(output=args.output, real_rag=args.real_rag, depth5=args.depth5)
    # Windows consoles may still use GBK even when report files are UTF-8.
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
