from __future__ import annotations

import sys

from app.eval import acceptance


def test_depth5_alone_runs_both_benchmarks_and_reports_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["acceptance", "--depth5", "--output", str(tmp_path / "report.json")])
    calls = []

    def run_stage(name, command):
        calls.append(name)
        assert command[0] == sys.executable
        return {"status": "failed" if name == "retrieval_depth5" else "passed"}

    monkeypatch.setattr(acceptance, "run_stage", run_stage)
    assert acceptance.main() == 1
    assert calls == [
        "public_hygiene",
        "offline_regression",
        "offline_eval_smoke",
        "retrieval_depth10",
        "retrieval_depth5",
    ]
    assert (tmp_path / "report.json").is_file()


def test_run_stage_captures_failure_and_forces_test_environment(monkeypatch):
    monkeypatch.setenv("APP_ENV", "dev")
    monkeypatch.setenv("DATABASE_URL", "unused")
    monkeypatch.setenv("REDIS_URL", "unused")
    stage = acceptance.run_stage(
        "failure-probe",
        [
            sys.executable, "-c",
            "import os; print(os.environ['APP_ENV'], os.getenv('DATABASE_URL'), os.getenv('REDIS_URL')); raise SystemExit(3)",
        ],
    )
    assert stage["status"] == "failed"
    assert stage["returncode"] == 3
    assert stage["output_tail"].strip() == "test None None"
