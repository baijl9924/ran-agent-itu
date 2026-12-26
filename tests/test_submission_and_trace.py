"""Unit tests for submission CSV formatting and FAQ trace validation."""

from pathlib import Path

from ran_agent.submission import validate_submission_csv, write_submission
from ran_agent.trace import TraceRecord, validate_trace_payload


def test_trace_validation_catches_bare_or_unmatched_calls():
    bad = {
        "problem_id": "P1",
        "model": "Qwen/Qwen3.6-35B-A3B",
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "t1", "function": {"name": "run_simulation", "arguments": "{}"}}],
            },
        ],
        "final_answer": "done",
    }
    errs = validate_trace_payload(bad)
    assert any("explanations" in e for e in errs)
    assert any("Unmatched" in e for e in errs)


def test_submission_roundtrip_and_sample_template(tmp_path: Path):
    tr = TraceRecord(problem_id="RAN_01", model="Qwen/Qwen3.6-35B-A3B", seed=42, prompt="Test")
    tr.add_message({"role": "user", "content": "Test"})
    tr.add_message({"role": "assistant", "content": "Verified answer based on simulation."})
    tr.finalize("43 dBm")

    tr2 = TraceRecord(problem_id="RAN_02", model="Qwen/Qwen3.6-35B-A3B", seed=42, prompt="Test2")
    tr2.add_message({"role": "user", "content": "Test2"})
    tr2.add_message({"role": "assistant", "content": "NOT_SOLVABLE within budget."})
    tr2.finalize("NOT_SOLVABLE")

    sample_csv = tmp_path / "sample_submission.csv"
    sample_csv.write_text("id,prediction,conversation_trace\nRAN_02,,\nRAN_01,,\n", encoding="utf-8")

    out_csv = tmp_path / "submission.csv"
    write_submission(
        records=[
            {"problem_id": "RAN_01", "answer": "43 dBm", "trace": tr.to_json()},
            {"problem_id": "RAN_02", "answer": "NOT_SOLVABLE", "trace": tr2.to_json()},
        ],
        output_csv=out_csv,
        sample_submission_csv=sample_csv,
        summary_json=tmp_path / "summary.json",
    )
    report = validate_submission_csv(out_csv, sample_submission_csv=sample_csv)
    assert report["valid"] is True
    assert report["row_count"] == 2
    assert report["columns"] == ["id", "prediction", "conversation_trace"]
