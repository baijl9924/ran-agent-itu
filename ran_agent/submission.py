"""Zindi submission CSV/JSON formatter and strict pre-flight validator.

Defaults to the `problem_id,answer,trace` schema documented for the Zindi x ITU
AI Agents for RAN Challenge. If the participant provides their downloaded
`sample_submission.csv` template via `--sample-submission`, exact column names
and problem ordering are matched automatically.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .trace import validate_trace_payload

DEFAULT_COLUMNS = ("problem_id", "answer", "trace")


def read_sample_columns(sample_csv_path: str | Path) -> tuple[list[str], list[str]]:
    """Read header columns and ordered IDs from a downloaded sample submission CSV."""
    path = Path(sample_csv_path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Sample submission CSV has no header: {path}")
        fieldnames = list(reader.fieldnames)
        id_col = fieldnames[0]
        ids = [row[id_col] for row in reader if row.get(id_col) is not None]
    return fieldnames, ids


def write_submission(
    records: list[dict[str, Any]],
    output_csv: str | Path,
    sample_submission_csv: str | Path | None = None,
    summary_json: str | Path | None = None,
) -> Path:
    """Write formatted Zindi submission CSV (and optional summary JSON)."""
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if sample_submission_csv is not None:
        columns, ordered_ids = read_sample_columns(sample_submission_csv)
        id_col = columns[0]
        ans_col = columns[1] if len(columns) > 1 else "answer"
        trace_col = columns[2] if len(columns) > 2 else "trace"
        by_id = {str(r["problem_id"]): r for r in records}
        ordered_records = [by_id[pid] for pid in ordered_ids if pid in by_id]
        if len(ordered_records) != len(ordered_ids):
            missing = [pid for pid in ordered_ids if pid not in by_id]
            raise ValueError(f"Missing predictions for sample submission IDs: {missing}")
    else:
        columns = list(DEFAULT_COLUMNS)
        id_col, ans_col, trace_col = columns
        ordered_records = list(records)

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for r in ordered_records:
            trace_val = r["trace"]
            if not isinstance(trace_val, str):
                trace_val = json.dumps(trace_val, ensure_ascii=False)
            row: dict[str, Any] = {col: "" for col in columns}
            row[id_col] = str(r["problem_id"])
            row[ans_col] = str(r["answer"]).strip()
            if trace_col in row:
                row[trace_col] = trace_val
            writer.writerow(row)

    if summary_json is not None:
        s_path = Path(summary_json)
        s_path.parent.mkdir(parents=True, exist_ok=True)
        compact = []
        for r in ordered_records:
            t_obj = json.loads(r["trace"]) if isinstance(r["trace"], str) else r["trace"]
            compact.append(
                {
                    "problem_id": str(r["problem_id"]),
                    "answer": str(r["answer"]).strip(),
                    "metrics": t_obj.get("metrics", {}) if isinstance(t_obj, dict) else {},
                }
            )
        s_path.write_text(json.dumps(compact, indent=2, ensure_ascii=False), encoding="utf-8")

    return out_path


def validate_submission_csv(
    csv_path: str | Path,
    sample_submission_csv: str | Path | None = None,
    max_simulations_by_id: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Run strict pre-flight checks on a generated Zindi submission CSV."""
    path = Path(csv_path)
    errors: list[str] = []
    if not path.exists():
        return {"valid": False, "row_count": 0, "errors": [f"Submission file not found: {path}"]}

    csv.field_size_limit(50 * 1024 * 1024)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not fieldnames:
        return {"valid": False, "row_count": 0, "errors": ["CSV has no header row."]}

    if sample_submission_csv is not None:
        expected_cols, expected_ids = read_sample_columns(sample_submission_csv)
        if fieldnames != expected_cols:
            errors.append(f"Column mismatch: got {fieldnames}, expected {expected_cols}.")
    else:
        expected_cols = list(DEFAULT_COLUMNS)
        expected_ids = None
        if fieldnames != expected_cols:
            errors.append(f"Column mismatch: got {fieldnames}, expected {expected_cols}.")

    id_col = fieldnames[0]
    ans_col = fieldnames[1] if len(fieldnames) > 1 else "answer"
    trace_col = fieldnames[2] if len(fieldnames) > 2 else None

    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        pid = str(row.get(id_col) or "").strip()
        ans = str(row.get(ans_col) or "").strip()
        if not pid:
            errors.append(f"Row {idx} has empty {id_col}.")
        elif pid in seen_ids:
            errors.append(f"Duplicate {id_col}: {pid}.")
        seen_ids.add(pid)
        if not ans:
            errors.append(f"Row {idx} ({pid}) has empty {ans_col}.")
        if trace_col is not None:
            raw_trace = row.get(trace_col) or ""
            if not raw_trace.strip():
                errors.append(f"Row {idx} ({pid}) has empty {trace_col}.")
            else:
                try:
                    t_obj = json.loads(raw_trace)
                except json.JSONDecodeError as exc:
                    errors.append(f"Row {idx} ({pid}) trace is invalid JSON: {exc}")
                else:
                    max_sims = max_simulations_by_id.get(pid) if max_simulations_by_id else None
                    t_errs = validate_trace_payload(t_obj, max_simulations=max_sims)
                    for te in t_errs:
                        errors.append(f"Row {idx} ({pid}) trace error: {te}")

    if expected_ids is not None:
        got_ids = [str(r.get(id_col) or "").strip() for r in rows]
        if got_ids != expected_ids:
            errors.append(f"ID sequence mismatch against sample submission ({len(got_ids)} vs {len(expected_ids)}).")

    return {
        "valid": len(errors) == 0,
        "row_count": len(rows),
        "columns": fieldnames,
        "errors": errors,
    }
