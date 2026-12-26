"""CLI entry point for ran-agent-itu.

Subcommands:
- solve        Run the agent across a problems.json file (live GiuliaAPI or --mock)
               and emit a validated Zindi submission CSV + summary JSON.
- benchmark    Run the 20-task offline synthetic benchmark comparing
               Physics-Tool-Augmented Plan-Verify-Rollback vs Naive Single-Shot.
- validate     Validate an existing Zindi submission CSV and its traces.
- check-quota  Query GET https://platform.giuliaapi.com/me for remaining daily quota.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .agent import RANAgent
from .giulia_client import GiuliaClient
from .llm_client import OpenAICompatLLM
from .schemas import DEFAULT_BASE_MODEL, DEFAULT_SEED, GIULIA_ORIGIN
from .sim_mock import MockGiuliaServer
from .submission import validate_submission_csv, write_submission
from .tasks import BenchmarkScriptedLLM, build_benchmark_tasks, run_benchmark


def _load_problems(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("problems", "tasks", "data"):
            if isinstance(data.get(key), list):
                return data[key]
    raise ValueError(f"Unsupported problems JSON shape in {path}")


def _extract_problem_fields(item: dict[str, Any], idx: int) -> tuple[str, str, int]:
    pid = str(item.get("problem_id") or item.get("id") or f"problem_{idx + 1}")
    prompt = str(item.get("prompt") or item.get("description") or item.get("question") or "")
    if not prompt:
        prompt = json.dumps(item, ensure_ascii=False)
    budget = int(item.get("max_simulations") or item.get("simulation_budget") or item.get("budget") or 6)
    return pid, prompt, budget


def _cmd_solve(args: argparse.Namespace) -> int:
    out_csv = Path(args.output)
    summary_path = Path(args.summary) if args.summary else out_csv.with_suffix(".summary.json")
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else out_csv.with_suffix(".checkpoint.jsonl")

    # --resume is strictly for technical interruption recovery (FAQ #37707 point 3).
    done_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done_by_id[str(row["problem_id"])] = row

    if args.mock:
        synth_tasks = build_benchmark_tasks()
        records: list[dict[str, Any]] = []
        max_sims_map: dict[str, int] = {}
        for task in synth_tasks:
            max_sims_map[task.problem_id] = task.max_simulations
            if task.problem_id in done_by_id:
                records.append(done_by_id[task.problem_id])
                continue
            server = MockGiuliaServer(seed=task.seed, num_sites=7, isd_m=400.0, ues_per_ep=42)
            server.register_scenario(
                scenario_id=task.scenario_id,
                scenario_model=task.scenario_model,
                ue_distribution=task.ue_distribution,
                faults=task.faults,
                seed=task.seed,
            )
            giulia = GiuliaClient(api_key="mock", transport=server.transport)
            llm = BenchmarkScriptedLLM(task, mode="smart")
            agent = RANAgent(llm=llm, giulia=giulia, max_simulations=task.max_simulations, seed=args.seed)
            res = agent.solve(task.problem_id, task.prompt)
            rec = {"problem_id": res.problem_id, "answer": res.answer, "trace": res.trace.to_json()}
            records.append(rec)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    else:
        if not args.problems:
            raise SystemExit("--problems <problems.json> is required when not using --mock.")
        problems = _load_problems(Path(args.problems))
        llm = OpenAICompatLLM(
            base_url=args.llm_base_url,
            api_key=args.llm_api_key,
            model=args.model,
            temperature=args.temperature,
            seed=args.seed,
        )
        records = []
        max_sims_map = {}
        for idx, item in enumerate(problems):
            pid, prompt, budget = _extract_problem_fields(item, idx)
            if args.max_simulations is not None:
                budget = args.max_simulations
            max_sims_map[pid] = budget
            if pid in done_by_id:
                records.append(done_by_id[pid])
                continue
            giulia = GiuliaClient(
                api_key=args.giulia_api_key,
                origin=args.giulia_origin,
                workspace_id=args.workspace_id,
            )
            agent = RANAgent(
                llm=llm,
                giulia=giulia,
                max_simulations=budget,
                max_turns=args.max_turns,
                seed=args.seed,
            )
            res = agent.solve(pid, prompt)
            rec = {"problem_id": res.problem_id, "answer": res.answer, "trace": res.trace.to_json()}
            records.append(rec)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    write_submission(
        records=records,
        output_csv=out_csv,
        sample_submission_csv=args.sample_submission,
        summary_json=summary_path,
    )
    report = validate_submission_csv(
        csv_path=out_csv,
        sample_submission_csv=args.sample_submission,
        max_simulations_by_id=max_sims_map,
    )
    print(json.dumps({"output_csv": str(out_csv), "summary_json": str(summary_path), "validation": report}, indent=2))
    return 0 if report["valid"] else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    report = run_benchmark()
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {
        "task_count": report["task_count"],
        "agents": {
            name: {k: v for k, v in stats.items() if k != "tasks"}
            for name, stats in report["agents"].items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    report = validate_submission_csv(
        csv_path=args.csv,
        sample_submission_csv=args.sample_submission,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["valid"] else 1


def _cmd_check_quota(args: argparse.Namespace) -> int:
    client = GiuliaClient(api_key=args.giulia_api_key, origin=args.giulia_origin)
    quota = client.get_quota()
    print(json.dumps(quota, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ran-agent", description="Zindi x ITU Autonomous RAN Agent Harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p_solve = sub.add_parser("solve", help="Run the agent on problems.json (or --mock synthetic suite).")
    p_solve.add_argument("--problems", help="Path to Zindi problems.json")
    p_solve.add_argument("--sample-submission", dest="sample_submission", help="Path to sample_submission.csv template")
    p_solve.add_argument("--output", default="outputs/submission.csv", help="Output submission CSV path")
    p_solve.add_argument("--summary", help="Optional summary JSON output path")
    p_solve.add_argument("--checkpoint", help="Optional JSONL checkpoint path for crash recovery")
    p_solve.add_argument("--resume", action="store_true", help="Resume after technical interruption only")
    p_solve.add_argument("--mock", action="store_true", help="Use offline MockGiuliaServer + scripted test LLM")
    p_solve.add_argument("--giulia-origin", default=GIULIA_ORIGIN)
    p_solve.add_argument("--giulia-api-key", default=None)
    p_solve.add_argument("--workspace-id", default=None)
    p_solve.add_argument("--llm-base-url", default=None)
    p_solve.add_argument("--llm-api-key", default=None)
    p_solve.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p_solve.add_argument("--temperature", type=float, default=0.0)
    p_solve.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_solve.add_argument("--max-simulations", type=int, default=None)
    p_solve.add_argument("--max-turns", type=int, default=24)
    p_solve.set_defaults(func=_cmd_solve)

    p_bench = sub.add_parser("benchmark", help="Run 20-task offline synthetic ablation benchmark.")
    p_bench.add_argument("--output", help="Optional full benchmark report JSON path")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_val = sub.add_parser("validate", help="Validate a Zindi submission CSV file.")
    p_val.add_argument("csv", help="Submission CSV file to validate")
    p_val.add_argument("--sample-submission", dest="sample_submission", help="Optional sample_submission.csv")
    p_val.set_defaults(func=_cmd_validate)

    p_quota = sub.add_parser("check-quota", help="Check remaining daily GiuliaAPI quota via GET /me.")
    p_quota.add_argument("--giulia-origin", default=GIULIA_ORIGIN)
    p_quota.add_argument("--giulia-api-key", default=None)
    p_quota.set_defaults(func=_cmd_check_quota)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
