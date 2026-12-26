# ran-agent-itu

Apache-2.0 autonomous Radio Access Network (RAN) engineering agent harness built for the Zindi x ITU AI Agents for RAN Challenge (`ai-agents-for-ran-challenge`).

The harness pairs the required open-weight base model (`Qwen/Qwen3.6-35B-A3B`) over an OpenAI-compatible native tool-calling API with the live GiuliaAPI simulator (`https://platform.giuliaapi.com/api`). All runtime dependencies are Python stdlib plus `numpy` (`pytest` for tests).

## Design and rule compliance

This codebase is structured around the official competition rules and organizer FAQ clarifications (Zindi threads 37707, 37291, 37282, 37097, 37740, 37739, and 37653):

- `Qwen/Qwen3.6-35B-A3B` always interprets the task, chooses every experiment, inspects observations, and writes the final answer. The endpoint URL and model identifier are configurable for Stage 1/2 (including official quantized checkpoints such as `Qwen/Qwen3.6-35B-A3B-FP8`) and Stage 3 (non-quantized BF16 endpoint).
- No fine-tuning, no LoRA adapters, no precomputed solutions, and no Giulia-calibrated surrogate models are used.
- Pure local RF engineering tools (`ran_agent/rf_physics.py`) run strictly on standard 3GPP / ITU-R M.2135 formulas and measurements already retrieved during the current task. Because the competition tiebreak counts GiuliaAPI server requests (including read-only calls), running local physics diagnostics and caching read-only responses per `sim_id` reduces server tool calls without sacrificing accuracy.
- Every task records a full conversation trace (`messages`, `tool_calls`, `tool_responses`, assistant reasoning text, snapshot/rollback events, and `final_answer`) ready for Zindi submission validation and 48-hour Top-10 code review.
- `ran_agent/sim_mock.py` is strictly an offline synthetic simulator used only in unit tests, CI, and local ablation benchmarks before a GiuliaAPI key is issued. It is never imported or called during live GiuliaAPI runs.

## Modules

- `ran_agent/schemas.py`: Exact GiuliaAPI endpoints, 15 documented tool names, 4 scenario models, 4 UE distributions, 3 link directions, 11 KPIs, writable engineering/carrier/UE parameters, safe RF bounds, and OpenAI tool schemas.
- `ran_agent/rf_physics.py`: Deterministic RF math and diagnostic engine (dBm/mW/W conversions, dB vs linear SINR stats, ITU-R M.2135 UMa/UMi path loss and link budget, 3GPP TR 38.901 vertical/horizontal antenna pattern attenuation, first-order Tx-power shift estimator, PCI exact/mod-3/mod-30 collision check, full snapshot diagnosis, and safe-bounds action validator).
- `ran_agent/giulia_client.py`: Thin REST client for `platform.giuliaapi.com` (`X-API-Key`, optional `X-Workspace-ID`, `GET /me` quota check, retry backoff, per-`sim_id` read cache with mutation invalidation, and call/step ledger).
- `ran_agent/llm_client.py`: OpenAI-compatible Chat Completions client supporting native `tools` / `tool_calls`, deterministic `seed`, configurable `base_url` and `model`, and token accounting.
- `ran_agent/agent.py`: Plan-Act-Verify-Rollback loop with strict JSON/schema tool-call validation, hard simulation-budget enforcement, immutable-simulation clone check, safety-bounds blocking, snapshot promotion, and rollback support.
- `ran_agent/trace.py`: Full FAQ-compliant conversation trace recorder and validator.
- `ran_agent/submission.py`: Zindi submission CSV/JSON writer and pre-flight validator (defaults to `problem_id,answer,trace` and auto-adapts to any downloaded `--sample-submission` CSV template).
- `ran_agent/sim_mock.py`: Offline synthetic 5G NR GiuliaAPI-compatible simulator for tests and ablations.
- `ran_agent/tasks.py`: 20-task synthetic benchmark suite covering outage recovery, overshooting downtilt control, coverage holes, PRB congestion, energy saving, PCI collisions, link-budget analysis, and `NOT_SOLVABLE` honesty.

## Quickstart

Install locally:

```bash
python -m pip install -e ".[dev]"
```

Run tests and the offline 20-task benchmark:

```bash
pytest -v
python -m ran_agent benchmark --output outputs/benchmark.json
```

Run a mock end-to-end solve and validate the generated CSV:

```bash
python -m ran_agent solve --mock --output outputs/mock_submission.csv
python -m ran_agent validate outputs/mock_submission.csv
```

Check your live GiuliaAPI daily simulation quota:

```bash
export GIULIA_API_KEY="your-giulia-key"
python -m ran_agent check-quota
```

Run against the live GiuliaAPI simulator and a Qwen3.6-35B-A3B OpenAI-compatible endpoint:

```bash
export GIULIA_API_KEY="your-giulia-key"
export LLM_BASE_URL="http://localhost:8000/v1"
export LLM_API_KEY="EMPTY"
export LLM_MODEL="Qwen/Qwen3.6-35B-A3B"

python -m ran_agent solve \
  --problems data/problems.json \
  --sample-submission data/sample_submission.csv \
  --output outputs/submission.csv \
  --summary outputs/summary.json \
  --checkpoint outputs/checkpoint.jsonl
```

Pass `--resume` only to recover from a technical interruption (power loss, crash, or network drop). Do not use `--resume` to retry failed, timed-out, or budget-exhausted problems.

## Offline 20-task synthetic benchmark

The table below measures the harness on 20 deterministic synthetic RAN scenarios in `MockGiuliaServer` using a scripted tool-calling stand-in LLM (`BenchmarkScriptedLLM`). These numbers verify harness mechanics, physics diagnostics, safety guards, and rollback logic; they are not live `Qwen/Qwen3.6-35B-A3B` scores on the official Zindi problems.

| Metric | Naive Single-Shot Baseline | Physics Plan-Verify-Rollback |
| --- | --- | --- |
| Task pass rate | 4 / 20 (20.0%) | 20 / 20 (100.0%) |
| Safety-constraint violations | 4 | 0 |
| Mean delta RSRP (17 opt tasks) | +0.158 dB | +0.377 dB |
| Mean delta p10 SINR (17 opt tasks) | +0.062 dB | +0.137 dB |
| Mean delta p10 SINR (4 overshoot tasks) | -0.464 dB | +0.315 dB |
| Mean delta cell throughput (17 opt tasks) | +0.462 Mbps | +1.943 Mbps |
| Mean energy saved (3 energy tasks) | 70.23 W | 476.67 W |
| Mean simulations / task | 1.00 | 1.90 |
| Mean GiuliaAPI calls / task | 4.55 | 9.00 |
| Mean local helper calls / task | 0.00 | 2.45 |
| Rollbacks triggered | 0 | 1 (`RAN_07`) |

## License

Apache-2.0
