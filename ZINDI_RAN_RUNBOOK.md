# Zindi x ITU AI Agents for RAN Challenge Runbook

Verified directly against the Zindi API payload for `ai-agents-for-ran-challenge` and the GiuliaAPI documentation at `https://www.giuliaapi.com/docs/`.

## Key verified competition facts

- URL: https://zindi.africa/competitions/ai-agents-for-ran-challenge
- Prizes: EUR 20,000 cash (1st EUR 10,000, 2nd EUR 5,000, 3rd EUR 2,500, 4th EUR 1,500, 5th EUR 1,000) plus up to EUR 3,300 MWC Barcelona travel grant each for 1st through 3rd place.
- Deadlines: submissions close `2027-02-05T21:30:00Z`; competition ends `2027-02-05T22:00:00Z`.
- Eligibility: open globally (solo or team up to 4; phone verification not required; prize payouts to Russia are currently unavailable).
- Submission limits: 1 submission per day, 20 total in Stage 1, 2 in Stage 2.
- Mandatory base model: `Qwen/Qwen3.6-35B-A3B` (no fine-tuning or LoRA; official quantized checkpoints such as `Qwen/Qwen3.6-35B-A3B-FP8` are allowed in Stage 1/2, and Stage 3 Agent Final runs non-quantized BF16 over an OpenAI-compatible API with native `tools`/`tool_calls`).
- Tiebreak order in Stage 3: task success rate, fewer simulations, fewer GiuliaAPI server tool calls (including read-only requests; purely local Python helpers do not count), then fewer input plus output tokens.
- Audit requirement: Top 10 receive an email at close with 48 hours to deliver reproducible code with fixed seeds and open-source packages only (24 hours for mid-competition spot checks).
- Open-source rule: publicly available open-source packages only; no paid services or free trials requiring a credit card.

## Step 1: Request your Giulia API key (20 seconds)

Send this email from the address registered on your Zindi account. Zindi replies within 24 hours (check spam or re-send if delayed over holidays).

To: `megan@zindi.africa`
Subject: `Giulia API key request`

Body (solo participant):

```text
Hi Megan,

Please send me a Giulia API key for the AI Agents for RAN Challenge.
I am competing individually.
Zindi username: <YOUR_ZINDI_USERNAME>

Thanks!
```

If competing as a team, form the team on Zindi first and have one member send the team name plus all members' Zindi usernames to receive one shared team key.

## Step 2: Register and download the official participant kit

1. Join the competition at https://zindi.africa/competitions/ai-agents-for-ran-challenge.
2. Accept access and download the participant resources from https://huggingface.co/datasets/netop/AI-Agents-for-RAN-Challenge (contains `problems.json`, `sample_submission.csv`, `run_problems.py`, `trace_contract.py`, and `react_agent.py`).
3. Place `problems.json` and `sample_submission.csv` inside `./data/`.

## Step 3: Start your Qwen3.6-35B-A3B endpoint

Example with vLLM (use BF16 on >= 80 GB multi-GPU, or official FP8 for Stage 1/2 development on smaller VRAM):

```bash
vllm serve Qwen/Qwen3.6-35B-A3B \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --host 0.0.0.0 --port 8000
```

For Stage 1/2 development with FP8 on ~48 GB to 96 GB GPUs (switch to `--tool-call-parser qwen3_xml` if you observe nested XML tool-call truncations):

```bash
vllm serve Qwen/Qwen3.6-35B-A3B-FP8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --host 0.0.0.0 --port 8000
```

## Step 4: Verify quota, run all 20 problems, and validate

```bash
export GIULIA_API_KEY="<YOUR_GIULIA_KEY>"
export LLM_BASE_URL="http://localhost:8000/v1"
export LLM_API_KEY="EMPTY"
export LLM_MODEL="Qwen/Qwen3.6-35B-A3B"

python -m ran_agent check-quota

python -m ran_agent solve \
  --problems data/problems.json \
  --sample-submission data/sample_submission.csv \
  --output outputs/submission.csv \
  --summary outputs/summary.json \
  --checkpoint outputs/checkpoint.jsonl \
  --seed 42

python -m ran_agent validate outputs/submission.csv \
  --sample-submission data/sample_submission.csv
```

If you downloaded the official `trace_contract.py` from Hugging Face, run it as well on your generated traces before uploading `outputs/submission.csv` to Zindi.

## Pre-submission compliance check

- Confirm the submission comes from one independent run across all 20 problems with the same agent code, prompt, and model config.
- Use `--resume` only after a genuine technical crash or network interruption; never retry a failed, unanswered, or budget-exhausted problem.
- Confirm every trace includes assistant explanation text, tool calls, tool responses, and a non-empty final answer.
- Never commit `.env`, `GIULIA_API_KEY`, or `LLM_API_KEY`.
