# `invram-run` — Interactive Agent-Guided Setup Guide

> **For Coding Agents (Claude Code, Cursor, Codex, Hermes, Antigravity, ChatGPT):**
> Follow the steps below to inspect this machine, confirm the user's preferences, install `invram-run`, download `invram-labs/Qwen4-35B-A3B-Gauss8D-12GB-1M`, start the local OpenAI + Anthropic inference server, and verify it end-to-end. **Always ask the user their preferred options in Step 2 before downloading weights or starting the server.**

---

## Step 1 — Inspect the Machine (Read-Only)

Run a quick check of OS, Python version (`3.10`, `3.11`, or `3.12`), NVIDIA GPU/VRAM, Host RAM, and free disk space (~24 GB needed for the model pack):

```bash
uname -srm
python3 --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
free -h
df -h .
```

Requirements:
- **OS:** Linux x86_64 or Windows WSL2 (`glibc >= 2.28`, Ubuntu 20.04+/Debian 11+)
- **Python:** `3.10`, `3.11`, or `3.12`
- **GPU:** NVIDIA CUDA GPU (`sm_70`–`sm_120`), **12 GB+ VRAM** (verified on physical RTX 3060 12 GB + 16 GB RAM at up to 1M context, and pure-VRAM 1M on 16 GB–32 GB+ GPUs)
- **Disk:** ~24 GB free for `invram-labs/Qwen4-35B-A3B-Gauss8D-12GB-1M`

---

## Step 2 — Ask the User Their Preferred Options

Before installing or launching the server, ask the user to confirm (or accept the defaults):

1. **Model download directory** (default: `./qwen4-12gb`)
2. **Bind host & port** (default: `127.0.0.1:8088`)
3. **Thinking mode**
   - **Default (Recommended):** Thinking ON with `--presence-penalty 1.0` (Qwen4 anti-loop default; best coding & reasoning quality)
   - **Fast non-thinking mode:** Pass `--no-think` (or send `chat_template_kwargs: {"enable_thinking": false}` / `reasoning_effort: "none"` per request)
4. **Host RAM budget**
   - `--ram-budget auto` (Recommended — automatically adapts to 16 GB, 32 GB, or 64 GB+ DDR4)
   - `--ram-budget 16g` (Strict cap for 16 GB RAM hosts)
5. **Primary coding client to wire up:** Claude Code (Anthropic `/v1/messages` SSE), Cursor, Codex, Hermes, or Antigravity (OpenAI `/v1/chat/completions` SSE)

---

## Step 3 — Install `invram-run` & Run `doctor`

Install inside a clean virtual environment (or the user's preferred Python 3.10–3.12 environment):

```bash
pip install --upgrade pip
pip install invram-run
invram-run doctor
```

> If `invram-run` is not yet indexed on PyPI for this platform, install the matching `cp310` / `cp311` / `cp312` `manylinux_2_28_x86_64` wheel directly from [GitHub Releases](https://github.com/invram-labs/invram-run/releases).

Verify `invram-run doctor` reports:
- `cuda_available: true`
- `Compiled Engine : present=True`
- `Transformers    : >=5.26.0 (qwen4_moe=True)`

---

## Step 4 — Download & Safely Inspect the `.g8d` Model Pack

Download `invram-labs/Qwen4-35B-A3B-Gauss8D-12GB-1M` (zero Python pickle / safe `.g8d` v1 format):

```bash
pip install -U huggingface_hub
hf download invram-labs/Qwen4-35B-A3B-Gauss8D-12GB-1M --local-dir ./qwen4-12gb
invram-run inspect ./qwen4-12gb
```

Confirm `codebook_sha256` is printed and `has_experts_slab: true`.

---

## Step 5 — Start the Local Inference Server

Start `invram-run serve` with the user's chosen options (default thinking ON + `--presence-penalty 1.0`, exact `--prefill-keep 1.0` enabled by default):

```bash
invram-run serve \
  --model ./qwen4-12gb \
  --ram-budget auto \
  --presence-penalty 1.0 \
  --host 127.0.0.1 \
  --port 8088
```

Verified CLI flags:
```text
invram-run doctor [--json]
invram-run inspect <pack_dir_or_model_g8d>
invram-run serve \
  --model <pack_dir_or_model_g8d> \
  [--model-name <served-id>] \
  [--host 127.0.0.1] \
  [--port 8088] \
  [--ram-budget auto|16g|32g|64g] \
  [--prefill-keep 1.0|0.40] \
  [--presence-penalty 0.0|1.0|1.5] \
  [--repetition-penalty 1.0|1.05] \
  [--no-think]
```

---

## Step 6 — Verify Readiness & Run a Live Smoke Check

```bash
curl -sf http://127.0.0.1:8088/health
```

Confirm `"status": "ok"` and `"native_runtime_loaded": true`, then run a quick live completion test:

```bash
curl -sf http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-12gb",
    "messages": [{"role": "user", "content": "Reply with OK"}],
    "max_tokens": 16,
    "reasoning_effort": "none"
  }'
```

---

## Step 7 — Connect Your Coding Agent

### Claude Code (Anthropic `/v1/messages` SSE + Tool Use)

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8088
export ANTHROPIC_AUTH_TOKEN=local-invram
claude
```

### Cursor (OpenAI-Compatible Custom Endpoint)

- **Override OpenAI Base URL:** `http://127.0.0.1:8088/v1`
- **API Key:** `local-invram`
- **Model Name:** match the `id` returned by `curl -s http://127.0.0.1:8088/v1/models`

### Codex / Hermes / Antigravity (OpenAI-Compatible `/v1/chat/completions`)

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8088/v1
export OPENAI_API_KEY=local-invram
```
