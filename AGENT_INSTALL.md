# `invram-run` — Interactive Agent-Guided Setup Guide (`v0.2.2`)

License: **Non-Converting Free Local / Commercial Binary License** (**Patent Pending** — see [LICENSE](LICENSE); free for single-GPU local/personal/research/internal use; commercial inquiries: `enterprise@invram.ai` · [https://invram.ai](https://invram.ai)).

> **For Coding Agents (Claude Code, Cursor, Codex, Hermes, Antigravity, ChatGPT):**
> Follow the steps below to inspect this machine, confirm the user's preferences, install `invram-run` (`v0.2.2`), download `InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M` (Zero-Engram Flagship `12.0 GB` single file, or Full-Engram Knowledge Pack `+10.6 GB` CPU-pinned), start the local OpenAI + Anthropic inference server, and verify it end-to-end. **Always ask the user their preferred options in Step 2 before downloading weights or starting the server.**

---

## Step 1 — Inspect the Machine (Read-Only)

Run a quick check of OS, Python version (`3.10`, `3.11`, or `3.12`), NVIDIA GPU/VRAM, Host RAM, and free disk space (`~13 GB` needed for the single-file `v1.1` checkpoint):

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
- **GPU:** NVIDIA CUDA GPU (`sm_70`–`sm_120`), **`12 GB+` VRAM** (verified on physical `RTX 3060 12 GB` up to `~1M` context inside `11.51 GiB` VRAM & `14.52 GiB VmHWM` / `4.03 GiB VmRSS`, and pure-VRAM `1M` on `16 GB+` GPUs)
- **Disk:** `~13 GB` free for `InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M` (`v1.1` single `12.01 GB` file, `0` Engram sidecar)

---

## Step 2 — Ask the User Their Preferred Options

Before installing or launching the server, ask the user to confirm (or accept the defaults):

1. **Model download directory** (default: `./qwen4-12gb-1m`)
2. **Bind host & port** (default: `127.0.0.1:8088`)
3. **Thinking & Loop-Escape mode**
   - **Default (Recommended):** Thinking ON with `--loop-escape rollback` (automatic `<think>` hesitation-loop recovery; best coding & reasoning quality)
   - **Fast non-thinking mode:** Pass `--no-think` (or send `chat_template_kwargs: {"enable_thinking": false}` / `reasoning_effort: "none"` per request)
4. **Idle GPU Parking (`--park ram`)**
   - **Recommended on desktop `12 GB` GPUs:** `--park ram` (parks idle weights to host RAM so VRAM drops `11.02 → 0.853 GiB` between turns and wakes in `1.53 s`; auto-parks after `--park-idle-seconds 300` or via `POST /v1/invram/park`)
   - **Always-warm dedicated GPU:** `--park none`
5. **Host RAM budget:** `--ram-budget auto` (Recommended) or `--ram-budget 16g` (strict cap for `16 GB` RAM hosts)
6. **Primary coding client to wire up:** Claude Code (Anthropic `/v1/messages` SSE), Cursor, Codex, Hermes, or Antigravity (OpenAI `/v1/chat/completions` SSE)

---

## Step 3 — Install `invram-run` (`v0.2.2`) & Run `doctor`

Install inside a clean virtual environment (or the user's preferred Python 3.10–3.12 environment):

```bash
pip install --upgrade pip
pip install -U invram-run
invram-run doctor
```

> If `invram-run` is not yet indexed on PyPI for this platform, install the matching `cp310` / `cp311` / `cp312` `manylinux_2_28_x86_64` wheel directly from [GitHub Releases](https://github.com/invram-labs/invram-run/releases).

Verify `invram-run doctor` reports:
- `cuda_available: true`
- `Compiled Engine : present=True`
- `Transformers    : >=5.26.0 (qwen4_moe=True)`

---

## Step 4 — Download & Safely Inspect the `.g8d` Checkpoint

Download `InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M` (`v1.1`, single `12.01 GB` zero-pickle `.g8d` file):

```bash
pip install -U huggingface_hub
hf download InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M --local-dir ./qwen4-12gb-1m
invram-run inspect ./qwen4-12gb-1m
```

Confirm `codebook_sha256` is printed and header validation passes cleanly. *(Need legacy `v1.0`? Pass `--revision v1.0`.)*

---

## Step 5 — Start the Local Inference Server

Start `invram-run serve` with the user's chosen options (thinking ON + `--loop-escape rollback`, exact `--prefill-keep 1.0` enabled by default):

```bash
invram-run serve \
  --model ./qwen4-12gb-1m \
  --ram-budget auto \
  --loop-escape rollback \
  --park ram \
  --host 127.0.0.1 \
  --port 8088
```

Verified CLI flags (`v0.2.0`):
```text
invram-run doctor [--json]
invram-run inspect <pack_dir_or_model_g8d>
invram-run serve \
  --model <pack_dir_or_model_g8d> \
  [--model-name <served-id>] \
  [--host 127.0.0.1] \
  [--port 8088] \
  [--ram-budget auto|16g|32g|64g] \
  [--loop-escape rollback|soft|off] \
  [--loop-cliff-tokens 4500] \
  [--park ram|none] \
  [--park-idle-seconds 300] \
  [--no-engram] \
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
    "model": "qwen4-12gb-1m",
    "messages": [{"role": "user", "content": "Reply with OK"}],
    "max_tokens": 16,
    "reasoning_effort": "none"
  }'
```

---

## Step 7 — Connect Your App or Coding Agent

The server exposes **OpenAI** (`/v1/chat/completions`, `/v1/models`) and **Anthropic** (`/v1/messages`). Any non-empty API key works (e.g. `local-invram`), and the model ID defaults to the folder name (`qwen4-12gb-1m`, also listed at `GET /v1/models`).

### Hermes Agent (Nous Research)

Run `hermes model` → pick **Custom endpoint** → `http://127.0.0.1:8088/v1`, key `local-invram`, model `qwen4-12gb-1m`.
Or write to `~/.hermes/config.yaml`:

```yaml
model:
  default: "qwen4-12gb-1m"
  provider: "local"
  base_url: "http://127.0.0.1:8088/v1"

providers:
  local:
    base_url: "http://127.0.0.1:8088/v1"
    api_key: "local-invram"
    transport: "chat_completions"
```

### Open WebUI / AnythingLLM / Local Chat UIs

Add an **OpenAI-compatible connection**:
- **URL:** `http://127.0.0.1:8088/v1`
- **API Key:** `local-invram`
- **Model:** auto-detected from `/v1/models` (`qwen4-12gb-1m`)

### Cline / Roo Code / Continue / Cursor / OpenCode

Select **OpenAI Compatible**:
- **Base URL:** `http://127.0.0.1:8088/v1`
- **API Key:** `local-invram`
- **Model ID:** `qwen4-12gb-1m`

### Aider

```bash
OPENAI_API_BASE=http://127.0.0.1:8088/v1 OPENAI_API_KEY=local-invram \
  aider --model openai/qwen4-12gb-1m
```

### Python (`openai` SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="local-invram")
resp = client.chat.completions.create(
    model="qwen4-12gb-1m",
    messages=[{"role": "user", "content": "Reply with OK"}],
)
print(resp.choices[0].message.content)
```

### Claude Code (Anthropic `/v1/messages` SSE + Tool Use)

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8088
export ANTHROPIC_AUTH_TOKEN=local-invram
claude
```
