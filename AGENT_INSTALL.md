# `invram-run` — Interactive Agent-Guided Setup Guide (`v0.2.6+`)

License: **Non-Converting Free Local / Commercial Binary License** (**Patent Pending** — see [LICENSE](LICENSE); free for single-GPU local/personal/research/internal use; commercial inquiries: `enterprise@invram.ai` · [https://invram.ai](https://invram.ai)).

> **For Coding Agents (Claude Code, Cursor, Codex, Hermes, Antigravity, ChatGPT):**
> Follow the steps below to inspect this machine, let the user choose between **Qwen4-35B-A3B (`8GB-v1.2` or `12GB-1M`)** and **DeepSeek-V4.1-Flash-1214 (`96GB` Max Crush)**, install `invram-run` (`v0.2.6+`), download and verify signed weights, start the local OpenAI + Anthropic inference server, and verify `/health` end-to-end. **Always ask the user their preferred model and options in Step 2 before downloading weights or starting the server.**

---

## Step 1 — Inspect the Machine (Read-Only)

Run a quick check of OS, Python version (`3.10`–`3.13`), NVIDIA GPU/VRAM, Host RAM, and free disk space:

```bash
uname -srm
python3 --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
free -h
df -h .
```

Requirements:
- **OS:** Linux x86_64 or Windows WSL2 (`glibc >= 2.28`, Ubuntu 20.04+/Debian 11+)
- **Python:** `3.10`, `3.11`, `3.12`, or `3.13`
- **GPU:** NVIDIA CUDA GPU (`sm_61` Pascal through `sm_120` Blackwell):
  - **`8–12 GB` VRAM:** `InVRAM-Labs/Qwen4-35B-A3B-8GB-v1.2` (`7.98 GiB` VRAM, `9.26 GB` disk, `0 MB` RAM overhead)
  - **`12–24 GB` VRAM (e.g. RTX 3060 / 4070 / V100 / Tesla P40):** `InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M` (`10.76 GiB` VRAM, `~12 GB` Zero-Engram or `~23 GB` Full-Engram, full `1M` context)
  - **`96 GB` VRAM (e.g. RTX PRO 6000):** `InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB` (`91.5–94.0 GiB` VRAM, `~95 GB` disk GPU-only or `~120 GB` w/ `24.3 GiB` RAM Engram, full `1M` context)
- **Pascal / Tesla P40 (`sm_61`) PyTorch Requirement:** PyTorch `2.7+` dropped `sm_61`. If `nvidia-smi` reports a Pascal GPU (`P40`, `P100`, `GTX 1080 Ti`, `Titan Xp`), install `torch==2.6.0` (`cu124` or `cu121`) before installing `invram-run`.

---

## Step 2 — Ask the User Their Preferred Model & Options

Before installing or downloading weights, ask the user to choose (or accept the hardware-matched default):

1. **Model pack:**
   - `InVRAM-Labs/Qwen4-35B-A3B-8GB-v1.2` (`7.98 GiB` VRAM, `108 tok/s` on RTX 3060, `0 MB` RAM overhead)
   - `InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M` (`10.76 GiB` VRAM, `50/50` strict AgentSmoke, `1M` ctx — Full-Engram for `32+ GB` RAM or Zero-Engram single file for `16 GB` RAM)
   - `InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB` (`94.02 GiB` VRAM, `748B` MoE + `3× MTP` + `1M` ctx on `1× 96 GB` GPU — Engram mode: `ram` for `>=48 GB` RAM, `nvme` if `<48 GB` RAM, or `none` for pure GPU-only)
2. **Model download directory** (default: `./invram-models/<model-slug>`)
3. **Bind host & port** (default: `127.0.0.1:8088`)
4. **Context length (DeepSeek-V4.1-Flash-1214):**
   - **Full `1M` (`1,048,576`) context (Recommended on `96 GB` GPUs):** Pass `--max-seq-len 1048576 --kv-cache fp4` (`895 MiB` bit-exact FP4 MLA KV cache, `94.02 GiB` total VRAM).
   - **Default `8K` (`8192`):** Used if `--max-seq-len` is omitted (`93.15 GiB` VRAM).
5. **Qwen4 desktop options:**
   - Thinking ON with `--loop-escape rollback` (default) vs `--no-think`
   - Idle GPU parking: `--park ram` (recommended on desktop `12 GB` GPUs) vs `--park none`
   - Host RAM budget: `--ram-budget auto` (default) or `--ram-budget 16g`
6. **Primary client to configure:** Claude Code (Anthropic `/v1/messages` SSE), Hermes, Cursor, Cline/Roo, Aider, Open WebUI, or Python SDK.

---

## Step 3 — Install `invram-run` (`v0.2.6+`) & Run `doctor`

Install inside a clean virtual environment (Python `3.10`–`3.13`):

```bash
pip install --upgrade pip
# Only for Pascal / Tesla P40 (sm_61):
# pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -U invram-run
invram-run doctor
```

> Prebuilt `cp310`–`cp313` `manylinux_2_28_x86_64` wheels are published on PyPI and [GitHub Releases](https://github.com/invram-labs/invram-run/releases).

Verify `invram-run doctor` reports `cuda_available: true` and `Compiled Engine : present=True`.

---

## Step 4 — Download & Verify Signed Weights

**Option A — Interactive Setup Wizard (Recommended):**
```bash
# Auto-recommends based on GPU VRAM, or pass --model explicitly:
invram-run setup
# Or target DeepSeek-V4.1-Flash-1214 directly:
invram-run setup --model InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB
```
`invram-run setup` verifies `SHA256SUMS` + `SHA256SUMS.sig` (`Ed25519`) automatically.

**Option B — Direct `hf download`:**
```bash
pip install -U huggingface_hub
# Pick ONE matching Step 2:
hf download InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB --local-dir ./deepseek-v41-maxcrush-96gb
# or:
hf download InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M --local-dir ./qwen4-12gb-1m
# or:
hf download InVRAM-Labs/Qwen4-35B-A3B-8GB-v1.2 --local-dir ./qwen4-8gb-v1.2
```

For `.g8d` packs (`Qwen4`), you can also run `invram-run inspect <pack_dir_or_file.g8d>` to verify headers & `codebook_sha256`.

---

## Step 5 — Start the Local Inference Server

### DeepSeek-V4.1-Flash-1214 (`1× 96 GB` GPU — Full `1M` Context)
> **Important for `v0.2.4–v0.2.6` testers:** The setup wizard's generated serve command defaults to `--max-seq-len 8192` unless overridden. Append `--max-seq-len 1048576 --kv-cache fp4` (and your chosen `--engram ram|nvme|none`) to match the full `1M`-context demo:

```bash
invram-run serve \
  --model ./deepseek-v41-maxcrush-96gb \
  --engram ram \
  --max-seq-len 1048576 \
  --kv-cache fp4 \
  --host 127.0.0.1 \
  --port 8088
```

### Qwen4-35B-A3B (`12 GB` GPU — `1M` Context)
```bash
invram-run serve \
  --model ./qwen4-12gb-1m \
  --ram-budget auto \
  --loop-escape rollback \
  --park ram \
  --host 127.0.0.1 \
  --port 8088
```

### Qwen4-35B-A3B-8GB-v1.2 (`7.98 GiB` VRAM — Single File)
```bash
invram-run serve \
  --model ./qwen4-8gb-v1.2/Qwen4-35B-A3B-8GB-v1.2.g8d \
  --host 127.0.0.1 \
  --port 8088
```

Verified CLI flags (`v0.2.6`):
```text
invram-run doctor [--json]
invram-run inspect <pack_dir_or_model_g8d>
invram-run setup [--model <hf_repo>] [--yes] [--engram auto|ram|nvme|none]
invram-run serve \
  --model <pack_dir_or_model_g8d> \
  [--model-name <served-id>] \
  [--host 127.0.0.1] \
  [--port 8088] \
  [--max-seq-len 8192|262144|1048576] \
  [--kv-cache fp4|fp8|bf16] \
  [--engram auto|ram|nvme|none] \
  [--no-engram] \
  [--ram-budget auto|16g|32g|64g] \
  [--loop-escape rollback|soft|off] \
  [--loop-cliff-tokens 4500] \
  [--park ram|none] \
  [--park-idle-seconds 300] \
  [--prefill-keep 1.0|0.40] \
  [--presence-penalty 0.0|1.0|1.5] \
  [--repetition-penalty 1.0|1.05] \
  [--no-think]
```

---

## Step 6 — Verify `/health` & Run a Live Smoke Check

```bash
curl -sf http://127.0.0.1:8088/health
```

Before benchmarking:
- Confirm `"status": "ok"` and `"native_runtime_loaded": true`.
- For DeepSeek-V4.1-Flash-1214 `1M` testing, confirm `"max_seq_len": 1048576`, `"kv_cache_dtype": "fp4"`, and your expected `"engram_tier"`.

Then run a quick live completion check (replace `<model-id>` with the ID returned by `GET /v1/models`):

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

The server exposes **OpenAI** (`/v1/chat/completions`, `/v1/models`) and **Anthropic** (`/v1/messages`). Any non-empty API key works (e.g. `local-invram`), and the served model ID is listed at `GET /v1/models`.

### Hermes Agent (Nous Research)

Run `hermes model` → pick **Custom endpoint** → `http://127.0.0.1:8088/v1`, key `local-invram`, model ID from `/v1/models`.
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
- **Model:** auto-detected from `/v1/models`

### Cline / Roo Code / Continue / Cursor / OpenCode

Select **OpenAI Compatible**:
- **Base URL:** `http://127.0.0.1:8088/v1`
- **API Key:** `local-invram`
- **Model ID:** listed at `/v1/models`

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
