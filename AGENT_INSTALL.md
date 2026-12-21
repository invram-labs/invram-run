# `invram-run` — Interactive Agent-Guided Setup Guide (`v0.2.17+`)

License: **Non-Converting Free Local / Commercial Binary License** (**Patent Pending** — see [LICENSE](LICENSE); free for single-GPU local/personal/research/internal use; commercial inquiries: `enterprise@invram.ai` · [https://invram.ai](https://invram.ai)).

> **For Coding Agents (Claude Code, Cursor, Codex, Hermes, Antigravity, ChatGPT):**
> Follow the steps below to inspect this machine, let the user choose between **Qwen4-35B-A3B (`8GB-1M` or `12GB-1M`)**, **Qwen4-27B-Dense (`12GB-1M`)**, **Muse-Glimmer-1.5-30B (`12GB-1M` + optional Image/Video vision)**, and **DeepSeek-V4.1-Flash-1214 (`96GB` Max Crush)**, install `invram-run` (`v0.2.17+`), download and verify signed weights, start the local OpenAI + Anthropic inference server (with concurrent request safety, built-in 100% offline Web Dashboard at `GET /`, demand-paged KV `-1.32 GiB` boot savings, and coding-agent suffix caching), and verify `/health` + `/v1/invram/stats` end-to-end. **Always ask the user their preferred model and options in Step 2 before downloading weights or starting the server.**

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
  - **`8–12 GB` VRAM:** `InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-8GB-1M` (`7.98 GiB` VRAM weights, `9.26 GB` disk, `0 MB` Engram; `1M` context spills cold KV to host CPU RAM)
  - **`12–24 GB` VRAM (e.g. RTX 3060 / 4070 / V100 / Tesla P40):**
    - `InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M` (`10.76 GiB` VRAM, `~12 GB` Zero-Engram or `~23 GB` Full-Engram, full `1M` context)
    - `InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M` (`11.15–11.35 GiB` VRAM, `13.91 GiB` single file, `0 MB` RAM overhead, dense `27B` + MTP + `1M` context)
    - `InVRAM-Labs/Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M` (`9.17–11.30 GiB` VRAM, dense `30B` + `DFlash-2` + `1M` context + optional `0 MiB`-idle Image/Video vision sidecar)
  - **`96 GB` VRAM (e.g. RTX PRO 6000):** `InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB` (`91.5–94.0 GiB` VRAM, `~95 GB` disk GPU-only or `~120 GB` w/ `24.3 GiB` RAM Engram, full `1M` context)
- **Pascal / Tesla P40 (`sm_61`) PyTorch Requirement:** PyTorch `2.7+` dropped `sm_61`. If `nvidia-smi` reports a Pascal GPU (`P40`, `P100`, `GTX 1080 Ti`, `Titan Xp`), install `torch==2.6.0` (`cu124` or `cu121`) before installing `invram-run`.

---

## Step 2 — Ask the User Their Preferred Model & Options

Before installing or downloading weights, ask the user to choose (or accept the hardware-matched default):

1. **Model pack:**
   - `InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-8GB-1M` (`7.98 GiB` VRAM weights, `108 tok/s` on RTX 3060, `0 MB` Engram, `1M` ctx via host CPU RAM KV)
   - `InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M` (`10.76 GiB` VRAM, `50/50` strict AgentSmoke, `1M` ctx — Full-Engram for `32+ GB` RAM or Zero-Engram single file for `16 GB` RAM)
   - `InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M` (`11.15–11.35 GiB` VRAM, `13.91 GiB` single file, `100%` HumanEval-32, `1M` ctx, `0 MB` RAM overhead)
   - `InVRAM-Labs/Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M` (`9.17–11.30 GiB` VRAM, dense `30B` + `DFlash-2` + `1M` ctx + optional Image/Video vision sidecar)
   - `InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB` (`94.02 GiB` VRAM, `748B` MoE + `3× MTP` + `1M` ctx on `1× 96 GB` GPU — Engram mode: `ram` for `>=48 GB` RAM, `nvme` if `<48 GB` RAM, or `none` for pure GPU-only)
2. **Model download directory** (default: `./invram-models/<model-slug>`)
3. **Bind host & port** (default: `127.0.0.1:8088`)
4. **Context length (DeepSeek-V4.1-Flash-1214):**
   - **Full `1M` (`1,048,576`) context (Default in `v0.2.7+` on `96 GB` GPUs):** Automatically enabled with `--kv-cache fp4` (`895 MiB` bit-exact FP4 MLA KV cache, `94.02 GiB` total VRAM).
   - **Compact `8K` (`8192`):** Optional override via `--max-seq-len 8192` (`93.15 GiB` VRAM).
5. **Qwen4 desktop options:**
   - Thinking ON with `--loop-escape rollback` (default) vs `--no-think`
   - Idle GPU parking: `--park ram` (recommended on desktop `12 GB` GPUs) vs `--park none`
   - Host RAM budget: `--ram-budget auto` (default) or `--ram-budget 16g`
6. **Primary client to configure:** Claude Code (Anthropic `/v1/messages` SSE), Hermes, Cursor, Cline/Roo, Aider, Open WebUI, or Python SDK.

---

## Step 3 — Install `invram-run` (`v0.2.17+`) & Run `doctor`

Install inside a clean virtual environment (Python `3.10`–`3.13`). `invram-run>=0.2.12` bundles `hf-xet`, `huggingface-hub`, `rich`, and `questionary` automatically for fast multi-stream Hugging Face downloads:

```bash
pip install --upgrade pip
# Only for Pascal / Tesla P40 (sm_61):
# pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -U invram-run
# Add `pillow` if serving Muse-Glimmer-1.5-30B with Image/Video vision:
# pip install pillow
invram-run doctor --json
invram-run update --check --json
```

> Prebuilt `cp310`–`cp313` `manylinux_2_28_x86_64` wheels are published on PyPI and [GitHub Releases](https://github.com/invram-labs/invram-run/releases).

Verify `invram-run doctor --json` reports `"cuda_available": true` and `"compiled_engine_present": true`.

---

## Step 4 — Download & Verify Signed Weights

**Option A — Setup Wizard (Interactive TUI or Non-Interactive `--yes --json`):**
```bash
# Interactive arrow-key wizard:
invram-run setup
# Or non-interactive agent mode (aliases: qwen4-8gb, qwen4-12gb, qwen4-27b-12gb, muse-glimmer-12gb, deepseek-v4.1):
invram-run setup --repo qwen4-27b-12gb --yes --no-launch --json
```
`invram-run setup` uses bundled `hf-xet` for fast downloads and verifies `SHA256SUMS` (+ `Ed25519` signatures where provided) automatically.

**Option B — Direct `hf download`:**
```bash
# Pick ONE matching Step 2 (huggingface-hub + hf-xet are already installed with invram-run>=0.2.12):
hf download InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M --local-dir ./qwen4-27b-12gb-1m
# or:
hf download InVRAM-Labs/Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M --local-dir ./muse-glimmer-12gb-1m
# or:
hf download InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB --local-dir ./deepseek-v41-maxcrush-96gb
# or:
hf download InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M --local-dir ./qwen4-12gb-1m
# or:
hf download InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-8GB-1M --local-dir ./qwen4-8gb-1m
```

For `.g8d` packs, run `invram-run inspect <pack_dir_or_file.g8d> --json` to verify headers without pickle and check `"config_warnings": []` for `config.json` / Engram / vision parity.

---

## Step 5 — Start the Local Inference Server

Pass `--open` to auto-open the built-in 100% offline Web Dashboard at `http://127.0.0.1:8088/`.

### DeepSeek-V4.1-Flash-1214 (`1× 96 GB` GPU — Full `1M` Context)
> In `v0.2.7+`, `invram-run serve` automatically defaults to `--max-seq-len 1048576 --kv-cache fp4` (`895 MiB` KV) for DeepSeek-V4.1 packs.

```bash
invram-run serve \
  --model ./deepseek-v41-maxcrush-96gb \
  --engram ram \
  --host 127.0.0.1 \
  --port 8088
```

### Qwen4-27B-Dense (`12 GB` GPU — Dense `27B` + `1M` Context)
```bash
invram-run serve \
  --model ./qwen4-27b-12gb-1m \
  --host 127.0.0.1 \
  --port 8088
```

### Muse-Glimmer-1.5-30B (`12 GB` GPU — Dense `30B` + Image/Video Vision)
```bash
invram-run serve \
  --model ./muse-glimmer-12gb-1m \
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

### Qwen4-35B-A3B-Gauss8D-8GB-1M (`7.98 GiB` VRAM — Single File + `1M` Host-RAM KV)
```bash
invram-run serve \
  --model ./qwen4-8gb-1m/Qwen4-35B-A3B-8GB-v1.2.g8d \
  --host 127.0.0.1 \
  --port 8088
```

Verified CLI flags (`v0.2.17`):
```text
invram-run doctor [--json]
invram-run inspect <pack_dir_or_model_g8d> [--json]
invram-run update [--check] [--yes] [--json]
invram-run setup [--repo <hf_repo_or_alias>] [--yes | --non-interactive] [--engram auto|ram|nvme|none] [--json]
invram-run serve \
  --model <pack_dir_or_model_g8d> \
  [--model-name <served-id>] \
  [--host 127.0.0.1] \
  [--port 8088] \
  [--open] \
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

## Step 6 — Verify `/health`, `/v1/invram/stats` & Run a Live Smoke Check

```bash
curl -sf http://127.0.0.1:8088/health
curl -sf http://127.0.0.1:8088/v1/invram/stats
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
