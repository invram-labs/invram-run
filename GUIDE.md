# `invram-run` Setup Guide (`v0.2.17`)

License: **Non-Converting Free Local / Commercial Binary License** (free for single-GPU local, personal, research, and internal use; **Patent Pending** — see [LICENSE](LICENSE); commercial inquiries & enterprise licensing: `enterprise@invram.ai` · [https://invram.ai](https://invram.ai)).

## 1. Install & Check Your Hardware

```bash
# Pascal / Tesla P40 (sm_61) only — PyTorch 2.7+ dropped sm_61:
# pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

pip install -U invram-run && invram-run doctor
```

`invram-run doctor` checks your NVIDIA GPU (**Pascal `sm_61` through Blackwell `sm_120`**, Python `3.10–3.13`), VRAM, system RAM, HugePages, and compiled engine, then prints the recommended settings. Check for newer releases anytime via `invram-run update --check` (or upgrade via `invram-run update`).

Run the interactive 7-screen setup wizard to pick the matching model pack and verify `SHA256SUMS` + `Ed25519` signatures automatically:

```bash
invram-run setup
```

Or target a specific model pack directly:
- **DeepSeek-V4.1-Flash-1214 (`1× 96 GB` GPU, `748B` + `1M` ctx):** `invram-run setup --model InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB`
- **Qwen4-27B-Dense (`12 GB` GPU, Dense `27B` + `1M` ctx + MTP):** `invram-run setup --model InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M`
- **Muse-Glimmer-1.5-30B (`12 GB` GPU, Dense `30B` + `1M` ctx + Vision/Video):** `invram-run setup --model InVRAM-Labs/Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M`
- **Qwen4-35B-A3B (`12 GB` GPU, `1M` ctx, `50/50` strict AgentSmoke):** `invram-run setup --model InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M`
- **Qwen4-35B-A3B-Gauss8D-8GB-1M (`7.98 GiB`, `9.26 GB` single file, `108.4 tok/s`, `1M` host-RAM KV):** `invram-run setup --model InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-8GB-1M`

Inspect any local `.g8d` pack header + `config.json` parity before serving (zero pickle):
```bash
invram-run inspect ./qwen4-27b-12gb-1m
```

## 2. Start the Local Server & Offline Web Dashboard

Add `--open` to any `invram-run serve` command to auto-open the built-in **100% offline local Web Dashboard** (`http://127.0.0.1:8088/`) with live VRAM/`tok/s`/KV/prefix-hit telemetry (`GET /v1/invram/stats`), streaming chat/vision playground, JSON/Markdown export, GPU Park/Wake, and 1-click 7-client config snippets.

### DeepSeek-V4.1-Flash-1214 (`1× 96 GB` GPU — Full `1M` Context + `3× MTP`)
```bash
# v0.2.7+ automatically defaults DeepSeek-V4.1 to --max-seq-len 1048576 --kv-cache fp4 (895 MiB KV):
invram-run serve \
  --model ./deepseek-v41-maxcrush-96gb \
  --engram ram \
  --host 127.0.0.1 \
  --port 8088 \
  --open
```

### Qwen4-27B-Dense (`12 GB` GPU — Dense `27B` + `1M` Context)
```bash
hf download InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M --local-dir ./qwen4-27b-12gb-1m
invram-run serve \
  --model ./qwen4-27b-12gb-1m \
  --host 127.0.0.1 \
  --port 8088 \
  --open
```

### Muse-Glimmer-1.5-30B (`12 GB` GPU — Dense `30B` + Image/Video Vision)
```bash
pip install pillow
hf download InVRAM-Labs/Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M --local-dir ./muse-glimmer-12gb-1m
invram-run serve \
  --model ./muse-glimmer-12gb-1m \
  --host 127.0.0.1 \
  --port 8088 \
  --open
```

### Qwen4-35B-A3B (`12 GB` GPU — `1M` Context)
```bash
invram-run serve \
  --model ./qwen4-12gb-1m \
  --ram-budget auto \
  --loop-escape rollback \
  --park ram \
  --host 127.0.0.1 \
  --port 8088 \
  --open
```

### Qwen4-35B-A3B-Gauss8D-8GB-1M (`7.98 GiB` VRAM — Single File + `1M` Host-RAM KV)
```bash
hf download InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-8GB-1M --local-dir ./qwen4-8gb-1m
invram-run serve \
  --model ./qwen4-8gb-1m/Qwen4-35B-A3B-8GB-v1.2.g8d \
  --host 127.0.0.1 \
  --port 8088 \
  --open
```

<details>
<summary>Flags & tuning options (--open, --max-seq-len, --kv-cache, --engram, --park ram, --loop-escape, --no-think)</summary>

- **`--open` & Web Dashboard (`GET /`, `GET /v1/invram/stats`):** Auto-opens the 100% offline zero-egress WebUI in your default browser; polls `/health` and `/v1/invram/stats` locally for VRAM, throughput, active KV MiB, prefix-cache hits, and speculative decode multiplier.
- **Demand-Paged KV, Suffix Caching & Concurrent Request Safety (`v0.2.16–v0.2.17`):** Allocates KV cache pages lazily on demand (saving up to `1.32 GiB` of startup VRAM on long-context packs), accelerates repetitive multi-turn coding/edit loops automatically, and serializes simultaneous HTTP clients cleanly (both streaming SSE and `stream=false`) with safe `/health` & `/v1/invram/stats` handling.
- **`--max-seq-len` & `--kv-cache` (DeepSeek-V4.1):** Defaults to `--max-seq-len 1048576 --kv-cache fp4` (`895 MiB` bit-exact MLA KV, `94.02 GiB` total VRAM with all `43` layers + `3× MTP`). Pass `--max-seq-len 8192` if you prefer `93.15 GiB` VRAM.
- **`--engram ram|nvme|none`:** `ram` keeps the `24.32 GiB` crushed DeepSeek Engram in host RAM (`0 MiB` VRAM, recommended on `>= 48 GB` RAM); `nvme` streams from NVMe if `< 48 GB` RAM; `none` runs pure GPU-only (`90.7 GiB`).
- **`12 GB` vs. `16 GB+` GPUs (Qwen4):** Tiered KV activates automatically on `<= 14.5 GB` cards (`11.51 GiB` VRAM / `4.03 GiB` steady RAM at `~1M` on RTX 3060); pure-VRAM KV activates automatically on `>= 16 GB` cards.
- **`--park ram`:** Offloads Qwen4 weights to host RAM after `--park-idle-seconds` (default `300 s`, or via `POST /v1/invram/park`), dropping VRAM from `10.88 → 0.874 GiB` and waking in `1.53 s`. Vision sits at `0 MiB` VRAM when idle.
- **`--loop-escape rollback` (default when thinking is ON):** Catches runaway `<think>` loops (`--loop-cliff-tokens 4500`) and closes cleanly into the answer. Options: `off`, `soft`, `rollback`.
- **`--no-think`:** Disables thinking by default (or pass `chat_template_kwargs: {"enable_thinking": false}`, `reasoning_effort: "none"`, or Anthropic `thinking: {"type": "disabled"}` per request).
- **`--prefill-keep 1.0` (default):** Exact full-MoE prefill. Pass `--prefill-keep 0.40` for faster sparse prefill on Qwen4.
- **Penalties:** `--presence-penalty` (`[-2.0, 2.0]`) and `--repetition-penalty` (`> 0.0`, default `1.0`) work per request or as server defaults.

</details>

## 3. Connect Your App or Agent

Check that the server is up (and confirm `max_seq_len` / `kv_cache_dtype` before benchmarking):
```bash
curl -s http://127.0.0.1:8088/health
```

Your server exposes **OpenAI** (`/v1/chat/completions`, `/v1/models`) and **Anthropic** (`/v1/messages`). Any non-empty API key works (e.g. `local-invram`). Served model ID is listed at `GET /v1/models`.

### Hermes Agent (Nous Research)
Run `hermes model` → pick **Custom endpoint** → enter `http://127.0.0.1:8088/v1`, key `local-invram`, and the model ID from `/v1/models`.

Or put this in `~/.hermes/config.yaml`:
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
Pick **OpenAI Compatible** in settings:
- **Base URL:** `http://127.0.0.1:8088/v1`
- **API Key:** `local-invram`
- **Model ID:** listed at `/v1/models`

### Aider
```bash
OPENAI_API_BASE=http://127.0.0.1:8088/v1 OPENAI_API_KEY=local-invram \
  aider --model openai/qwen4-12gb-1m
```

### Python (`openai` SDK) & `curl`
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="local-invram")
resp = client.chat.completions.create(
    model="qwen4-12gb-1m",
    messages=[{"role": "user", "content": "Reply with OK"}],
    max_tokens=32,
)
print(resp.choices[0].message.content)
```

```bash
curl -s http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-12gb-1m",
    "messages": [{"role": "user", "content": "Reply with OK"}],
    "max_tokens": 32
  }'
```

### Claude Code (Anthropic `/v1/messages`)
```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8088
export ANTHROPIC_AUTH_TOKEN=local-invram
claude
```

## 4. Verified Live Silicon Numbers

### `DeepSeek-V4.1-Flash-1214` Max Crush (`1× 96 GB` RTX PRO 6000 · `v0.2.4+`, `--kv-cache fp4`)
- **Full `1M` Context (`1,048,576`) + `3× MTP` (`43` L):** `94.02 GiB` VRAM (`895 MiB` FP4 KV) · `46.7 s` boot · **`84.0–96.3 tok/s`** (`108 ms` warm TTFT)
- **`8K` Context + `3× MTP`:** `93.15 GiB` VRAM · **`81.6–99.3 tok/s`**
- **0-shot Evals:** `85.98%` HumanEval · `81.67%` MBPP · `73.0%` MMLU-Pro · `87.0%` GSM8K · `59.0%` MATH-500 · `92.0%` AgentSmoke-50 recount (`50/50` loop-free) · `100%` 32K needle recall

### `Qwen4-35B-A3B` (`1× 12 GB` Physical RTX 3060)
- **`8GB-v1.2` (`7.98 GiB` VRAM, `9.26 GB` single file, `0 MB` RAM overhead):** **`108.4 tok/s`** JSON · **`96.2 tok/s`** Code · `1,298.6 tok/s` prefill · `50/50` loop-free (`38/40` non-diff AgentSmoke)
- **`12GB-1M` (`v1.1.5`, `10.76 GiB` boot):** **`50/50` strict `AgentSmoke-50`** · **`58.1%` GPQA-Diamond** · `9.52` WT2-8K PPL · sustained `512`-tok decode `93.34 tok/s @ 8K` → `84.54 @ 128K` → `59.11 @ 502K` → **`41.61 tok/s @ ~1M (986K)`** (`11.51 GiB` VRAM, `4.03 GiB` steady RAM)
