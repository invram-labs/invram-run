# `invram-run` — Single-GPU Local Runner (`v0.2.21`)

License: **Non-Converting Free Local / Commercial Binary License** (free for local, personal, research, and internal single-GPU use; **Patent Pending** — see [LICENSE](LICENSE); commercial hosting & enterprise licensing: `enterprise@invram.ai` · [https://invram.ai](https://invram.ai)).

Run frontier Dense and MoE models 100% in VRAM on a single NVIDIA GPU (**Pascal `sm_61` through Blackwell `sm_120`**, Python `3.10–3.13`) — from `Qwen4-27B-Dense` (Dense 27B + 1M context + MTP + optional `0 MiB`-VRAM Coding Engram), `Muse-Glimmer-1.5-30B` (Dense 30B + 1M context + on-demand Image & Video vision), `Qwen4-35B-A3B` (`8–12 GB`), and `Mistral 5 Nano` (`95B-A7B` + on-demand Vision on `1× 24 GB`) up to **`DeepSeek-V4.1-Flash-1214` (`748B`) + full `1M` context + `3× MTP` on one `96 GB` GPU**, with zero CPU MoE offloading and no account or license key required.

## Supported Single-GPU Releases

| Model Pack | GPU VRAM | Target Hardware | Highlights |
| :--- | :---: | :--- | :--- |
| **[`InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M)** | **`11.15–11.35 GiB`** | `12 GB+` GPUs (`RTX 3060 / 4070 / 4090 / 5090`) | Dense `27B` + `1M` context + embedded lossless MTP (`13.91 GiB` single file, `0 MB` RAM overhead) · `100%` HumanEval-32 · `45/50` strict (`48/50` recount) AgentSmoke-50 · `16/16` real-world debug |
| **[`InVRAM-Labs/Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M`](https://huggingface.co/InVRAM-Labs/Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M)** | **`9.17–11.30 GiB`** | `12 GB+` GPUs (`RTX 3060 / 4070 / 4090 / 5090`) | Dense `30B` + `1M` context (`FP4` KV) + `DFlash-2` + optional `0 MiB`-idle Image & Video vision · `34–49.9 tok/s` on RTX 3060 `12GB` |
| **[`InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB`](https://huggingface.co/InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB)** | **`91.5–94.0 GiB`** | `1× 96 GB` GPU (`RTX PRO 6000`) | All `552B` MoE experts + `3× MTP` + **FULL `1M` context (`895 MiB` FP4 KV)** · `84–99.3 tok/s` (`96.3 tok/s` live clip) · `85.98%` HumanEval |
| **[`InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M`](https://huggingface.co/InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M)** (`v1.1.5`) | **`10.76 GiB`** | `12–16 GB` GPUs (`RTX 3060 / 4070 / V100 / P40`) | `50/50` strict `AgentSmoke-50` · `58.1%` GPQA-Diamond · **FULL `1M` context in `12 GB` VRAM** (`41.6–93.3 tok/s` on RTX 3060) |
| **[`InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-8GB-1M`](https://huggingface.co/InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-8GB-1M)** | **`7.98 GiB`** | `12 GB` GPUs (`~4 GiB` headroom) / `8 GB` headless | `9.26 GB` single file, `0 MB` Engram, `1M` context via tiered host CPU RAM KV · **`108.4 tok/s`** JSON / `96.2 tok/s` Code (`RTX 3060`) |

## Quickstart (`<60s`)

**Fastest install (recommended — avoids silent 60s `pip` wheel unpack delays):**
```bash
uv pip install -U invram-run && invram-run setup
```

**Standard `pip` fallback:**
```bash
pip install -U invram-run && invram-run setup
```

`invram-run` bundles `hf-xet`, `huggingface-hub`, `pillow`, and `mistral-common` automatically (no extra install required). `invram-run setup` opens a clean 80-column-friendly 5-step interactive wizard (`● ○ ○ ○ ○`) that detects your GPU/RAM/disk, tags compatible packs with your GPU chip (`[Fits your 4060]`), previews live model details as you arrow up/down, offers a **1-keypress Quick Start** (or `[c]` to customize **Universal Engram Size** `None / Compact / Full` and **Storage** `RAM pinned / NVMe SSD mmap`), creates a **Desktop Icon / App Launcher** (Linux/Windows/macOS), and saves your profile so you never have to memorize CLI flags:

```bash
# Launch your saved model and open the offline Web Dashboard in 1 command (or double-click the InVRAM Desktop Icon):
invram-run launch
```

### 2-Command Direct Serve Quickstarts (`v0.2.20`)

**A. `Qwen4-27B` (`12 GB` GPU · `1M` Context + Optional `1.9 GB` Coding Engram at `0 MiB` GPU VRAM):**
```bash
hf download InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M --local-dir ./qwen4-27b-12gb-1m
invram-run serve --model ./qwen4-27b-12gb-1m --engram ram --engram-size auto --port 8088 --open
```

**B. `Mistral 5 Nano` (`95.2B-A7B` MoE + Vision · `1× 24 GB` GPU, `0.0 MiB` idle Vision):**
```bash
hf download InVRAM-Labs/Mistral-5-Nano-95B-A7B-Gauss8D-24GB --local-dir ./mistral5-nano-24gb
invram-run serve --model ./mistral5-nano-24gb --port 8088 --open
```

> **Universal Engram Size + Storage Switch (`v0.2.20`):** Any Engram-capable pack supports `--engram-size {auto,none,compact,full}` paired with `--engram {auto,ram,nvme,none}` (`ram` pins the knowledge table in host RAM for fastest lookups; `nvme` streams via SSD mmap for minimal host RAM; `0 MiB` GPU VRAM in both modes). Running `invram-run serve --model <dir>` interactively in a terminal lets you pick both from clean 80-column cards.

> **Pascal / Tesla P40 (`sm_61`) Note:** PyTorch `2.7+` dropped `sm_61`, so install PyTorch `2.6.0` (`cu124` or `cu121`) first:
> `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 && pip install -U invram-run`

### Direct Serve Examples

**1. `DeepSeek-V4.1-Flash-1214` (`1× 96 GB` GPU · FULL `1M` Context + `3× MTP`):**
```bash
invram-run setup --model InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB
# `v0.2.7+` defaults DeepSeek-V4.1 `setup`/`serve` to --max-seq-len 1048576 (1M) + --kv-cache fp4 (895 MiB):
invram-run serve \
  --model ./deepseek-v41-maxcrush-96gb \
  --engram ram \
  --port 8088
```
Verify `"max_seq_len": 1048576` and `"kv_cache_dtype": "fp4"` via `curl -sf http://127.0.0.1:8088/health` before benchmarking (pass `--max-seq-len 8192` if you prefer `93.15 GiB` VRAM instead of `94.02 GiB`).

**2. `Qwen4-35B-A3B` (`12 GB` GPU · `1M` Context):**
```bash
hf download InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M --local-dir ./qwen4-12gb-1m
invram-run serve \
  --model ./qwen4-12gb-1m \
  --ram-budget auto \
  --loop-escape rollback \
  --park ram \
  --port 8088
```

**3. `Qwen4-27B-Dense-Gauss8D-12GB-1M` (`11.28 GiB` @ `1M` ctx · Dense `27B` + MTP):**
```bash
hf download InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M --local-dir ./qwen4-27b-12gb-1m
invram-run serve --model ./qwen4-27b-12gb-1m --port 8088 --open
```

**4. `Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M` (`9.17–11.30 GiB` · Dense `30B` + Image/Video Vision):**
```bash
hf download InVRAM-Labs/Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M --local-dir ./muse-glimmer-12gb-1m
invram-run serve --model ./muse-glimmer-12gb-1m --port 8088 --open
```

**5. `Qwen4-35B-A3B-Gauss8D-8GB-1M` (`7.98 GiB` weights · `108.4 tok/s` · `1M` ctx via host CPU RAM KV):**
```bash
hf download InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-8GB-1M --local-dir ./qwen4-8gb-1m
invram-run serve --model ./qwen4-8gb-1m/Qwen4-35B-A3B-8GB-v1.2.g8d --port 8088 --open
```

The server listens at `http://127.0.0.1:8088` and serves:
- **100% Offline Local Web Dashboard** at `http://127.0.0.1:8088/` (pass `--open` to auto-launch in your browser; live VRAM, `tok/s`, KV cache MiB, prefix-hit, and speculative decode telemetry via `GET /v1/invram/stats`, streaming playground with JSON/Markdown export, GPU Park/Wake, and 1-click 7-client config snippets — zero CDNs, zero telemetry).
- **OpenAI** (`/v1/chat/completions`, `/v1/models`) and **Anthropic** (`/v1/messages`) SSE APIs. Any non-empty API key works (e.g. `local-invram`).
- **Self-Update Check:** Run `invram-run update --check` or `invram-run update` anytime to check/upgrade cleanly from PyPI.

<details>
<summary>Connect Hermes, Open WebUI, Cline / Roo Code, Aider, Cursor, Claude Code, or Python</summary>

### Hermes Agent (Nous Research)
Run `hermes model` → pick **Custom endpoint** → enter `http://127.0.0.1:8088/v1`, key `local-invram`, and the model ID shown by `GET /v1/models`.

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

### Python (`openai` SDK)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="local-invram")
resp = client.chat.completions.create(
    model="qwen4-12gb-1m",
    messages=[{"role": "user", "content": "Write a Python LRU cache."}],
)
print(resp.choices[0].message.content)
```

### Claude Code (native Anthropic endpoint)
```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8088 ANTHROPIC_AUTH_TOKEN=local-invram claude
```

</details>

<details>
<summary>What's new in v0.2.4–v0.2.21 (Transformers 5.27+ Long-Prompt Fix, Universal Engram Switch, TUI Polish, Mistral 5 Nano Core Tokenizer & Offline WebUI)</summary>

- **`v0.2.21` `transformers>=5.27` Long-Prompt Reliability Fix:** Fixes a chunked-prefill attention-mask compatibility issue on `transformers 5.27.1+` affecting prompts longer than 128 tokens across sparse long-context models (`Qwen4-27B`, `Qwen4-35B`, `Muse-Glimmer-1.5`).

- **`v0.2.20` Universal Engram Switch, TUI Polish & Core Mistral 5 Support:** Adds the **Universal Engram Size (`none` | `compact` | `full`) + Storage (`ram` pinned host memory vs `nvme` SSD mmap)** switch uniformly across `invram-run setup`, `invram-run serve`, and `invram-run launch` (`0 MiB` GPU VRAM), adds optional Coding Engram bridge support for Dense `Qwen4-27B`, promotes `mistral-common>=1.5.0` to core dependencies with fail-fast `tekken.json` validation, improves Volta/Turing prefill throughput and 24 GB desktop headroom for `Mistral 5 Nano`, and adds 5-step TUI dots (`● ○ ○ ○ ○`), GPU-chip fit badges (`[Fits your 4060]`), a direct `[c]` Quick-Start hotkey, and a Rich boot spinner on `serve`.

- **`v0.2.19` First-Class Install, Desktop Launcher & 80-Column TUI Overhaul:** Adds `invram-run launch` + cross-platform Desktop Icon / App Launcher (Linux `.desktop` + SVG icon, Windows `.lnk`/`.bat`, macOS `InVRAM.app`), replaces clipped model lists with an 80-column-verified interactive selector + live word-wrapped model details card, adds 1-keypress **Quick Start with Recommended Defaults** + plain-English Customize prompts, bundles missing tokenizer/grammar runtime dependencies, and hardens 8 GB desktop GPU memory headroom.

- **`v0.2.17` Concurrent Request Safety & Endpoint Stability:** Serializes concurrent HTTP requests cleanly on single-slot local runtimes (zero KV/state corruption across simultaneous clients), guards `/health` & `/v1/invram/stats` when vision is inactive (`None`), and hardens non-streaming (`stream=false`) completions and eager fallback paths.
- **`v0.2.16` Demand-Paged KV (`-1.32 GiB` Boot VRAM) & Coding-Agent Suffix Caching:** Grows KV cache pages on demand instead of pre-allocating full long-context slabs at startup (reclaiming up to `1.32 GiB` of boot VRAM for cleaner desktop headroom) and adds multi-turn coding-agent suffix caching for faster iterative edit/diff loops with zero logit bleed.
- **`v0.2.15` Live Telemetry, Export & Diagnostics:** `GET /v1/invram/stats` and the offline Web Dashboard now display live prefix-cache hit tokens, active KV cache MiB, speculative decode multiplier, and client-side JSON/Markdown chat export; `invram-run inspect` surfaces advisory `config.json` parity checks; fixed DeepSeek-V4.1 interactive `serve` TTY picker.
- **`v0.2.14` Built-in 100% Offline Local Web Dashboard & `invram-run update`:** `GET /` serves a zero-dependency local WebUI (`serve --open`) with strict zero-egress CSP, live VRAM/`tok/s`/context telemetry, streaming multimodal playground, GPU Park/Wake, and 1-click 7-client integration; added `invram-run update [--check] [--yes] [--json]`.
- **`v0.2.12–v0.2.13` 7-Screen TUI Wizard, 5 Live Models & Prefill Hardening:** Bundled `hf-xet` downloads, added `Qwen4-27B-Dense-Gauss8D-12GB-1M` and `Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M` (with on-demand `0 MiB`-idle Vision/Video), auto-healed Engram config mismatches, and hardened 4K/16K chunked prefill.
- **`v0.2.7` Default `1M` (`1,048,576`) context for DeepSeek-V4.1:** `invram-run setup` and `invram-run serve` now automatically default `--max-seq-len 1048576` alongside `--kv-cache fp4` (`895 MiB` KV) whenever serving a DeepSeek-V4.1 pack (other models remain `8192`).
- **`v0.2.6` Pascal (`sm_61` / Tesla P40) support:** Added `sm_61` compatibility alongside `sm_70–sm_120` (use `torch==2.6.0` `cu124`/`cu121` on Pascal since PyTorch `2.7+` dropped `sm_61`).
- **`v0.2.5` 3-model hardware-aware `setup` wizard:** Automatically recommends `Qwen4-8GB-v1.2`, `Qwen4-12GB-1M`, or `DeepSeek-V4.1-Flash-1214-MaxCrush-96GB` based on detected VRAM and verifies `SHA256SUMS` + `SHA256SUMS.sig` (`Ed25519`).
- **`v0.2.4` Full `1M` (`1,048,576`) context + `3× MTP` on 1× `96 GB` GPU:** Default `--kv-cache fp4` packs bit-exact DeepSeek-V4.1 MLA KV latents into `895 MiB` at `1M` context (`94.02 GiB` total VRAM, `84–99.3 tok/s`).
- **`--park ram`:** Offloads Qwen4 weights into host RAM when idle (or via `POST /v1/invram/park`), dropping GPU VRAM from `10.88 → 0.874 GiB` and waking in `1.53 s`.
- **`--loop-escape rollback`:** ON by default when thinking is enabled; breaks stalled `<think>` loops without turning thinking off.
- **`--no-think`:** Turns thinking off by default (thinking is **ON** by default).
- **`--prefill-keep 1.0` (default):** Exact full-MoE prefill; pass `--prefill-keep 0.40` for faster sparse prefill on Qwen4.
- **Docker / WSL2:**
  ```bash
  docker build -t invram-run:latest .
  docker run --rm --gpus all -p 8088:8088 -v /path/to/models:/models invram-run:latest \
      serve --model /models/qwen4-12gb-1m --loop-escape rollback --park ram --host 0.0.0.0 --port 8088
  ```

</details>

## Verified Live Silicon Receipts

### `DeepSeek-V4.1-Flash-1214` Max Crush (`1× 96 GB` RTX PRO 6000 · `v0.2.4+`, `--kv-cache fp4`)
- **Full `1M` Context (`1,048,576`) + `3× MTP` (`43` layers):** `94.02 GiB` VRAM (`895 MiB` FP4 KV) · `46.7 s` boot · **`84.0–96.3 tok/s`** (`108 ms` warm TTFT)
- **`8K` Context + `3× MTP`:** `93.15 GiB` VRAM · **`81.6–99.3 tok/s`**
- **0-shot Evals:** `85.98%` HumanEval · `81.67%` MBPP · `73.0%` MMLU-Pro · `87.0%` GSM8K · `59.0%` MATH-500 · `92.0%` AgentSmoke-50 recount (`50/50` loop-free) · `100%` 32K needle recall.

### `Qwen4-27B-Dense-12GB-1M` (`1× 12 GB` VRAM Budget · Single File `.g8d`, `0 MB` RAM Overhead)
- **Quality:** `100.0%` (`32/32`) HumanEval-32 · `45/50` (`90.0%`) strict / `48/50` (`96.0%`) recount AgentSmoke-50 (`10/10` JSON tool-call, `10/10` stop hygiene, `10/10` multi-turn) · `32/40` (`80.0%`) GSM8K-40 · `12/12` (`100%`) NIAH (`8K/16K/32K`) · `16/16` real-world debug checks (`0` loops) · `6.239` WT2-8K PPL.
- **Footprint & Throughput:** `11.28 GiB` alloc / `11.31 GiB` peak at full **`1M` (`1,048,576`) context** · `105.70 tok/s` Code / `87.24 tok/s` JSON / `76.13 tok/s` Prose (lossless MTP on RTX PRO 6000 inside `11.35 GiB` VRAM; consumer 12 GB cards scale with memory bandwidth).

### `Muse-Glimmer-1.5-30B-12GB-1M` (`1× 12 GB` Physical RTX 3060, `115W` P2)
- **Multimodal + Text:** `44.37–49.88 tok/s` Image Q&A (`0.69–0.75s` encode, `9.95 GiB` peak) · `23.11 tok/s` 10-frame Video Q&A (`0.0 MiB` idle vision VRAM) · `45.63 tok/s` Math / `33.97–39.04 tok/s` Code · `98.0%` GSM8K-50 · `90.0%` HumanEval-40 · `20/20` ToolCall-20 · `11.30 GiB` alloc at full `1M` context.

### `Qwen4-35B-A3B` (`1× 12 GB` Physical RTX 3060)
- **`8GB-v1.2` (`7.98 GiB` VRAM, `9.26 GB` single file, `0 MB` RAM overhead):** **`108.4 tok/s`** JSON · **`96.2 tok/s`** Code · `1,298.6 tok/s` prefill · `50/50` loop-free (`38/40` non-diff AgentSmoke).
- **`12GB-1M` (`v1.1.5`, `10.76 GiB` boot):** **`50/50` strict `AgentSmoke-50`** · **`58.1%` GPQA-Diamond** · `9.52` WT2-8K PPL · sustained `512`-tok decode from `93.34 tok/s @ 8K` to **`41.61 tok/s @ ~1M (986K)`** (`11.51 GiB` VRAM, `4.03 GiB` steady RAM).

## Package Layout (`Non-Converting Free Local / Commercial Binary`)

- **Readable Python files:** `invram_run/cli.py`, `invram_run/catalog.py`, `invram_run/launcher.py`, `invram_run/setup_wizard.py`, `invram_run/tui.py`, `invram_run/webui.py`, `invram_run/server.py`, `invram_run/doctor.py`, and `invram_run/tool_parser.py` ship as plain `.py` source inside every wheel so you can read the CLI/TUI, Desktop Launcher, offline Web Dashboard, HTTP/SSE server, and confirm zero telemetry yourself.
- **Compiled GPU engine:** `invram_run/_engine/` bundles precompiled native `.so` extensions (`manylinux_2_28_x86_64`, Python `3.10–3.13`) for NVIDIA `sm_61`–`sm_120`.

## Agent-Guided Setup

Paste into **Hermes, Claude Code, Cursor, Codex, or ChatGPT**:

> Follow the setup guide at `https://raw.githubusercontent.com/invram-labs/invram-run/main/AGENT_INSTALL.md` to install `invram-run` (`v0.2.17+`) and set up Qwen4-35B (8GB or 12GB-1M), Qwen4-27B-Dense (12GB-1M), Muse-Glimmer-1.5-30B (12GB-1M + Vision/Video), or DeepSeek-V4.1-Flash-1214 (96GB) on this machine. Ask me my preferred model and options before starting the server.

More detail: [AGENT_INSTALL.md](AGENT_INSTALL.md) · [GUIDE.md](GUIDE.md) · [SKILL.md](SKILL.md).
