# `invram-run` — Local Single-GPU Runner for `.g8d` Models (`v0.2.2`)

License: **Non-Converting Free Local / Commercial Binary License** (free for local, personal, research, and internal single-GPU use; **Patent Pending** — see [LICENSE](LICENSE); commercial hosting & enterprise licensing: `enterprise@invram.ai` · [https://invram.ai](https://invram.ai)).

Run 35B+ MoE `.g8d` models at up to `1M` context on a single consumer GPU (`12 GB` VRAM + `16 GB` system RAM, or all-VRAM `1M` on `16 GB+`), with no account or license key required.

## Quickstart

```bash
pip install -U invram-run && invram-run doctor
hf download InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M --local-dir ./qwen4-12gb-1m
invram-run serve \
  --model ./qwen4-12gb-1m \
  --ram-budget auto \
  --loop-escape rollback \
  --park ram \
  --port 8088
```

The server listens at `http://127.0.0.1:8088` and speaks both **OpenAI** (`/v1/chat/completions`, `/v1/models`) and **Anthropic** (`/v1/messages`). Any non-empty API key works (e.g. `local-invram`), and the model ID defaults to the folder name (`qwen4-12gb-1m`).

<details>
<summary>Connect Hermes, Open WebUI, Cline / Roo Code, Aider, Cursor, Claude Code, or Python</summary>

### Hermes Agent (Nous Research)
Run `hermes model` → pick **Custom endpoint** → enter `http://127.0.0.1:8088/v1`, key `local-invram`, model `qwen4-12gb-1m`.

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
- **Model:** auto-detected from `/v1/models` (`qwen4-12gb-1m`)

### Cline / Roo Code / Continue / Cursor / OpenCode
Pick **OpenAI Compatible** in settings:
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
<summary>What's inside v0.2.1 (flags, --park ram, --loop-escape, Docker/WSL2)</summary>

- **`v0.2.1` lossless speedups (`+31%` to `+53%` on `8K–502K`):** Faster long-context decode (`93.3 tok/s @ 8K`, `78.7 @ 32K`, `84.5 @ 128K`, `59.1 @ 502K`) on the same `12 GB` GPU with zero quality change.
- **Single-file zero-Engram auto-detect:** Loads `v1.1` single-file `.g8d` checkpoints (`12.01 GB`) automatically; also works with legacy `--revision v1.0` Engram packs.
- **`--park ram`:** Offloads weights into host RAM when idle (or via `POST /v1/invram/park`), dropping GPU VRAM from `10.88 → 0.874 GiB` (`5.1–5.8 s`) and waking in `1.53 s` (`0.000 GiB` drift across 2 cycles).
- **`--loop-escape rollback`:** ON by default when thinking is enabled; breaks stalled `<think>` loops without turning thinking off (`GPQA-Diamond` `59.1% → 68.2%`, `0` truncations; `LiveCodeBench v6` `37.1% → 40.0%`, `82/82` closed).
- **`--no-think`:** Turns thinking off by default (thinking is **ON** by default).
- **`--prefill-keep 1.0` (default):** Exact full-MoE prefill; pass `--prefill-keep 0.40` for faster sparse prefill.
- **CUDA support:** Precompiled kernels for NVIDIA `sm_70`–`sm_120` (V100 through RTX 5090), GPU-resident `INT4` sparse indexer, `0 MiB`-idle Vision, and native MTP + `SAM` speculative decode.
- **Docker / WSL2:**
  ```bash
  docker build -t invram-run:latest .
  docker run --rm --gpus all -p 8088:8088 -v /path/to/models:/models invram-run:latest \
      serve --model /models/qwen4-12gb-1m --loop-escape rollback --park ram --host 0.0.0.0 --port 8088
  ```

</details>

## Real `RTX 3060 12 GB` Numbers (`v1.1` + `v0.2.1`, Single `12.01 GB` File)

Sustained `512`-token Python code generation (`temp=0`, `invram-run v0.2.1`, fresh process per context length):

| Context (`prompt_tokens`) | Prefill (`tok/s`) | **512-Tok Decode (`v0.2.1`)** | `nvidia-smi` VRAM | Steady RAM (`VmRSS`) | Peak RAM (`VmHWM`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`8K`** (`7,989`) | `1,194.5` (`6.69 s`) | **`93.34 tok/s`** (`+31%`) | `11.15 GiB` | `3.65 GiB` | `3.65 GiB` |
| **`32K`** (`32,104`) | `1,039.6` (`30.88 s`) | **`78.67 tok/s`** (`+53%`) | `11.35 GiB` | `3.86 GiB` | `3.86 GiB` |
| **`128K`** (`128,564`) | `908.1` | **`84.54 tok/s`** (`+50%`) | `11.33 GiB` | `3.65 GiB` | `5.12 GiB` |
| **`256K`** (`257,195`) | `774.9` | **`57.28 tok/s`** (`+18%`) | `11.31 GiB` | `3.70 GiB` | `6.50 GiB` |
| **`502K`** (`493,098`) | `651.1` | **`59.11 tok/s`** (`+32%`) | `11.36 GiB` | `3.86 GiB` | `9.09 GiB` |
| **`~1M`** (`986,316`) | `526.9` (`31.2 min`) | **`41.61 tok/s`** (`12.28 s`) | **`11.51 GiB`** | **`4.03 GiB`** | **`14.52 GiB`** |

- **Cold boot & short 5-workload decode (`3060`, `v0.2.1`):** Boots in `10.84 GiB` VRAM / `2.66 GiB` RAM · `config_edit` `134.8` · `json` `110.3` · `math` `95.6` · `code` `84.7` · `prose` `57.6 tok/s` (`11.04 GiB` VRAM).
- **Quality (`v1.1`, raw JSONs in HF `receipts/v1.1/`):** `WT2-8K` KLD `0.347` (`-39%`), Conf Flips `2.68%` (`-41%`) · Mid-Run Spec-Change Coding (`33K–133K`) `20/21` (`95.2%`) · `MBPP-Exec` `81.67%` (beats BF16 `80.0%`) · `HumanEval / HE+` `87.2% / 79.3%` · `AgentSmoke-50` `94.0%` recount (`50/50` loop-free) · `GPQA-Diamond` `51.0% → 59.1%` raw → `68.2%` rollback · `LiveCodeBench v6` `37.1% → 40.0%` · `LongBench-v2 (V100, n=10)` `4/10 → 6/10` · `BABILong-64K (V100)` `4/12 → 5/12` · `AIME-25` `10/30` (`33.3%`, hard ceiling).

## Package Layout (`Non-Converting Free Local / Commercial Binary`)

- **Readable Python files:** `invram_run/cli.py`, `invram_run/server.py`, `invram_run/doctor.py`, and `invram_run/tool_parser.py` ship as plain `.py` source inside every wheel so you can read the CLI, HTTP/SSE server, and confirm zero telemetry yourself.
- **Compiled GPU engine:** `invram_run/_engine/` bundles precompiled native `.so` extensions (`manylinux_2_28_x86_64`, `GLIBC <= 2.14`) for NVIDIA `sm_70`–`sm_120`.

## Agent-Guided Setup

Paste into **Hermes, Claude Code, Cursor, Codex, or ChatGPT**:

> Follow the setup guide at `https://raw.githubusercontent.com/invram-labs/invram-run/main/AGENT_INSTALL.md` to install `invram-run` (`v0.2.1`) and `InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M` on this machine. Ask me my preferred options before starting the server.

More detail: [AGENT_INSTALL.md](AGENT_INSTALL.md) · [GUIDE.md](GUIDE.md) · [SKILL.md](SKILL.md).
