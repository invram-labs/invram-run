# `invram-run` Setup Guide (`v0.2.2`)

License: **Non-Converting Free Local / Commercial Binary License** (free for single-GPU local, personal, research, and internal use; **Patent Pending** — see [LICENSE](LICENSE); commercial inquiries & enterprise licensing: `enterprise@invram.ai` · [https://invram.ai](https://invram.ai)).

## 1. Install & Check Your Hardware

```bash
pip install -U invram-run && invram-run doctor
```

`invram-run doctor` checks your NVIDIA GPU (`sm_70`–`sm_120`), VRAM, system RAM, HugePages, `transformers>=5.26.0`, and compiled engine, then prints the recommended settings.

Download the `v1.1` single-file checkpoint (`12.01 GB`, zero Engram sidecar, zero Python `pickle`) and inspect it:

```bash
hf download InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M --local-dir ./qwen4-12gb-1m
invram-run inspect ./qwen4-12gb-1m
```

*(Need the older `v1.0` pack with the Engram sidecar? Add `--revision v1.0` to `hf download`.)*

## 2. Start the Local Server

```bash
invram-run serve \
  --model ./qwen4-12gb-1m \
  --ram-budget auto \
  --loop-escape rollback \
  --park ram \
  --host 127.0.0.1 \
  --port 8088
```

<details>
<summary>Flags & tuning options (--park ram, --loop-escape, --no-think, --prefill-keep)</summary>

- **Zero-Engram auto-detect:** `v0.2.1` detects single-file `v1.1` checkpoints automatically (`10.84 GiB` VRAM / `2.66 GiB VmRSS` at boot; `--no-engram` forces it explicitly).
- **`12 GB` vs. `16 GB+` GPUs:** Tiered `K4V4` KV activates automatically on `<= 14.5 GB` cards (`11.51 GiB` VRAM / `14.52 GiB VmHWM` at `~1M` on an RTX 3060); pure-VRAM KV activates automatically on `>= 16 GB` cards.
- **`--park ram`:** Offloads weights to host RAM after `--park-idle-seconds` (default `300 s`, or via `POST /v1/invram/park`), dropping VRAM from `10.88 → 0.874 GiB` (`5.1–5.8 s`) and waking in `1.53 s` (`0.000 GiB` drift). Vision sits at `0 MiB` VRAM when idle.
- **`--loop-escape rollback` (default when thinking is ON):** Catches runaway `<think>` loops (`--loop-cliff-tokens 4500`) and closes cleanly into the answer. Options: `off`, `soft`, `rollback`.
- **`--no-think`:** Disables thinking by default (or send `chat_template_kwargs: {"enable_thinking": false}`, `reasoning_effort: "none"`, or Anthropic `thinking: {"type": "disabled"}` per request).
- **`--prefill-keep 1.0` (default):** Exact full-MoE prefill. Pass `--prefill-keep 0.40` for faster sparse prefill.
- **Penalties:** `--presence-penalty` (`[-2.0, 2.0]`) and `--repetition-penalty` (`> 0.0`, default `1.0`) work per request or as server defaults.

</details>

## 3. Connect Your App or Agent

Check that the server is up:
```bash
curl -s http://127.0.0.1:8088/health
```

Your server exposes **OpenAI** (`/v1/chat/completions`, `/v1/models`) and **Anthropic** (`/v1/messages`). Any non-empty API key works (e.g. `local-invram`). Model ID defaults to the folder name (`qwen4-12gb-1m`).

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

## 4. Real `RTX 3060 12 GB` Numbers (`v1.1` + `v0.2.1`)

| Context (`prompt_tokens`) | Prefill (`tok/s`) | **512-Tok Decode (`v0.2.1`)** | `nvidia-smi` VRAM | Steady RAM (`VmRSS`) | Peak RAM (`VmHWM`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`8K`** (`7,989`) | `1,194.5` (`6.69 s`) | **`93.34 tok/s`** (`+31%`) | `11.15 GiB` | `3.65 GiB` | `3.65 GiB` |
| **`32K`** (`32,104`) | `1,039.6` (`30.88 s`) | **`78.67 tok/s`** (`+53%`) | `11.35 GiB` | `3.86 GiB` | `3.86 GiB` |
| **`128K`** (`128,564`) | `908.1` | **`84.54 tok/s`** (`+50%`) | `11.33 GiB` | `3.65 GiB` | `5.12 GiB` |
| **`256K`** (`257,195`) | `774.9` | **`57.28 tok/s`** (`+18%`) | `11.31 GiB` | `3.70 GiB` | `6.50 GiB` |
| **`502K`** (`493,098`) | `651.1` | **`59.11 tok/s`** (`+32%`) | `11.36 GiB` | `3.86 GiB` | `9.09 GiB` |
| **`~1M`** (`986,316`) | `526.9` (`31.2 min`) | **`41.61 tok/s`** (`12.28 s`) | **`11.51 GiB`** | **`4.03 GiB`** | **`14.52 GiB`** |

- **Short 5-workload decode (`3060`, `11.04 GiB` VRAM):** `config_edit` `134.8` · `json` `110.3` · `math` `95.6` · `code` `84.7` · `prose` `57.6 tok/s`.
- **Quality (`v1.1`):** `WT2-8K` KLD `0.347` (`-39%`), Conf Flips `2.68%` (`-41%`) · Mid-Run Spec-Change Coding `20/21` (`95.2%`) · `MBPP-Exec` `81.67%` (beats BF16 `80.0%`) · `HumanEval / HE+` `87.2% / 79.3%` · `AgentSmoke-50` `94.0%` recount (`50/50` loop-free) · `GPQA-Diamond` `59.1%` raw → `68.2%` rollback · `LiveCodeBench v6` `37.1%` raw → `40.0%` rollback · `AIME-25` `10/30` (`33.3%`, hard ceiling).
