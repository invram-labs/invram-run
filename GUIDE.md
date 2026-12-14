# `invram-run` Quickstart Guide (`v0.2.0` — `<60s` Local Setup)

License: **Hybrid FSL-1.1-Apache-2.0** (free for single-GPU local, personal, research, and internal business inference; converts to Apache-2.0 after 2 years; commercial inquiries & custom compression: `chris@cjworkspace.com`).

## 1. Install & Verify Hardware

```bash
pip install -U invram-run && invram-run doctor
```

`invram-run doctor` checks CUDA GPU compute capability (`sm_70`–`sm_120`), VRAM, host RAM, Transparent HugePages (THP), `transformers>=5.26.0` (`qwen4_moe`) support, compiled engine availability, and prints the recommended memory tier.

Download the flagship `v1.1` single-file checkpoint (`12.01 GB`, zero Engram sidecar, zero Python `pickle` / `torch.load`) and inspect it safely:

```bash
hf download InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M --local-dir ./qwen4-12gb-1m
invram-run inspect ./qwen4-12gb-1m
```

*(Need legacy `v1.0` with the Engram sidecar? Add `--revision v1.0` to `hf download`.)*

## 2. Serve a Local `.g8d` Model Pack

### `12 GB` VRAM + `16 GB` Host RAM (e.g., Physical `RTX 3060 12 GB`)

```bash
invram-run serve \
  --model ./qwen4-12gb-1m \
  --ram-budget auto \
  --loop-escape rollback \
  --park ram \
  --host 127.0.0.1 \
  --port 8088
```

- **Zero-Engram Single-File Auto-Detect:** `v0.2.0` detects single-file `v1.1` `.g8d` checkpoints automatically (`10.81 GiB` VRAM / `2.65 GiB VmRSS` at cold boot; `--no-engram` forces zero-Engram mode explicitly). For legacy `v1.0` packs, `--ram-budget auto` pins hot `INT4` Engram rows and streams cold rows via async NVMe `pread`.
- **Native `4-bit` Tiered `K4V4` KV + GPU-Resident `INT4` Sparse Indexer:** Activates automatically on `<= 14.5 GB` GPUs so `~1M` (`986K`) sustained decode fits inside `11.37 GiB` VRAM and `14.45 GiB VmHWM` (`4.00 GiB VmRSS`) on a physical `RTX 3060 12 GB`.
- **`--park ram` (Idle GPU Parking):** Automatically offloads weights to host RAM after `--park-idle-seconds` (default `300 s`, or manually via `POST /v1/invram/park`), dropping VRAM from `11.02 → 0.853 GiB` (`5.1–5.8 s`) and waking back to `10.90 GiB` in `1.53 s` on the next request (`0.000 GiB` drift across 2 verified cycles). Vision sits at `0 MiB` VRAM when idle.

### `16 GB–32 GB+` VRAM (e.g., `RTX 4080 / 4090 / 5090 / PRO 6000`)

```bash
invram-run serve \
  --model ./qwen4-12gb-1m \
  --ram-budget auto \
  --loop-escape rollback \
  --host 127.0.0.1 \
  --port 8088
```

- Pure-VRAM KV path activates automatically on `>= 16 GB` GPUs.

### Loop-Escape & Thinking Controls (`--loop-escape`, `--no-think`, `--presence-penalty`)

- **`--loop-escape rollback` (default when thinking is ON):** Detects stalled `<think>` repetition loops (`--loop-cliff-tokens 4500`, auto-scaled when `max_tokens < 6000`) and cleanly recovers into the final answer without turning thinking off (`GPQA-Diamond` `59.1% → 68.2%`, `0` truncations; `LiveCodeBench v6` `37.1% → 40.0%`, `82/82` closed). Options: `off`, `soft`, `rollback`.
- **Disable thinking:** Pass `--no-think`, or per request via `chat_template_kwargs: {"enable_thinking": false}`, `reasoning_effort: "none"`, or Anthropic `thinking: {"type": "disabled"}`.
- **Penalties:** OpenAI-standard `presence_penalty` (`[-2.0, 2.0]`) and `repetition_penalty` (`> 0.0`, default `1.0`) work per request or via `--presence-penalty` / `--repetition-penalty`.

### MoE Prefill Keep Ratio (`--prefill-keep`)

- **Default (`--prefill-keep 1.0`):** 100% exact full-MoE prefill is ON by default (routes all prompt tokens through all top-k routed experts — best long-context recall).
- **Optional Sparse MoE Prefill (`--prefill-keep 0.40`):** Opt in to route low-salience filler through the shared expert (zero tokens dropped from DeltaNet/QSA/KV):

```bash
invram-run serve --model ./qwen4-12gb-1m --prefill-keep 0.40 --port 8088
```

## 3. Verified `v1.1` + `v0.2.0` Receipts (`InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M`)

### Physical `RTX 3060 12 GB` Sustained `512`-Token Code Decode Curve (`8K → ~1M`)

| Context (`prompt_tokens`) | Prefill (`tok/s`) | **512-Tok Decode** | `nvidia-smi` VRAM | `VmRSS` | `VmHWM` (Peak) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`8K`** (`7,989`) | `1,188.9` | **`71.29 tok/s`** | `11.06 GiB` | `3.71 GiB` | `3.71 GiB` |
| **`32K`** (`32,104`) | `1,032.2` | **`51.34 tok/s`** | `11.24 GiB` | `4.02 GiB` | `4.02 GiB` |
| **`128K`** (`128,564`) | `892.7` | **`56.33 tok/s`** | `11.24 GiB` | `3.74 GiB` | `5.07 GiB` |
| **`256K`** (`257,195`) | `760.4` | **`48.69 tok/s`** | `11.22 GiB` | `3.70 GiB` | `6.48 GiB` |
| **`502K`** (`493,098`) | `639.1` | **`44.78 tok/s`** | `11.22 GiB` | `3.77 GiB` | `9.05 GiB` |
| **`~1M`** (`986,316`) | `523.6` (`31.4 min`) | **`41.89 tok/s`** (`12.20 s`) | **`11.37 GiB`** | **`4.00 GiB`** | **`14.45 GiB`** |

- **Short 5-Workload Decode (`3060`, `MTP K=4 + SAM`, `11.02 GiB` VRAM):** `config_edit` `135.2` · `json` `102.5` · `math` `96.2` · `code` `83.0` · `prose` `53.2 tok/s`.
- **Quality & Coding (`v1.1`):** `WT2-8K` Full KLD `0.347` (`-39%`), Conf Flips `2.68%` (`-41%`) · Mid-Run Spec-Change Coding `20/21` (`95.2%`) · `MBPP-Exec` `81.67%` (beats BF16 `80.0%`) · `HumanEval / HE+` `87.2% / 79.3%` · `AgentSmoke-50` `94.0%` recount (`50/50` loop-free) · `GPQA-Diamond` `59.1%` raw → `68.2%` rollback · `LiveCodeBench v6` `37.1%` raw → `40.0%` rollback · `AIME-25` `10/30` (`33.3%`, honest ceiling).

## 4. Connect Coding Agents & Clients

Verify the server is healthy:

```bash
curl -s http://127.0.0.1:8088/health
```

### OpenAI-Compatible Clients (`curl`, Python `openai`, Cursor, Codex, Hermes, Antigravity)

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8088/v1
export OPENAI_API_KEY=local-invram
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

### Anthropic-Compatible Clients (Claude Code)

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8088
export ANTHROPIC_AUTH_TOKEN=local-invram
claude
```
