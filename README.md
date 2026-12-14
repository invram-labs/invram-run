# `invram-run` — Free Local Single-GPU `.g8d` Inference Runner (`v0.2.0`)

License: **Hybrid FSL-1.1-Apache-2.0** (free for local, personal, research, and internal business single-GPU inference; converts to Apache-2.0 after 2 years; commercial licensing & custom model compression: `chris@cjworkspace.com`).

Run 35B+ MoE `.g8d` checkpoints at **up to `1M` context** on a single consumer GPU (**`12 GB` VRAM + `16 GB` host RAM**, or pure-VRAM `1M` on `16 GB+`), with **zero signup and zero license key friction**:

- **Single-File Zero-Engram `v1.1` Support:** Auto-detects our flagship single-file `12.01 GB` [`Qwen4-35B-A3B-Gauss8D-12GB-1M`](https://huggingface.co/InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M) checkpoint (`0` Engram sidecar; backward-compatible with legacy `--revision v1.0` Engram packs).
- **AOT-Compiled CUDA Kernels (`sm_70`–`sm_120`):** Zero-Triton precompiled CUDA engine for `.g8d` (`v1.0` & `v1.1`), GPU-resident `INT4` sparse indexer, CUDA Graph decode, lossless native `K=4` MTP + `SAM` speculative decode, `0 MiB`-idle Vision, and optional `--prefill-keep 0.40` sparse MoE prefill (`1.0` exact default).
- **`--park ram` Idle GPU Parking:** Drops active GPU VRAM from `11.02 → 0.853 GiB` (`5.1–5.8 s`) when idle (or via `POST /v1/invram/park`) and wakes back to `10.90 GiB` in `1.53 s` (`0.000 GiB` drift across 2 verified cycles) so your GPU stays free for games and desktop workloads between turns.
- **`--loop-escape rollback` (Default when thinking is ON):** Detects and breaks `<think>` hesitation loops without disabling thinking (`GPQA-Diamond` `59.1% → 68.2%`, `0` truncations; `LiveCodeBench v6` `37.1% → 40.0%`, `82/82` closed).
- **Drop-In Coding Agent Server:** OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` SSE streaming (with `<tool_call>` + `<think>` + SSE `usage` telemetry) + `<think>`-strip-proof `PrefixHashRing` — point **Claude Code, Cursor, Codex, Hermes, or Antigravity** straight at `http://127.0.0.1:8088`.

## Quickstart (`<60s`)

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

- `--prefill-keep 1.0` is **ON by default** for 100% exact full-MoE prefill (pass `--prefill-keep 0.40` to opt into faster sparse MoE prefill).
- Pass `--no-think` (or per-request `chat_template_kwargs: {"enable_thinking": false}` / `reasoning_effort: "none"`) for snappy non-thinking mode. Thinking is **ON** by default.
- Need legacy `v1.0`? Pass `--revision v1.0` to `hf download`.

## Verified `v1.1` + `v0.2.0` Receipts (`InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M`)

### Physical `RTX 3060 12 GB` (Single `12.01 GB` File, Zero Engram)
- **Cold Boot:** `10.81 GiB` VRAM (`nvidia-smi`) · `2.65 GiB VmRSS`
- **Short 5-Workload Decode (`MTP K=4 + SAM`, `11.02 GiB` VRAM):** `config_edit` `135.2` · `json` `102.5` · `math` `96.2` · `code` `83.0` · `prose` `53.2 tok/s`
- **Sustained `512`-Token Code Decode Curve (`8K → ~1M`, `temp=0`, `MTP K=4 + SAM`, fresh subprocess per point):**

| Context (`prompt_tokens`) | Prefill (`tok/s`) | **512-Tok Decode** | `nvidia-smi` VRAM | `VmRSS` | `VmHWM` (Peak) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`8K`** (`7,989`) | `1,188.9` | **`71.29 tok/s`** | `11.06 GiB` | `3.71 GiB` | `3.71 GiB` |
| **`32K`** (`32,104`) | `1,032.2` | **`51.34 tok/s`** | `11.24 GiB` | `4.02 GiB` | `4.02 GiB` |
| **`128K`** (`128,564`) | `892.7` | **`56.33 tok/s`** | `11.24 GiB` | `3.74 GiB` | `5.07 GiB` |
| **`256K`** (`257,195`) | `760.4` | **`48.69 tok/s`** | `11.22 GiB` | `3.70 GiB` | `6.48 GiB` |
| **`502K`** (`493,098`) | `639.1` | **`44.78 tok/s`** | `11.22 GiB` | `3.77 GiB` | `9.05 GiB` |
| **`~1M`** (`986,316`) | `523.6` (`31.4 min`) | **`41.89 tok/s`** (`12.20 s`) | **`11.37 GiB`** | **`4.00 GiB`** | **`14.45 GiB`** |

- **Cold-Prefill Needle Recall:** `502,498` tok (`COBALT-9184`) PASS @ `44.46 tok/s` (`11.24 GiB` VRAM / `3.78 GiB VmRSS`); `1,005,016` tok (`ZENITH-6305`) PASS in `11.37 GiB` VRAM / `4.01 GiB VmRSS` (`28.32 tok/s` over `30` gen tok after `~32 min` cold prefill; test rig had `62.7 GB` system RAM).
- **2-Cycle `--park ram`:** `11.02 → 0.853 GiB` (`5.1–5.8 s`) → `10.90 GiB` (`1.53 s` wake, `0.000 GiB` drift).

### Quality & Coding (`v1.1`, Raw JSON Receipts in HF `receipts/v1.1/`)
- **Fidelity (`WT2-8K`):** PPL `9.98–10.24` · Full KLD **`0.347`** (`-39%` vs. `v1.0`) · Confident Flips (`p95`) **`2.68%`** (`-41%` vs. `v1.0`)
- **Coding & Agents:** Mid-Run Spec-Change Coding (`33K–133K`) **`20/21` (`95.2%`)** · `MBPP-Exec` **`81.67%`** (`49/60`, beats BF16 `80.0%`) · `HumanEval / HE+` **`87.2% / 79.3%`** · `AgentSmoke-50` **`94.0%`** recount (`50/50` loop-free) · `LiveCodeBench v6 (175)` `37.1%` raw → **`40.0%`** (`70/175`, `82/82` closed)
- **Reasoning & Long-Context:** `GPQA-Diamond (198)` `51.0%` (`v1.0`) → `59.1%` raw → **`68.2%` (`135/198`)** with `--loop-escape rollback` · `LongBench-v2 (n=10, V100)` `4/10 → 6/10` · `BABILong-64K (V100)` `4/12 → 5/12`
- **Honest Ceiling:** `AIME-25 (30/30)` = `10/30` (`33.3%`).

## Hybrid Open-Source / Compiled Layout (`FSL-1.1-Apache-2.0`)

- **Readable Python control plane:** `invram_run/cli.py`, `invram_run/server.py`, `invram_run/doctor.py`, and `invram_run/tool_parser.py` ship as auditable `.py` source inside every wheel so you can directly verify zero telemetry, network safety, and HTTP/SSE handling.
- **Compiled GPU inference engine:** `invram_run/_engine/` bundles stripped native `.so` extensions (`manylinux_2_28_x86_64`, `GLIBC <= 2.14`) — including the runtime loader, prefix cache, and AOT CUDA kernels (`sm_70`–`sm_120`).

## Agent-Guided Setup (`<60s`)

Paste this into **Claude Code, Cursor, Codex, Hermes, or Antigravity**:

> Follow the interactive setup guide at `https://raw.githubusercontent.com/invram-labs/invram-run/main/AGENT_INSTALL.md` to install `invram-run` (`v0.2.0`) and `InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M` on this machine. Ask me my preferred options before starting the server.

Or see [AGENT_INSTALL.md](AGENT_INSTALL.md), [GUIDE.md](GUIDE.md), or [SKILL.md](SKILL.md).

## Docker / WSL2

```bash
docker build -t invram-run:latest .
docker run --rm --gpus all -p 8088:8088 -v /path/to/models:/models invram-run:latest \
    serve --model /models/qwen4-12gb-1m --loop-escape rollback --park ram --host 0.0.0.0 --port 8088
```
