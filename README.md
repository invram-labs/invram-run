# `invram-run` — Free Local Single-GPU `.g8d` Inference Runner

License: **FSL-1.1-Apache-2.0** (free for local single-GPU inference; converts to Apache-2.0 after 2 years; commercial inquiries: `chris@cjworkspace.com`).

Run 35B+ MoE `.g8d` checkpoints at **up to 1,048,576 (1M) context** on a single consumer GPU (**12 GB VRAM + 16 GB DDR4**, or pure-VRAM 1M on **16 GB+**), with **zero signup and zero license key friction**:

- **AOT-Compiled CUDA Kernels:** Zero-Triton precompiled CUDA kernels (`sm_70`–`sm_120`) for Gauss8D MoE, W8A16 dense projections, Gated DeltaNet, 1H-ErrHwy, optional Pocket-Coalesced MoE prefill (`INT8` / `FP8`), CUDA Graph decode, and lossless native `K=4` MTP + `SAM` speculative decode.
- **Native 4-bit 1M Long-Context KV Engine:** Tiered HugePage Host DRAM **Native 4-bit `K4V4` KV** (`~0.18 GiB` Hot VRAM on 12 GB + `5.76 GB` Host RAM @ 1M; beats Alibaba's NVFP4 KV at 256K: `0.0639` vs `0.0835` KL).
- **Zero-VRAM HugePage `mmap` Engram:** `INT4` (`~10.5 GB` disk, `0.00 GB` VRAM) with hot-pin + Layer-0 -> Layer-2 async NVMe `pread` prefetch (and optional `INT8` CPU Engram).
- **Drop-In Coding Agent Server:** OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` SSE streaming (with `<tool_call>` + `<think>` + SSE `usage` telemetry) + `<think>`-strip-proof `PrefixHashRing` — point **Claude Code, Cursor, Codex, Hermes, or Antigravity** straight at `http://localhost:8088`.

## Quickstart (<60s)

```bash
pip install invram-run
invram-run doctor
hf download invram-labs/Qwen4-35B-A3B-Gauss8D-12GB-1M --local-dir ./qwen4-12gb
invram-run serve --model ./qwen4-12gb --ram-budget auto --presence-penalty 1.0 --port 8088
```

- `--prefill-keep 1.0` is **ON by default** for 100% exact full-MoE prefill (pass `--prefill-keep 0.40` to opt into Pocket-Coalesced MoE prefill).
- Pass `--no-think` (or per-request `chat_template_kwargs: {"enable_thinking": false}` / `reasoning_effort: "none"`) for snappy non-thinking mode.

## Verified Launch Benchmarks (`Qwen4-35B-A3B-Gauss8D-12GB-1M`)

### Physical RTX 3060 12 GB (`11.68 GiB` usable) + 16 GB RAM
- **Footprint:** `10.25 GiB` GPU weights (`0 MB` weight offload) · **`11.03 GiB` VRAM / `11.75 GiB` VmHWM @ 1,048,576 (1M) context**
- **Speed:** **`86.5 tok/s` FLAT @ 1M** · `71–121 tok/s` MTP+SAM · **`458 ms` warm `PrefixHashRing` TTFT** (`31.3x` faster than `14.4s` cold 16K repo)
- **Live HTTP Quality & Agent Receipts:** MBPP-Exec **`78.3%`** (`89.9 tok/s` live HTTP) · NoLiMa-32K **`95%` vis / `100%` incl. think** (`993 tok/s` prefill) · AgentSmoke50 **`90%` / `92%`** live HTTP · Claude Code `/v1/messages` + `tool_use` SSE **100% PASS**

### RTX 5090 32 GB
- **Speed:** **`148–269 tok/s`** (`203.1 tok/s` @ 1M) · **`4,713–5,928 tok/s`** cold prefill (`32K–514K`)
- **Head-to-Head B3 Race:** **`149.5 tok/s` @ `10.71 GiB`** vs `llama.cpp` ISTA `IQ2_S` `131.9 tok/s` @ `12.24 GiB` (**`1.13x` faster, `-1.53 GiB` smaller** — fits 12 GB where ISTA OOMs!)
- **Quality:** MBPP-Exec **`80.0%`** (ties `112.8 GB` BF16) · LCB v6 Easy **`97.7%`** (`79.2%` non-trunc overall) · GPQA-198 **`52.5%`** (`72.1%` non-trunc) · AIME25 **`33.3%`** (`58.8%` non-trunc) · NoLiMa-32K / 128K **`100%`**

## Hybrid Open-Source / Compiled Layout (`FSL-1.1-Apache-2.0`)

- **Readable Python control plane:** `invram_run/cli.py`, `invram_run/server.py`, `invram_run/doctor.py`, and `invram_run/tool_parser.py` ship as auditable `.py` source inside every wheel so you can directly verify zero telemetry, network safety, and HTTP/SSE handling.
- **Compiled GPU inference engine:** `invram_run/_engine/` bundles stripped native `.so` extensions (`manylinux_2_28_x86_64`, `GLIBC <= 2.14`) — including the runtime loader, prefix cache, and AOT CUDA kernels (`sm_70`–`sm_120`).

## Agent-Guided Setup (<60s)

Paste this into **Claude Code, Cursor, Codex, Hermes, or Antigravity**:

> Follow the interactive setup guide at `https://raw.githubusercontent.com/invram-labs/invram-run/main/AGENT_INSTALL.md` to install `invram-run` and `invram-labs/Qwen4-35B-A3B-Gauss8D-12GB-1M` on this machine. Ask me my preferred options before starting the server.

Or see [AGENT_INSTALL.md](AGENT_INSTALL.md) directly, or load [SKILL.md](SKILL.md) into your agent.

## Docker / WSL2

```bash
docker build -t invram-run:latest .
docker run --rm --gpus all -p 8088:8088 -v /path/to/models:/models invram-run:latest \
    serve --model /models/qwen4-12gb --presence-penalty 1.0 --host 0.0.0.0 --port 8088
```
