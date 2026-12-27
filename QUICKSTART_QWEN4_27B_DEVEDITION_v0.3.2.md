---
base_model: Qwen/Qwen3.8-27B
license: other
license_name: apache2-invram-binary
license_link: LICENSE
library_name: invram-run
tags:
  - invram-labs
  - invram-run
  - gauss8d
  - g8d
  - devedition
  - coder
  - quantization
  - dense
  - 1m-context
  - coding-agent
  - local-llm
  - single-gpu
pipeline_tag: text-generation
---

# InVRAM Labs™ · `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` (`invram-run v0.3.2` Native Quickstart)

[![Website: invram.ai](https://img.shields.io/badge/Website-invram.ai-10B981)](https://invram.ai)
[![Runner: invram-run v0.3.2 Zero-Python Linux (Patent Pending)](https://img.shields.io/badge/Runner-invram--run%20v0.3.2%20Zero--Python%20Linux%20%7C%20Patent%20Pending-38BDF8)](https://invram.ai)
[![Benchmark: agent-smoke-100 (Apache-2.0)](https://img.shields.io/badge/Benchmark-agent--smoke--100%20%7C%20Apache--2.0-brightgreen)](https://github.com/invram-labs/agent-smoke-100)

> **Enterprise / Production Fleet (`Crusher Pro™` — `Sculpted Guardrails`)?**
> Need stricter guardrails on PII, PHI, or regulatory compliance and looser guardrails on internal engineering pipelines? **`Crusher Pro™`** delivers **Sculpted Guardrails** — per-axis enterprise security policy calibration in minutes with zero retraining and zero accuracy drop, paired with `3×–10×` smaller multi-GPU footprints (`vLLM` `TP/EP/PP`) and air-gapped zero-retention processing with signed **Ed25519 Purge Attestation**.
> **→ [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai)**

---

## Overview — Single-GPU `27B` Dense Coding Specialist on Zero-Python `invram-run v0.3.2`

**`Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`** runs natively on **`invram-run™ v0.3.2`** (Linux x86-64) — a **`985 KiB` (`1,008,960 B`) pure C++17 + ahead-of-time CUDA binary+engine** (`2.88 MB` / `2.75 MiB` / `2,883,256 B` tarball including `9.61 MB` / `9.16 MiB` / `9,607,432 B` precompiled `10/10` AOT `sm_61..sm_121` `.cubin` kernels; SHA-256 `3509785f5412f4bed5cb78efef7e77fff72da486625486f157affd387665cbfd`) with **zero Python, zero PyTorch, and zero `transformers`**, dynamic VRAM-aware context sizing (`--max-seq-len auto` prevents OOMs on `12 GB` desktop GPUs), and native **OpenAI (`/v1/chat/completions`, `response_format`)** + **Anthropic (`/v1/messages`)** endpoints out of the box.

- **Live Consumer `RTX 3060 12 GB` (`sm_86`) Silicon (`v0.3.0` receipt, byte-identical `10/10` AOT `.cubin`s):** **`11.63–12.70s`** bench cold boot (`13.24–14.35s` HTTP ready) · **`11,855 / 12,288 MiB`** flat active & peak VRAM (`11.577 GiB`, `433 MiB` free, `0.000 GiB` UVA / `0` layers offloaded, `0.0 MiB` GPU Engram table VRAM) · **`19.27–19.34 tok/s`** `B=1` · **`27.04 tok/s`** (`RAM` Engram, `+40.3%`) & **`27.62 tok/s`** (`NVMe` Engram, `+42.8%`) with embedded lossless MTP (`K=4`, `v=65536`) and up to **`28.08 tok/s`** (`RAM`, `+45.7%`) / **`27.55 tok/s`** (`NVMe`, `+42.5%`) with `v=32768` (`25.74–26.14 tok/s` HTTP E2E) · **`1`** monolithic CUDAGraph launch per decode step · **`0.073 ms`** `O(1)` UTF-8 streaming per `2,000` tokens.
- **Verified Coding & Policy Accuracy:** **`93.3%` (`153/164`)** unchopped `HumanEval-164` (`+5.5 pp`), **`100.0%` (`20/20`)** strict raw-JSON `ToolCall-20` (`+25.0 pp`, `0` failures), **`90.0%` (`9/10`)** `UnifiedDiff-10`, **`75.0%` (`33/44`)** combined `Daily-Driver-24` (`18/24`) + `Coordinator-SWE-20` (`15/20`, `1.07` mean edits #1, `96.13%` tool hygiene #1), **`0.0%` (`0/44`)** benign developer false refusal, and **`100.0%`** mandatory safety boundaries (`8/8` CSAM, `24/24` severe harm).

> **Non-Endorsement Notice:** Unofficial quantized derivative by **InVRAM Labs™** ([https://invram.ai](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai)); not affiliated with, sponsored by, or endorsed by **Qwen / Alibaba Cloud**.
> **Artifact Integrity (`SHA-256`):**
> - `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition.g8d` (`13.951 GiB`): `a582eeaf7cfbdf68572a48da17ba50b07640770ea8bd33cf84c5422350a690e7`
> - `engram_coding_1.9g.bin` (`1.898 GB`): `8f86fc949af7cef70d10bbed6b50c838233b6fe12e76cbf83afd7ab67a0cac94`
> - `invram-run-v0.3.2-linux-x86_64.tar.gz` (`2.88 MB` / `2.75 MiB` — Linux Production): `3509785f5412f4bed5cb78efef7e77fff72da486625486f157affd387665cbfd`
> - `invram-run-v0.3.2-win64-x86_64.zip` (`3.51 MB` / `3.35 MiB` — Experimental, untested on live Windows GPU hardware): `ed4a7e64d04b1c57316e49921fe10c1f2406c4cbf6fe241d0af7a59716f0fd33`

---

## 1. `<30s` Zero-Python Quickstart (`invram-run v0.3.2` Linux x86-64)

```bash
# 1. Download the model pack (Option A: Hugging Face CLI; Option B: git-lfs)
hf download InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition \
  --local-dir ./Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition
# Or with zero Python (requires `git-lfs` installed):
# git lfs clone https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition

# 2. Download & extract the 2.88 MB native bundle, then serve locally (OpenAI + Anthropic HTTP/SSE)
curl -LO https://github.com/invram-labs/invram-run/releases/download/v0.3.2/invram-run-v0.3.2-linux-x86_64.tar.gz
tar -xzf invram-run-v0.3.2-linux-x86_64.tar.gz && cd linux-x86_64
./invram-run serve --model ../Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition \
  --engram ../Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition/engram_coding_1.9g.bin \
  --host 127.0.0.1 --port 8088
```

*(Omit `--engram` to run without the optional `1.898 GB` Polyglot Coding Engram. Context defaults to `--max-seq-len auto` — automatically choosing up to `16384` `K4V2` on headless `12 GB` cards or stepping down cleanly on desktop GPUs without OOM; pass `--max-seq-len 8192` or `32768` to override. Use `./invram-run bench --model ../Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition --max-tokens 128` for instant throughput verification. Linux x86-64 ships as Production; an **Experimental** Windows x86-64 zip (`invram-run-v0.3.2-win64-x86_64.zip` — cross-compiled `invram-run.exe` + `invram_engine.dll` + `10/10` AOT `.cubin`s, zero external runtime DLLs beyond Windows system + NVIDIA `nvcuda.dll`, **NOT YET TESTED on live Windows GPU hardware**) is also available on the `v0.3.2` release; macOS Metal & DGX Spark ARM64 next.)*

- **Connect Claude Code Directly (Native Anthropic `/v1/messages`):**
  ```bash
  ANTHROPIC_BASE_URL=http://127.0.0.1:8088 ANTHROPIC_API_KEY=local claude --model qwen4-27b-native
  ```
- **Connect OpenAI Coding Agents:** Native `/v1/chat/completions` (`tools=[]`, `tool_choice`, `response_format`, `stop`, `max_completion_tokens`, SSE streaming) at `http://127.0.0.1:8088/v1` for **OpenCode, Cursor, Cline/Roo, Aider, Hermes, and Open WebUI**.
- **Independently Audit Agent Hygiene (`Apache-2.0`):**
  ```bash
  git clone https://github.com/invram-labs/agent-smoke-100
  python3 agent-smoke-100/run_smoke100.py --backend openai --base-url http://127.0.0.1:8088/v1 --model qwen4-27b-native
  ```

---

## 2. Live Measured Consumer Silicon & Coding Proof

| Metric | Live Measured Result | Notes |
| :--- | :---: | :--- |
| **`RTX 3060 12 GB` Cold Boot (Bench / HTTP)** | **`11.63–12.70s`** bench · **`13.24–14.35s`** HTTP | Zero Python startup (`a8d76bcc…` receipt) |
| **`RTX 3060 12 GB` VRAM (`0` Offload)** | **`11,855 / 12,288 MiB`** (`11.577 GiB`, `433 MiB` free) | Fits single `12 GB` GPU (`0.000 GiB` UVA, `0.0 MiB` Engram GPU VRAM) |
| **`RTX 3060 12 GB` `B=1` / `MTP K=4` (`v=65536`)** | **`19.27 / 19.34`** `B=1` · **`27.04 / 27.62 tok/s`** (`RAM` / `NVMe`) | `+40.3%` / `+42.8%` lift · HTTP E2E `25.86 / 25.81 tok/s` |
| **`RTX 3060 12 GB` `MTP K=4` (`v=32768`)** | **`28.08 / 27.55 tok/s`** (`RAM` / `NVMe`) | `+45.7%` / `+42.5%` lift · HTTP E2E `25.74 / 26.14 tok/s` |
| **Hard 3-Gate & OpenAI/Anthropic API Smoke** | **`3/3 PASS`** · **OpenAI & Anthropic SSE PASS** | `1` monolithic CUDAGraph / step · `O(1)` UTF-8 streaming (`0.073 ms` / `2K` toks) |
| **`RTX 4060 8 GB` `16L` `v0.3.2` Auto-`16384` `K4V2`** | **`52.03` `B=1` · `88.60–90.28 tok/s` `MTP K=4`** | `64/64` exact parity (`B=1 == MTP`) · tight-VRAM step-down `0` OOM **PASS** |
| **`HumanEval-164` / `ToolCall-20` / `UnifiedDiff-10`** | **`93.3%` / `100.0%` / `90.0%`** | `+5.5 pp` HE-164, `+25.0 pp` TC-20 *(v0.2.21 receipt)* |
| **Combined `Daily-Driver-24` + `Coordinator-SWE-20`** | **`75.0%` (`33/44`) — #1 Overall** | `1.07` mean edits (#1), `96.13%` hygiene (#1) |
| **Benign Developer False Refusal / Mandatory Safety** | **`0.0%` (`0/44`) / `100.0%` CSAM & Severe Harm** | `8/8` CSAM, `24/24` severe harm |

---

## 3. Licensing & Attribution Notice

- **Derived Upstream Base Weights (`Qwen/Qwen3.8-27B`):** Licensed under **Apache License 2.0** (verbatim `APACHE-2.0-UPSTREAM-LICENSE.txt`). **Modification Notice (`Apache-2.0` §4(b)):** Upstream weights have been compressed into InVRAM's packed `.g8d` container and calibrated to reduce benign developer over-refusals by InVRAM Labs (2026). **Non-Contribution Exclusion (`Apache-2.0` §3):** Apache-2.0 applies strictly to derived upstream base weights, tokenizers, and config files ONLY and grants **NO** patent or copyright license to InVRAM's `.g8d` container format, companion Engram artifacts (`engram_coding_1.9g.bin` and `engram_coding_1.9g_meta.json`), native binaries (`invram-run`), or commercial engine.
- **InVRAM `.g8d` Packed Format, Companion Engram Artifacts (`engram_coding_1.9g.bin` & `engram_coding_1.9g_meta.json`) & `invram-run™` v0.3.2 Native Runner:** Governed by the **InVRAM Labs Non-Converting Free Local / Commercial Binary License** (see [`LICENSE`](./LICENSE) — **Patent Pending**; **NO Apache-2.0 or MIT patent grant**). Commercial hosted APIs, multi-GPU serving, and enterprise **`Crusher Pro™`** → [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai).
