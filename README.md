# `invram-run` v0.3.3 — Zero-Python Native GPU Inference Runner (Linux x86-64 & Experimental Win64)

[![Website: invram.ai](https://img.shields.io/badge/Website-invram.ai-10B981)](https://invram.ai)
[![Release: invram-run v0.3.3 Linux + Exp Win64 (Patent Pending)](https://img.shields.io/badge/Release-invram--run%20v0.3.3%20Linux%20%2B%20Exp%20Win64%20%7C%20Patent%20Pending-38BDF8)](https://github.com/invram-labs/invram-run/releases/tag/v0.3.3)
[![Runtime: Zero Python · Native C++17/CUDA](https://img.shields.io/badge/Runtime-Zero%20Python%20%7C%20Native%20C%2B%2B17%2FCUDA-8B5CF6)](https://invram.ai)
[![Benchmark: agent-smoke-100 (Apache-2.0)](https://img.shields.io/badge/Benchmark-agent--smoke--100%20%7C%20Apache--2.0-brightgreen)](https://github.com/invram-labs/agent-smoke-100)

> **Enterprise / Production Multi-GPU Fleet (`Crusher Pro™`)?**
> Need `3×–10×` smaller multi-GPU footprints (`vLLM` `TP/EP/PP`), **`Sculpted Guardrails`**, or air-gapped zero-retention compression with signed **Ed25519 Purge Attestation**?
> **→ [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai)**

---

## Why `invram-run` v0.3.3?

**Zero Python. Zero PyTorch. Zero `transformers`. Zero virtual environments.**

`invram-run v0.3.3` (Linux x86-64 Production) is a **pure native C++17 + ahead-of-time CUDA single-binary runner** (`1,017 KiB` / `1,041,720 B` stripped executable + shared GPU engine: `invram-run` `438 KiB` + `libinvram_engine.so` `579 KiB`, paired with a `9.61 MB` / `9.16 MiB` / `9,607,432 B` precompiled `10/10` AOT GPU kernel bundle covering Pascal through Blackwell & DGX Spark / GB10 with zero intermediate PTX — compressed to a **`2.90 MB`** / `2.77 MiB` / `2,900,904 B` download). Drop it onto any Linux x86-64 NVIDIA workstation or server with a standard GPU driver (`libcuda.so.1` — no CUDA Toolkit install required), point it at a `.g8d` model pack, and serve both **OpenAI (`/v1/chat/completions`)** and **native Anthropic (`/v1/messages`, `/v1/messages/count_tokens`)** HTTP/SSE endpoints in seconds.

**What's New in `v0.3.3` (C ABI `0x00030003`):**
- **Zero-Weight Session/Prompt Prefix Speculation & Adaptive 2-Gear Batch Verification:** Combines zero-weight session and prompt prefix speculation with a congestion-controlled draft ramp and adaptive 2-Gear batch verification (`B=5` normal / `B=8` on `12 GB` GPUs / `B=17` on `16+ GB` GPUs), delivering **`29.21 tok/s`** cold coding (`1.593×` vs `B=1`) and **`21.31 tok/s`** refactoring (`1.414×`, `212/212` bit-exact) on a single `12 GB RTX 3060`. Adds non-MTP `Mistral-5` prefix-verify support (`has_mtp=0`, `8`-slot rollback) and multi-engine worker-thread CUDA context binding.
- **Agentic Reasoning, Tool-Call & Structured JSON Hardening:** Tool-turn `"medium"` reasoning default paired with a KV-coherent **Graceful `</think>` Reserve Guard**, `StreamDecoder` UTF-8 streaming sanitizer, literal-safe XML `</parameter>` lookahead, RFC-8259 `JsonGrammarFSM` (`}\n` trailing whitespace support + flat token cache, `0 B` GPU VRAM), `temperature > 0` stochastic isolation, and HTTP `413` / SSE-error / thread-join server hardening.
- **Truthful Dynamic VRAM-Aware Auto-Context Sizing (`--max-seq-len auto`, Default):** Probes free GPU VRAM after loading model weights and recurrent state (`cuMemGetInfo`) with fragmentation-safe automatic step-down and `>=192 MiB` norm headroom reserved on `8 GB` cards. On a `12 GB RTX 3060` running `27B` dense weights (`11,189.8 MiB`), `--max-seq-len auto` allocates **`16384`** `K4V2` in `--no-mtp` `B=1` mode (`11,775 MiB`, `0.0` UVA) and **`8192`** (`INVRAM_AUTO_KV_HEADROOM_MB=16`) or **`4096`** (default `24 MiB` reserve) in `MTP K=4` mode (`11,903 MiB`, `0.0` UVA); scales up to **`32768`** on `16–24 GB` GPUs and up to **`65536`** on `32+ GB` GPUs.
- **Verified Across `20/20` CLI + Live GPU Eager-vs-CUDAGraph Test Suites** plus full `94`-task live `12 GB RTX 3060` coding-agent gauntlet parity (`87/94 = 92.6%` strict / `88/94 = 93.6%` fair+recount, `#1` of `5` local `12 GB` coders).

*(Platform status: **Linux x86-64** ships as Production, live-verified on silicon. **Windows x86-64** (`invram-run-v0.3.3-win64-x86_64.zip`, `3.60 MB` / `3.43 MiB` / `3,599,242 B`) ships alongside it explicitly labeled **Experimental — cross-compiled, untested on live Windows GPU hardware**: native C++17 `invram-run.exe` + `invram_engine.dll` + `10/10` AOT `.cubin`s, zero external runtime DLLs beyond Windows system libraries + NVIDIA `nvcuda.dll` driver. macOS Metal & DGX Spark ARM64 next.)*

| Capability | Legacy Python/PyTorch Stack (`v0.2.x`) | **`invram-run v0.3.3` (Pure Native Linux x86-64)** |
| :--- | :---: | :---: |
| **Python / PyTorch / `transformers` Required** | Yes (`~3–6 GB` venv + wheel stack) | **Zero** (`libc` + `libstdc++` + NVIDIA driver only) |
| **Executable + Engine Binary Size** | `~80 MB` wheel + `~4 GB` runtime deps | **`1,017 KiB`** (`invram-run` `438 KiB` + `libinvram_engine.so` `579 KiB`) + `9.61 MB` (`9.16 MiB`) AOT kernels (`2.90 MB` / `2.77 MiB` `.tar.gz`) |
| **Context Window Sizing** | Fixed manual flag (OOM risk on desktop `12 GB`) | **Dynamic VRAM-aware `--max-seq-len auto`** (`16384` `B=1` / `4096`–`8192` `MTP` on `12 GB` `27B`, up to `32K` on `16–24 GB`, up to `64K` on `32+ GB`, `>=192 MiB` norm reserve on `8 GB`) |
| **Speculative Acceleration** | Fixed MTP draft | **Embedded MTP `K=4` + Zero-Weight Prefix Speculation + Adaptive 2-Gear Verify (`B=5`/`B=8`/`B=17`)** & non-MTP `Mistral-5` prefix-verify (`8`-slot rollback) |
| **Native APIs** | FastAPI / Uvicorn | **Native C++17 OpenAI `/v1/chat/completions` (`response_format`, `JsonGrammarFSM`) + Anthropic `/v1/messages` & `/v1/messages/count_tokens`** |
| **Decode Graph Execution** | Multi-hop Python dispatch | **`1` monolithic CUDAGraph launch / step** + worker-thread CUDA context binding |
| **Streaming UTF-8 & Tool Parsing** | Millisecond Python loop | **`StreamDecoder` UTF-8 sanitizer (`0.073 ms` / `2K` toks)** + literal-safe XML `</parameter>` lookahead + Graceful `</think>` Reserve Guard |
| **Tokenizers (`tokenizer.json`, `tiktoken.model`, `tekken.json`)** | Python `transformers` / `mistral-common` | **100% native C++17** (`~71–402 ms` load, bit-exact parity) |
| **Supported NVIDIA GPU Architectures** | PyTorch-version gated | **`10/10` Precompiled AOT (`sm_61` Pascal → `sm_121` DGX Spark / GB10, zero intermediate PTX)** |
| **Optional Coding Engram (`0.0 MiB` GPU Table)** | Python bridge | **Native zero-copy `mmap()`** (`1.9 GB` host RAM or direct NVMe) |

---

## 1. `<30s` Zero-Python Single-Command Quickstart (Linux x86-64)

```bash
# 1. Download & extract the 2.90 MB native bundle (zero pip, zero conda, zero PyTorch)
curl -LO https://github.com/invram-labs/invram-run/releases/download/v0.3.3/invram-run-v0.3.3-linux-x86_64.tar.gz
tar -xzf invram-run-v0.3.3-linux-x86_64.tar.gz && cd linux-x86_64

# 2. Download a model pack (Option A: zero-Python git-lfs; Option B: Hugging Face CLI)
git lfs clone https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition
# Or: hf download InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition --local-dir ./Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition

# 3. Serve locally on a single 12 GB GPU (set INVRAM_AUTO_KV_HEADROOM_MB=16 for 8192 ctx with MTP K=4; default 24 MiB reserve selects 4096 ctx)
INVRAM_AUTO_KV_HEADROOM_MB=16 ./invram-run serve \
  --model ./Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition \
  --engram ./Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition/engram_coding_1.9g.bin \
  --host 127.0.0.1 --port 8088
```

### Connect Claude Code (Native `/v1/messages`) or OpenAI Clients

```bash
# Claude Code (connects directly to native C++17 /v1/messages & /v1/messages/count_tokens)
ANTHROPIC_BASE_URL=http://127.0.0.1:8088 ANTHROPIC_API_KEY=local claude --model qwen4-27b-native
```

For **OpenCode, Cursor, Cline/Roo, Aider, Hermes, and Open WebUI**, point the OpenAI base URL to `http://127.0.0.1:8088/v1`.

### Windows x86-64 (Experimental — PowerShell)

> **Experimental — cross-compiled, untested on live Windows GPU hardware:** Native C++17 `invram-run.exe` + `invram_engine.dll` + `10/10` AOT `.cubin`s (zero external runtime DLLs beyond Windows system libraries + NVIDIA `nvcuda.dll` driver).

```powershell
curl.exe -LO https://github.com/invram-labs/invram-run/releases/download/v0.3.3/invram-run-v0.3.3-win64-x86_64.zip
Expand-Archive invram-run-v0.3.3-win64-x86_64.zip -DestinationPath .
cd win64-x86_64
git lfs clone https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition
$env:INVRAM_AUTO_KV_HEADROOM_MB="16"
.\invram-run.exe serve --model .\Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition --engram .\Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition\engram_coding_1.9g.bin --host 127.0.0.1 --port 8088
```

### CLI Reference

```text
invram-run --version
invram-run serve --model <dir|file.g8d> [options]
invram-run bench --model <dir|file.g8d> [options]
invram-run tokenize --tokenizer <tokenizer.json|tekken.json|tiktoken.model> --text <string>
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model <path>` | *(required)* | Model directory containing `*.g8d` + tokenizer, or direct `.g8d` file |
| `--engram <bin>` | *(off)* | Optional `0.0 MiB`-GPU-VRAM Coding Engram `.bin` (auto-detects `_meta.json`; or `ram\|nvme\|none`) |
| `--host <ip>` / `--port <n>` | `127.0.0.1` / `8088` | Local HTTP/SSE bind address (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`) |
| `--model-name <name>` | auto | Model ID exposed on `/v1/models` |
| `--max-seq-len <n\|auto>` | `auto` | Dynamically sized from free VRAM (`16384` `B=1` or `4096`/`8192` `MTP` on `12 GB` `27B`, up to `32768` on `16–24 GB`, up to `65536` on `32+ GB`, `>=192 MiB` norm reserve on `8 GB`); pass an integer to override (`INVRAM_AUTO_KV_HEADROOM_MB` tunes reserve margin) |
| `--device <id>` | `0` | NVIDIA CUDA device ordinal |
| `--mtp` / `--no-mtp` | ON (`--mtp-k 4`) | Toggle embedded lossless speculative decoding (`--no-mtp` allocates `16384` `K4V2` on `12 GB` `27B`) |
| `--mtp-vocab-limit <n>` | `65536` | Draft-head vocabulary cap (`65536` default or `32768` fast-draft mode; `100%` token-identical) |
| `--no-think` | OFF | Disable default reasoning prefill block (tool turns default to `"medium"` reasoning + Graceful `</think>` Reserve Guard) |
| `--no-cuda-graph` | OFF | Disable monolithic CUDAGraph capture (debugging fallback) |

- **Independently Audit Agent Hygiene (`Apache-2.0`):**
  ```bash
  git clone https://github.com/invram-labs/agent-smoke-100
  python3 agent-smoke-100/run_smoke100.py --backend openai --base-url http://127.0.0.1:8088/v1 --model qwen4-27b-native
  ```

---

## 2. Live Consumer Silicon Verification (`RTX 3060 12 GB` & `RTX 4060 8 GB`)

All rows below are **live measured on real NVIDIA consumer Linux hardware** (zero extrapolated rows, zero Windows rows until tested on live Windows GPU hardware).

### A. `invram-run v0.3.3` Live `RTX 3060 12 GB` Tri-Layer Verification (Receipt `01404f56…`)

Measured live on `NVIDIA GeForce RTX 3060 12 GB` (`12,288 MiB`, `sm_86`) running full `64`-layer `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` + `1.9 GB` CPU-RAM Coding Engram (`0.0 MiB` GPU table VRAM, `0.0 GiB` UVA offload):

| Mode (`v0.3.3` on `RTX 3060 12 GB`) | Auto Context (`K4V2`) | GPU VRAM (`0.0` UVA) | Cold Coding (`tok/s`) | Refactor 2-Gear (`tok/s`) | Parity & Gate Verification |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`B=1` (`--no-mtp`)** | **`16384`** *(auto)* | **`11,775 / 12,288 MiB`** *(`11,031.3` wts + `392.75` KV)* | **`18.34`** | **`15.07`** | Hard 3-Gate **`3/3 PASS`** · `1` CUDAGraph / step |
| **`MTP K=4` + 2-Gear** *(`INVRAM_AUTO_KV_HEADROOM_MB=16`)* | **`8192`** *(auto)* | **`11,903 / 12,288 MiB`** *(`11,189.8` wts + `273.0` KV)* | **`29.21`** *(`1.593×`)* | **`21.31`** *(`1.414×`)* | **`212/212` bit-exact** refactor · Hard 3-Gate **`3/3 PASS`** · `tools=[]` non-stream (`11.37 tok/s`) & SSE (`4.017s`) **PASS** |
| **`MTP K=4` Default Think-ON** *(`INVRAM_AUTO_KV_HEADROOM_MB=16`)* | **`8192`** *(auto)* | **`11,903 / 12,288 MiB`** | **`27.19`** *(think+code)* | — | Clean `reasoning_content` + `content` split · `1` CUDAGraph / step |

> **Tight-VRAM Note (`12 GB` `8192` ctx):** When running `MTP K=4` at `INVRAM_AUTO_KV_HEADROOM_MB=16` (`8192` ctx, `11,903 / 12,288 MiB`), `cuGraphInstantiate(verify)` for the secondary verification graph can hit driver VRAM limits and gracefully falls back to eager verify while keeping the primary `B=1` decode CUDAGraph active (`1` graph/step) and `0.0 GiB` UVA offload.

### B. Archived 6-Mode `RAM`/`NVMe` & `RTX 4060 8 GB` Live Silicon Baselines

Byte-identical `10/10` AOT `.cubin` kernels (`invram_native_v030_rtx3060_receipt.json` SHA-256 `a8d76bcc…`):

| Hardware & Model Pack | Cold Boot | GPU VRAM | `B=1` Decode (`tok/s`) | `MTP K=4` Decode (`tok/s`) | Verification |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`RTX 3060 12 GB` (`sm_86`)** · `Qwen4-27B` (`64L`, `RAM` Engram, `v0.3.0`) | **`11.78s`** `B=1` / **`12.65–12.70s`** `MTP` (`14.15–14.35s` HTTP) | **`11,855 / 12,288 MiB`** *(`11.577 GiB`, `0.000 GiB` UVA)* | **`19.27`** | **`27.04`** *(`v=65536`, `+40.3%`)* · **`28.08`** *(`v=32768`, `+45.7%`)* | Hard 3-Gate **`3/3 PASS`** · `100%` token-identical across 6 modes |
| **`RTX 3060 12 GB` (`sm_86`)** · `Qwen4-27B` (`64L`, `NVMe` Engram, `v0.3.0`) | **`11.63s`** `B=1` / **`12.22–12.25s`** `MTP` (`13.24–13.34s` HTTP) | **`11,855 / 12,288 MiB`** *(`11.577 GiB`, `0.000 GiB` UVA)* | **`19.34`** | **`27.62`** *(`v=65536`, `+42.8%`)* · **`27.55`** *(`v=32768`, `+42.5%`, `26.14` HTTP)* | `1` monolithic CUDAGraph/step · `0.0 MiB` GPU Engram table |
| **`RTX 4060 8 GB` (`sm_89`)** · `Qwen4-27B` `16L` Auto-`16384` `K4V2` | `2.71–3.18s` | `3.73–3.90 GiB` *(`0` spill)* | **`52.03`** | **`88.60–90.28`** *(`tau=2.37`)* | `B=1 == MTP K=4` **64/64 exact parity** · tight-VRAM step-down **PASS** |
| **`RTX 4060 8 GB` (`sm_89`)** · `Qwen4-27B` Full `64L` Auto-Spillover | `9.34s` | `5.99 GiB` VRAM + `5.32 GiB` host | Coherent E2E | — | Hard 3-Gate **`3/3 PASS`** |
| **`RTX 4060 8 GB` (`sm_89`)** · `Mistral-5-Nano-24GB` (`tekken.json` `8`-step) | Native auto-dispatch | Resident `8`-step proof | **`130.6`** *(`8`-step CG)* | — *(`has_mtp=0`)* | Cosine `0.999998` · exact `top1` match |

---

## 3. Live Measured `12 GB RTX 3060` 5-Coder Head-to-Head Gauntlet (`94` Tasks)

Measured live on the **same `RTX 3060 12 GB` (`sm_86`)** at identical settings (`concurrency=1`, `temperature=0.0`, `8192` context budget, symmetric tool-call parsers across native JSON, Qwen XML, Mistral `[TOOL_CALLS]`, and multi-block fenced JSON; **all `5/5` models at `100.0%` GPU resident / `0 B` CPU offload**; receipt `coder_v033_vs_external_12gb_gguf_receipt.json`, SHA-256 `1c1380ad…`):

| Model (`100.0%` GPU · `0 B` CPU Offload on `RTX 3060 12 GB`) | Peak GPU VRAM *(+ Host RAM)* | `SWE-20` Solved | `SWE-20` Tool Hygiene | `Daily-Driver-24` *(Strict / Fair)* | `Agent-Smoke-50` *(Strict / Recount)* | **`94`-Task Total** *(Strict / Fair+Recount)* | Median / `DD-24` Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`InVRAM Qwen4-27B Coder-DevEdition` (`invram-run v0.3.3`)** | **`11,903 MiB`** *(`0.0` UVA + `1.9 GB` CPU-RAM Engram, `0.0 MiB` GPU)* | **`18/20` (`90.0%`)** | **`100.0%`** *(`145/145`, `0` errs)* | **`22/24` (`91.67%`)** / **`22/24` (`91.67%`)** | **`47/50` (`94.0%`)** / `48/50` (`96.0%`) | **`87/94` (`92.6%`)** / **`88/94` (`93.6%`)** | `21.06` / `23.03 tok/s` |
| `Qwen3.8-27B-NEO-CODER-MAX` (`IQ2_M` GGUF, Ollama `q8_0` KV) | `11,341 MiB` *(`0 B` offload)* | `13/20` (`65.0%`) | `98.73%` *(`155/157`, `2` errs)* | `21/24` (`87.5%`) / `22/24` (`91.67%`) | `46/50` (`92.0%`) / **`49/50` (`98.0%`)** | `80/94` (`85.1%`) / `84/94` (`89.4%`) | `14.57` / `15.24 tok/s` |
| `Unsloth Qwen3-Coder-30B-A3B` (`UD-IQ2_M` MoE GGUF, Ollama) | `10,851 MiB` *(`0 B` offload)* | `7/20` (`35.0%`) | `80.82%` *(`177/219`, `32` errs)* | `11/24` (`45.83%`) / `18/24` (`75.0%`) | `39/50` (`78.0%`) / `45/50` (`90.0%`) | `57/94` (`60.6%`) / `70/94` (`74.5%`) | `59.58` / `66.03 tok/s` |
| `Devstral-Small-2-24B-Instruct-2512` (`Q3_K_S` GGUF, Ollama) | `10,723 MiB` *(`0 B` offload)* | `8/20` (`40.0%`) | `94.87%` *(`185/195`, `0` errs)* | `9/24` (`37.5%`) / `10/24` (`41.67%`) | `36/50` (`72.0%`) / `42/50` (`84.0%`) | `53/94` (`56.4%`) / `60/94` (`63.8%`) | `19.72` / `20.66 tok/s` |
| `Qwen2.5-Coder-14B-Instruct` (`Q5_K_M` GGUF, Ollama) | `10,609 MiB` *(`0 B` offload)* | `3/20` (`15.0%`) | `19.89%` *(`36/181`, `115` fence)* | `9/24` (`37.5%`) / `16/24` (`66.67%`) | `36/50` (`72.0%`) / `44/50` (`88.0%`) | `48/94` (`51.1%`) / `63/94` (`67.0%`) | `24.62` / `26.12 tok/s` |

- **Key Takeaways (`1c1380ad…`):** On real multi-turn SWE (`Coordinator-SWE-20` + `Daily-Driver-24` = `44` tasks), `InVRAM Qwen4-27B Coder-DevEdition` on `invram-run v0.3.3` solves **`40/44` (`90.9%`)** with **`100.0%` tool hygiene (`145/145`, `0` parse errors, `0` lazy placeholders)** — leading the strongest `12 GB` `27B` GGUF (`Qwen3.8-27B-NEO-CODER-MAX IQ2_M`) by **`+25.0 pp`** on `Coordinator-SWE-20` (`90.0%` vs `65.0%`) while decoding **`1.51×`** faster on `Daily-Driver-24` (`23.03` vs `15.24 tok/s`).

---

## 4. Supported GPU Architectures (`10/10` Precompiled AOT)

No runtime kernel compilation and no CUDA Toolkit installation required — only a standard NVIDIA display/compute driver (`10/10` stripped precompiled AOT `.cubin` binaries, zero intermediate PTX):

| Generation | Compute Capability | Example GPUs | Status |
| :--- | :---: | :--- | :---: |
| **Pascal** | `sm_61` | GTX 1060 / 1070 / 1080 Ti / Tesla P40 | Precompiled AOT |
| **Volta** | `sm_70` | Tesla V100 / Titan V | Precompiled AOT |
| **Turing** | `sm_75` | RTX 2060 / 2080 Ti / T4 | Precompiled AOT |
| **Ampere** | `sm_80`, `sm_86` | RTX 3060 / 3090 / A10 / A100 | Precompiled AOT *(Live-verified `sm_86`)* |
| **Ada Lovelace** | `sm_89` | RTX 4060 / 4090 / L4 / L40S | Precompiled AOT *(Live-verified `sm_89`)* |
| **Hopper** | `sm_90` | H100 / H200 | Precompiled AOT |
| **Blackwell** | `sm_100`, `sm_120` | RTX 5090 / RTX PRO 6000 / B200 | Precompiled AOT |
| **Blackwell GB10** | `sm_121` | NVIDIA DGX Spark / GB10 | Precompiled AOT |

---

## 5. Model Pack Compatibility (Native `v0.3.3` vs. Legacy `v0.2.21`)

`invram-run v0.3.3` inspects the `.g8d` header in `< 1 ms` and automatically dispatches the matching native execution path:

### Ready Today on Zero-Python `invram-run v0.3.3` (`G8D1` Native Packs)
- **`Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` (`12 GB`, `1M` ctx):** [`InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition) with embedded lossless MTP and optional `1.9 GB` Polyglot Coding Engram (`0.0 MiB` GPU table VRAM).
- **`Qwen4-27B-Dense-Gauss8D-12GB-1M` (`12 GB`, `1M` ctx):** [`InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M) single-GPU dense pack.
- **`Mistral-5-Nano-95B-A7B` (`24 GB` & `32 GB`):** Native `tekken.json` tokenizer + Latent MoE single-GPU serving + non-MTP prefix-verify support (`has_mtp=0`, `8`-slot rollback) *(Wave 2 model pack release coming next)*.

### Legacy Pre-`G8D1` Model Packs (Run Today on `invram-run==0.2.21`)
The following earlier Hugging Face drops use legacy pre-`G8D1` pack layouts (updated native `v0.3.x` repacks are planned next):
- **`Qwen4-35B-A3B-Gauss8D-12GB-1M` & `Qwen4-35B-A3B-Gauss8D-8GB-1M`** *(legacy `v1.1.5`/`v1.2` MoE packs)*
- **`Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M`** *(legacy multimodal `DFlash-2` pack)*
- **`DeepSeek-V4.1-Flash-1214-MaxCrush-96GB`** *(sharded `.safetensors` pack)*

> **Need to run a legacy pre-`G8D1` pack today (or legacy Python-bridge workflows)?**
> Install the final Python-bridge release via `pip install invram-run==0.2.21` (source tag & docs: [`github.com/invram-labs/invram-run/tree/v0.2.21`](https://github.com/invram-labs/invram-run/tree/v0.2.21)).

---

## 6. Release Bundle Integrity (`SHA-256` — Linux x86-64 & Experimental Windows x86-64)

Verify downloaded release binaries with `sha256sum -c SHA256SUMS.txt` (or `sha256sum --ignore-missing -c SHA256SUMS.txt` when downloading a single platform bundle):

| Artifact | Size | SHA-256 |
| :--- | :---: | :--- |
| `invram-run-v0.3.3-linux-x86_64.tar.gz` *(Linux Production)* | `2.90 MB` (`2.77 MiB`, `2,900,904 B`) | `17d506ba3f996b6080bf0fb01658b30bd1a4b39220d07d14b7997818e1c22b4f` |
| `invram-run-v0.3.3-win64-x86_64.zip` *(Experimental — cross-compiled, untested on live Windows GPU hardware)* | `3.60 MB` (`3.43 MiB`, `3,599,242 B`) | `2436c9559a8b2b13ab130e5ec30215b8bff4d6200dd32238028fd1e0b709512d` |
| `SHA256SUMS.txt` *(unified `3/3` release manifest)* | `279 B` | `df5af25cae97cc5901dae081ce21a260ee4c5dbfabc0ee068eb230a7ba2a759d` |
| `invram-run` *(inside Linux tarball)* | `438 KiB` (`448,816 B`) | `ceadcda5a4608cca66defe5e8aa6fe8dc0686ecb5fbab1c3cbc2b7b775dec759` |
| `libinvram_engine.so` *(inside Linux tarball)* | `579 KiB` (`592,904 B`) | `41e75301da1ec66543df928b970461ffb691b7b3c7243cbc8d1c839615395a4a` |
| `invram-run.exe` *(inside Experimental Win64 zip)* | `1.44 MiB` (`1,511,058 B`) | `caa1198c953f29fb47a8fcfef3f2c2b47b4755bc627da42fb288c7e40bc62022` |
| `invram_engine.dll` *(inside Experimental Win64 zip)* | `1.46 MiB` (`1,534,952 B`) | `bbed2d2348e0c13add35bfadca691d1c40509f5d8009157cbe1bdd1b1e276837` |
| `invram_native_sm_86.cubin` *(1 of `10/10` AOT `.cubin`s; byte-identical across Linux & Win64; total `9.61 MB` / `9.16 MiB` / `9,607,432 B`)* | `845 KiB` (`865,248 B`) | `7007ec44c114ad011f18959bcaccc3e8d132098e3cae3ee0fd2193339c341733` |
| `LICENSE` | `3.2 KiB` (`3,286 B`) | `a3a6d8b7a732d63f48bbf71c0242fce13768da4959a2b335767df84600cea5c3` |
| `invram_native_v033_rtx3060_trilayer_receipt.json` *(live `v0.3.3` RTX 3060 tri-layer receipt)* | `12,885 B` | `01404f56612f21658c9275d180ee0c503f0d175801d9d0ffbe537078e025c5c8` |
| `coder_v033_vs_external_12gb_gguf_receipt.json` *(live `v0.3.3` 5-coder `94`-task RTX 3060 receipt)* | `32,760 B` | `1c1380adc49e1c7b4f17ad24b2bd9401f410760b91ae4eb68bc2deae6c1dda4d` |
| `invram_native_v030_rtx3060_receipt.json` *(archived `v0.3.0` 6-mode RAM/NVMe RTX 3060 receipt)* | `9,700 B` | `a8d76bcc9bd871d33f371184d80757fe49f34d809093c5cadb21d192838c1a4b` |

---

## 7. Licensing & Legal Notice

- **InVRAM `invram-run` v0.3.3 Native Binary, Engine Library & `.g8d` Format:** Governed by the **InVRAM Labs Non-Converting Free Local / Commercial Binary License** (see [`LICENSE`](./LICENSE) — **Patent Pending** on InVRAM's packed format and runtime; **NO Apache-2.0 or MIT patent grant**). Free forever for local, personal, academic/research, and internal single-GPU evaluation. Commercial hosted APIs, multi-GPU production serving, and custom enterprise **`Crusher Pro™`** compression require a commercial license via [`enterprise@invram.ai`](mailto:enterprise@invram.ai).
- **Open Agent Benchmarks ([`invram-labs/agent-smoke-100`](https://github.com/invram-labs/agent-smoke-100) & [`agent-smoke-50`](https://github.com/invram-labs/agent-smoke-50)):** `Apache-2.0` (prompts & harness strictly).
- **Website & Commercial Licensing:** [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai)
