# `invram-run` v0.3.2 — Zero-Python Native GPU Inference Runner (Linux x86-64 & Experimental Win64)

[![Website: invram.ai](https://img.shields.io/badge/Website-invram.ai-10B981)](https://invram.ai)
[![Release: invram-run v0.3.2 Linux + Exp Win64 (Patent Pending)](https://img.shields.io/badge/Release-invram--run%20v0.3.2%20Linux%20%2B%20Exp%20Win64%20%7C%20Patent%20Pending-38BDF8)](https://invram.ai)
[![Runtime: Zero Python · Native C++17/CUDA](https://img.shields.io/badge/Runtime-Zero%20Python%20%7C%20Native%20C%2B%2B17%2FCUDA-8B5CF6)](https://invram.ai)
[![Benchmark: agent-smoke-100 (Apache-2.0)](https://img.shields.io/badge/Benchmark-agent--smoke--100%20%7C%20Apache--2.0-brightgreen)](https://github.com/invram-labs/agent-smoke-100)

> **Enterprise / Production Multi-GPU Fleet (`Crusher Pro™`)?**
> Need `3×–10×` smaller multi-GPU footprints (`vLLM` `TP/EP/PP`), **`Sculpted Guardrails`**, or air-gapped zero-retention compression with signed **Ed25519 Purge Attestation**?
> **→ [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai)**

---

## Why `invram-run` v0.3.2?

**Zero Python. Zero PyTorch. Zero `transformers`. Zero virtual environments.**

`invram-run v0.3.2` (Linux x86-64 Production) is a **pure native C++17 + ahead-of-time CUDA single-binary runner** (`985 KiB` / `1,008,960 B` stripped executable + shared GPU engine, paired with a `9.61 MB` / `9.16 MiB` / `9,607,432 B` precompiled `10/10` AOT GPU kernel bundle covering Pascal through Blackwell & DGX Spark / GB10 — compressed to a **`2.88 MB`** / `2.75 MiB` / `2,883,256 B` download). Drop it onto any Linux x86-64 NVIDIA workstation or server with a standard GPU driver (`libcuda.so.1` — no CUDA Toolkit install required), point it at a `.g8d` model pack, and serve both **OpenAI (`/v1/chat/completions`)** and **native Anthropic (`/v1/messages`, `/v1/messages/count_tokens`)** HTTP/SSE endpoints in seconds.

**What's New in `v0.3.2`:**
- **Dynamic VRAM-Aware Auto-Context Sizing (`--max-seq-len auto`, Default):** Automatically probes free GPU VRAM after loading model weights and recurrent state, selecting the largest safe tiered `K4V2` context window (`2048` / `4096` / `8192` / `12288` / `16384` on `<= 14 GB` GPUs, up to `32768` on `16–24 GB`, and up to `65536` on `32+ GB`) with fragmentation-safe automatic step-down on tight desktop `12 GB` cards — preventing OOMs when display compositors claim VRAM while keeping `0.000 GiB` weight spill and full `16384` context on headless `12 GB` cards. Explicit `--max-seq-len <n>` overrides remain supported, and `/health` reports the actual allocated `max_seq_len`.
- **Structured JSON Outputs & Multi-Turn Tool-Call Hardening:** Native C++17 OpenAI `response_format` (`json_object` & `json_schema`) with zero-VRAM incremental RFC-8259 JSON grammar enforcement, deterministic multi-line JSON tool-call string repair, literal-safe XML `</parameter>` lookahead, and grouped multi-turn `role=="tool"` chat-template parity.
- **Native Anthropic Messages API & `tiktoken.model` Support (from `v0.3.1`):** Full C++17 `POST /v1/messages` (non-streaming + named-event SSE) and `POST /v1/messages/count_tokens` for direct Claude Code usage, native `tiktoken.model` loading (`248,077` vocab in `~71 ms`), clean HTTP `400` overflow handling, automatic `max_tokens` clamping, OpenAI `stop` / Anthropic `stop_sequences`, `Expect: 100-continue`, and `Transfer-Encoding: chunked`.

*(Platform status: **Linux x86-64** ships as Production, live-verified on silicon. **Windows x86-64** (`invram-run-v0.3.2-win64-x86_64.zip`, `3.51 MB` / `3.35 MiB` / `3,511,846 B`) ships alongside it explicitly labeled **Experimental** — cross-compiled native C++17 `invram-run.exe` + `invram_engine.dll` + `10/10` AOT `.cubin`s, zero external runtime DLLs beyond Windows system libraries + NVIDIA `nvcuda.dll` driver; **NOT YET TESTED on live Windows GPU hardware**. macOS Metal & DGX Spark ARM64 next.)*

| Capability | Legacy Python/PyTorch Stack (`v0.2.x`) | **`invram-run v0.3.2` (Pure Native Linux x86-64)** |
| :--- | :---: | :---: |
| **Python / PyTorch / `transformers` Required** | Yes (`~3–6 GB` venv + wheel stack) | **Zero** (`libc` + `libstdc++` + NVIDIA driver only) |
| **Executable + Engine Binary Size** | `~80 MB` wheel + `~4 GB` runtime deps | **`985 KiB`** (`invram-run` `406 KiB` + `libinvram_engine.so` `579 KiB`) + `9.61 MB` (`9.16 MiB`) AOT kernels (`2.88 MB` / `2.75 MiB` `.tar.gz`) |
| **Context Window Sizing** | Fixed manual flag (OOM risk on desktop 12 GB) | **Dynamic VRAM-aware `--max-seq-len auto`** (`2K–64K` tiered `K4V2` with rollback step-down) |
| **Native APIs** | FastAPI / Uvicorn | **Native C++17 OpenAI `/v1/chat/completions` (`response_format`) + Anthropic `/v1/messages`** |
| **Decode Graph Execution** | Multi-hop Python dispatch | **`1` monolithic CUDAGraph launch / step** |
| **Streaming UTF-8 Decoder (`2,000` tokens)** | Millisecond Python loop | **`0.073 ms` (`73 µs`)** `O(1)` native C++17 streaming |
| **Tokenizers (`tokenizer.json`, `tiktoken.model`, `tekken.json`)** | Python `transformers` / `mistral-common` | **100% native C++17** (`~71–402 ms` load, bit-exact parity) |
| **Supported NVIDIA GPU Architectures** | PyTorch-version gated | **`10/10` Precompiled AOT (`sm_61` Pascal → `sm_121` DGX Spark / GB10)** |
| **Optional Coding Engram (`0.0 MiB` GPU Table)** | Python bridge | **Native zero-copy `mmap()`** (host RAM or NVMe) |

---

## 1. `<30s` Zero-Python Single-Command Quickstart (Linux x86-64)

```bash
# 1. Download & extract the 2.88 MB native bundle (zero pip, zero conda, zero PyTorch)
curl -LO https://github.com/invram-labs/invram-run/releases/download/v0.3.2/invram-run-v0.3.2-linux-x86_64.tar.gz
tar -xzf invram-run-v0.3.2-linux-x86_64.tar.gz && cd linux-x86_64

# 2. Download a model pack (Option A: Hugging Face CLI; Option B: git-lfs)
hf download InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition \
  --local-dir ./Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition
# Or with zero Python (requires `git-lfs` installed):
# git lfs clone https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition

# 3. Serve locally on a single 12 GB GPU with auto VRAM-aware context & 0.0 MiB GPU table VRAM for the 1.9 GB Coding Engram
./invram-run serve --model ./Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition \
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

> **Experimental — untested on live Windows GPU hardware:** Cross-compiled native C++17 `invram-run.exe` + `invram_engine.dll` + `10/10` AOT `.cubin`s (zero external runtime DLLs beyond Windows system libraries + NVIDIA `nvcuda.dll` driver).

```powershell
curl.exe -LO https://github.com/invram-labs/invram-run/releases/download/v0.3.2/invram-run-v0.3.2-win64-x86_64.zip
Expand-Archive invram-run-v0.3.2-win64-x86_64.zip -DestinationPath .
cd win64-x86_64
git lfs clone https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition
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
| `--max-seq-len <n\|auto>` | `auto` | Dynamically sized from free VRAM (`2K–16K` on `<=14 GB`, up to `32K` on `16–24 GB`, up to `64K` on `32+ GB`); pass an explicit integer to override (`INVRAM_AUTO_KV_HEADROOM_MB` tunes reserve margin) |
| `--device <id>` | `0` | NVIDIA CUDA device ordinal |
| `--mtp` / `--no-mtp` | ON (`--mtp-k 4`) | Toggle embedded lossless speculative decoding |
| `--mtp-vocab-limit <n>` | `65536` | Draft-head vocabulary cap (`65536` default or `32768` fast-draft mode; `100%` token-identical) |
| `--no-think` | OFF | Disable default reasoning prefill block |
| `--no-cuda-graph` | OFF | Disable monolithic CUDAGraph capture (debugging fallback) |

- **Independently Audit Agent Hygiene (`Apache-2.0`):**
  ```bash
  git clone https://github.com/invram-labs/agent-smoke-100
  python3 agent-smoke-100/run_smoke100.py --backend openai --base-url http://127.0.0.1:8088/v1 --model qwen4-27b-native
  ```

---

## 2. Live Consumer Silicon Verification (`RTX 3060 12 GB` & `RTX 4060 8 GB`)

All throughput metrics below are **live measured** on real NVIDIA consumer hardware (`v0.3.0` Linux x86-64 silicon receipt `2026-12-26`, SHA-256 `a8d76bcc9bd871d33f371184d80757fe49f34d809093c5cadb21d192838c1a4b`; `v0.3.2` ships the exact byte-identical `10/10` AOT `.cubin` kernels and is additionally live-verified on `RTX 4060 8 GB` across dynamic `--max-seq-len auto`, tight-VRAM auto step-down, explicit override, `B=1` vs `MTP K=4` exact 64-token parity, live `/health`, and `10/10` C++17 E2E suites):

| Hardware & Model Pack | Cold Boot | GPU VRAM | `B=1` Decode (`tok/s`) | `MTP K=4` Decode (`tok/s`) | Verification |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`RTX 3060 12 GB` (`sm_86`)** · `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` (`64L`, `RAM` Engram) | **`11.78s`** `B=1` / **`12.65–12.70s`** `MTP` (`14.15–14.35s` HTTP) | **`11,855 / 12,288 MiB`** *(`11.577 GiB`, `0.000 GiB` UVA, `0.0 MiB` table)* | **`19.27`** | **`27.04`** *(`v=65536`, `+40.3%`, `25.86` HTTP)* · **`28.08`** *(`v=32768`, `+45.7%`, `25.74` HTTP)* | Hard 3-Gate **`3/3 PASS`** · `tools=[]` **PASS** (non-stream `3.457s` & SSE `3.018s`) |
| **`RTX 3060 12 GB` (`sm_86`)** · `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` (`64L`, `NVMe` Engram) | **`11.63s`** `B=1` / **`12.22–12.25s`** `MTP` (`13.24–13.34s` HTTP) | **`11,855 / 12,288 MiB`** *(`11.577 GiB`, `0.000 GiB` UVA, `0.0 MiB` table)* | **`19.34`** | **`27.62`** *(`v=65536`, `+42.8%`, `25.81` HTTP)* · **`27.55`** *(`v=32768`, `+42.5%`, `26.14` HTTP)* | `1` monolithic CUDAGraph/step · `100%` token-identical across all 6 modes |
| **`RTX 4060 8 GB` (`sm_89`)** · `Qwen4-27B` `16L` `v0.3.2` Auto-`16384` `K4V2` Proof | `2.71–3.18s` | `3.73–3.90 GiB` *(`0` spill)* | **`52.03`** | **`88.60–90.28`** *(`tau=2.37`)* | `1` CUDAGraph/step · `B=1 == MTP K=4` **64/64 exact parity** · auto step-down **PASS** |
| **`RTX 4060 8 GB` (`sm_89`)** · `Qwen4-27B` Full `64L` Auto-Spillover | `9.34s` | `5.99 GiB` VRAM + `5.32 GiB` host | Coherent E2E | — | Hard 3-Gate **`3/3 PASS`** |
| **`RTX 4060 8 GB` (`sm_89`)** · `Mistral-5-Nano-24GB` (`tekken.json` `8`-step dispatch) | Native auto-dispatch | Resident `8`-step proof | **`130.6`** *(`8`-step CG)* | — *(0 MTP)* | Cosine `0.999998` · exact `top1` match |

*(Prior legacy `v0.2.21` Python bridge reference on `NVIDIA RTX PRO 6000 Blackwell`: `52.09 tok/s` on `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` NVMe MTP, `11.302 GiB` active / `11.508 GiB` peak VRAM. Native `v0.3.x` Blackwell receipts will be added once measured on live Blackwell silicon.)*

---

## 3. Supported GPU Architectures (`10/10` Precompiled AOT)

No runtime kernel compilation and no CUDA Toolkit installation required — only a standard NVIDIA display/compute driver (`10/10` stripped precompiled AOT `.cubin` binaries):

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

## 4. Model Pack Compatibility (Native `v0.3.2` vs. Legacy `v0.2.21`)

`invram-run v0.3.2` inspects the `.g8d` header in `< 1 ms` and automatically dispatches the matching native execution path:

### Ready Today on Zero-Python `invram-run v0.3.2` (`G8D1` Native Packs)
- **`Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` (`12 GB`, `1M` ctx):** [`InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition) with embedded lossless MTP and optional `1.9 GB` Polyglot Coding Engram (`0.0 MiB` GPU table VRAM).
- **`Qwen4-27B-Dense-Gauss8D-12GB-1M` (`12 GB`, `1M` ctx):** [`InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M) single-GPU dense pack.
- **`Mistral-5-Nano-95B-A7B` (`24 GB` & `32 GB`):** Native `tekken.json` tokenizer + Latent MoE single-GPU serving *(Wave 2 model pack release coming next)*.

### Legacy Pre-`G8D1` Model Packs (Run Today on `invram-run==0.2.21`)
The following earlier Hugging Face drops use legacy pre-`G8D1` pack layouts (updated native `v0.3.x` repacks are planned next):
- **`Qwen4-35B-A3B-Gauss8D-12GB-1M` & `Qwen4-35B-A3B-Gauss8D-8GB-1M`** *(legacy `v1.1.5`/`v1.2` MoE packs)*
- **`Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M`** *(legacy multimodal `DFlash-2` pack)*
- **`DeepSeek-V4.1-Flash-1214-MaxCrush-96GB`** *(sharded `.safetensors` pack)*

> **Need to run a legacy pre-`G8D1` pack today (or legacy Python-bridge workflows)?**
> Install the final Python-bridge release via `pip install invram-run==0.2.21` (source tag & docs: [`github.com/invram-labs/invram-run/tree/v0.2.21`](https://github.com/invram-labs/invram-run/tree/v0.2.21)).

---

## 5. Release Bundle Integrity (`SHA-256` — Linux x86-64 & Experimental Windows x86-64)

Verify downloaded release binaries with `sha256sum -c SHA256SUMS.txt` (or `sha256sum --ignore-missing -c SHA256SUMS.txt` when downloading a single platform bundle):

| Artifact | Size | SHA-256 |
| :--- | :---: | :--- |
| `invram-run-v0.3.2-linux-x86_64.tar.gz` *(Linux Production)* | `2.88 MB` (`2.75 MiB`, `2,883,256 B`) | `3509785f5412f4bed5cb78efef7e77fff72da486625486f157affd387665cbfd` |
| `invram-run-v0.3.2-win64-x86_64.zip` *(Experimental — untested on live Windows GPU hardware)* | `3.51 MB` (`3.35 MiB`, `3,511,846 B`) | `ed4a7e64d04b1c57316e49921fe10c1f2406c4cbf6fe241d0af7a59716f0fd33` |
| `SHA256SUMS.txt` *(unified `3/3` release manifest)* | `279 B` | `ffc9847f8fd276b3af37d85ce66a598b2c5122bfe83f4904b1cecaef0e9163af` |
| `invram-run` *(inside Linux tarball)* | `406 KiB` (`416,048 B`) | `4be672dd99b10469e2f186df91e4b177810564dc827171ea80556c4798f45fed` |
| `libinvram_engine.so` *(inside Linux tarball)* | `579 KiB` (`592,912 B`) | `3acb90967c14ddfc7367a5f74a71f0def4208ac45206d6481769664f86827d23` |
| `invram-run.exe` *(inside Experimental Win64 zip)* | `1.42 MiB` (`1,484,387 B`) | `900b9c2c8e2c332dea116088ccd27b4113ca9d1243a8c91e8a3d03e99f95dc72` |
| `invram_engine.dll` *(inside Experimental Win64 zip)* | `1.46 MiB` (`1,534,440 B`) | `818afa9e84cfe8bbfbb9e74f82e2c759280a3a0aac75c660f2bef8760b0fdbf4` |
| `invram_native_sm_86.cubin` *(1 of `10/10` AOT `.cubin`s; byte-identical across Linux & Win64; total `9.61 MB` / `9.16 MiB` / `9,607,432 B`)* | `845 KiB` (`865,248 B`) | `7007ec44c114ad011f18959bcaccc3e8d132098e3cae3ee0fd2193339c341733` |
| `LICENSE` | `3.2 KiB` (`3,286 B`) | `a3a6d8b7a732d63f48bbf71c0242fce13768da4959a2b335767df84600cea5c3` |
| `invram_native_v030_rtx3060_receipt.json` *(archived live Linux RTX 3060 receipt)* | `9,700 B` | `a8d76bcc9bd871d33f371184d80757fe49f34d809093c5cadb21d192838c1a4b` |

---

## 6. Licensing & Legal Notice

- **InVRAM `invram-run` v0.3.2 Native Binary, Engine Library & `.g8d` Format:** Governed by the **InVRAM Labs Non-Converting Free Local / Commercial Binary License** (see [`LICENSE`](./LICENSE) — **Patent Pending** on InVRAM's packed format and runtime; **NO Apache-2.0 or MIT patent grant**). Free forever for local, personal, academic/research, and internal single-GPU evaluation. Commercial hosted APIs, multi-GPU production serving, and custom enterprise **`Crusher Pro™`** compression require a commercial license via [`enterprise@invram.ai`](mailto:enterprise@invram.ai).
- **Open Agent Benchmarks ([`invram-labs/agent-smoke-100`](https://github.com/invram-labs/agent-smoke-100) & [`agent-smoke-50`](https://github.com/invram-labs/agent-smoke-50)):** `Apache-2.0` (prompts & harness strictly).
- **Website & Commercial Licensing:** [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai)
