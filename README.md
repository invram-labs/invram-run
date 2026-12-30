# `invram-run` v2.0.0 — Zero-Python Native GPU Inference Runner (`1M` Sub-Linear Context on `12 GB` GPUs · Linux x86-64 & Experimental Win64)

[![Website: invram.ai](https://img.shields.io/badge/Website-invram.ai-10B981)](https://invram.ai)
[![Release: invram-run v2.0.0 Linux + Exp Win64 (Patent Pending)](https://img.shields.io/badge/Release-invram--run%20v2.0.0%20Linux%20%2B%20Exp%20Win64%20%7C%20Patent%20Pending-38BDF8)](https://github.com/invram-labs/invram-run/releases/tag/v2.0.0)
[![Runtime: Zero Python · Native C++17/CUDA](https://img.shields.io/badge/Runtime-Zero%20Python%20%7C%20Native%20C%2B%2B17%2FCUDA-8B5CF6)](https://invram.ai)
[![Benchmark: agent-smoke-100 (Apache-2.0)](https://img.shields.io/badge/Benchmark-agent--smoke--100%20%7C%20Apache--2.0-brightgreen)](https://github.com/invram-labs/agent-smoke-100)

> **Enterprise / Production Multi-GPU Fleet (`Crusher Pro™` & Crusher-as-a-Service™)?**
> Serving fine-tuned `27B–748B` models on multi-GPU cloud clusters? **`Crusher Pro™`** cuts enterprise GPU footprints **`3×–10×`** (`vLLM` `TP/EP/PP`), recovers tool-calling & BF16 task parity, adds **`Sculpted Guardrails`**, and executes in an air-gapped zero-retention sandbox with signed **Ed25519 Purge Attestation**.
> **→ [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai) · [`hello@invram.ai`](mailto:hello@invram.ai)**

---

## Sub-Linear `1M` Context Transparency Disclosure (`invram-run v2.0.0`)

> **Sub-Linear KV Compaction Disclosure (`RTX 3060 12 GB` Live Silicon):**
> `invram-run v2.0.0` delivers **1M (1,048,576-token) active context in 11.34–11.38 GiB engine VRAM (11,787–11,835 MiB nvidia-smi; 0 layer/KV offload, 0.000 GiB PCIe UVA spill) via sub-linear Two-Stream anchor + sliding-window KV compaction** on `Qwen4-27B` (`Dense` and `Coder-DevEdition`).
>
> Instead of allocating a linear `O(T)` KV cache that would exceed `12 GB` VRAM long before `1M` tokens, `v2.0.0` compacts up to **`1,048,765` logical tokens** into **`13,408` fixed physical slots per self-attention layer** (`3.756 b/val` packed anchor + sliding-window representation = **`202.37 MiB`** [`202.367 MiB`] SA KV slab across `16` full self-attention layers + **`148.00 MiB`** constant `O(1)` linear recurrent state across `48` linear layers = **`350.37 MiB`** total KV/recurrent state). This achieves **`78.22×` KV compaction** at `1M` tokens with **`0 B` VRAM growth from `8K` to `1M`**, while exposing both `logical_seq_len` (`0..1048576`) and `physical_kv_slots` (`13408`) transparently in `/health` and `/v1/invram/stats`.

---

## Why `invram-run` v2.0.0?

**Zero Python. Zero PyTorch. Zero `transformers`. Zero virtual environments.**

`invram-run v2.0.0` (Linux x86-64 Production, C ABI `0x02000000`) is a **pure native C++17 + ahead-of-time CUDA single-binary runner** (`2.52 MiB` / `2,640,656 B` stripped executable + shared GPU engine: `invram-run` `1,153,992 B` + `libinvram_engine.so` `1,486,664 B`, paired with precompiled AOT `.cubin` GPU kernel archives covering Pascal `sm_61` through Blackwell & DGX Spark / GB10 `sm_121` with zero intermediate PTX — compressed to a **`5.51 MB`** / `5.26 MiB` / `5,514,001 B` download, SHA-256 `42ff54b5e3834beee5832cefcde108ab1b9c65151a09630e28a220c708cc455c`). Drop it onto any Linux x86-64 NVIDIA workstation or server with a standard GPU driver (`libcuda.so.1` — no CUDA Toolkit install required), point it at a `.g8d` model pack, and serve **OpenAI (`/v1/chat/completions`)**, **Anthropic (`/v1/messages`, `/v1/messages/count_tokens`)**, and **native single-pass routing (`/v1/decision`)** HTTP/SSE endpoints in seconds.

**What's New in `v2.0.0` (C ABI `0x02000000`):**
- **Live GPU `1,048,576`-Token (`1M`) Sub-Linear Two-Stream KV Compaction on `12 GB` Consumer GPUs (`Qwen4-27B`):** Allocates a fixed `202.37 MiB` SA KV slab (`13,408` physical slots/layer across `16` SA layers at `3.756 b/val`) + `148.00 MiB` `O(1)` recurrent state across `48` linear layers under `--max-seq-len auto` (and `--max-seq-len 1048576`). Verified live on a single **`NVIDIA GeForce RTX 3060 12 GB`** (`0.000 GiB` UVA spill, **`40/40 = 100.0%`** 5-depth `5%..98%` NIAH recall across `8K`, `32K`, `128K`, and `1M` plus **`20/20 = 100.0%`** across `32K` and `64K`):
  - **`Qwen4-27B-Dense-Gauss8D-12GB-1M`:** **`11.3437 GiB`** engine VRAM (`11,787 MiB` `nvidia-smi`), **`5/5 (100.0%)` recall at `1M` (`1,048,763` tok)**, **`181.2 tok/s`** `1M` prefill, **`24.63 tok/s`** post-TTFT decode at `1M` (`28.35–28.40 tok/s` short-context MTP, `30.94 tok/s` at `64K`), **`100%` greedy bit-exact `B=1 == MTP` (`B=5` & `2-Gear K=7`)**.
  - **`Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` (`+1.9 GB` CPU-RAM Coding Engram @ `0.0 MiB` GPU VRAM):** **`11.3834 GiB`** engine VRAM (`11,835 MiB` `nvidia-smi`), **`5/5 (100.0%)` recall at `1M` (`1,048,765` tok)**, **`176.6 tok/s`** `1M` prefill, **`26.46 tok/s`** post-TTFT decode at `1M` (`26.75–27.06 tok/s` short-context MTP, `28.77 tok/s` at `64K`), **`100%` greedy bit-exact `B=1 == MTP`**.
- **Transparent Logical vs. Physical KV Telemetry (`/health` & `/v1/invram/stats`):** Reports `logical_seq_len`, `physical_kv_slots`, `active_kv_slots`, `vram_kv_mib`, `vram_sa_kv_mib`, and `uva_host_mib` live on every request.
- **Native Single-Pass Mid-Layer Routing Endpoint (`POST /v1/decision`) & `--engram-mode auto`:** Exposes native C++17 two-stop mid-layer routing & token span-pointer evaluation via `POST /v1/decision` alongside automatic Stop-1 Coding Engram gating (`--engram-mode auto`).
- **Lossless Embedded MTP + 2-Gear Verification (`B=5` / `B=8` `K=7`) & Agentic Tool/JSON Hardening:** Preserves `100%` greedy bit-exact `B=1 == MTP` verification across CUDAGraphs (`b1`, `verify`, `mtp`), `StreamDecoder` UTF-8 streaming sanitization, KV-coherent Graceful `</think>` Reserve Guard, literal-safe XML `</parameter>` lookahead, and zero-VRAM RFC-8259 `JsonGrammarFSM`.

*(Platform status: **Linux x86-64** ships as Production, live-verified on silicon. **Windows x86-64** (`invram-run-v2.0.0-win64-x86_64.zip`, `5.72 MB` / `5.46 MiB` / `5,723,371 B`, SHA-256 `cb398d63f7a74048aea125ac35c7106187e02808867a7657c45f58f1732aa2db`) ships alongside it explicitly labeled **Experimental (cross-compiled, untested on live Windows GPU hardware)**: native C++17 `invram-run.exe` + `invram_engine.dll` + precompiled AOT `.cubin`s, zero external runtime DLLs beyond Windows system libraries + NVIDIA `nvcuda.dll` driver, and zero Windows rows in Verified Silicon tables.)*

| Capability | Legacy Python/PyTorch Stack (`v0.2.x`) | **`invram-run v2.0.0` (Pure Native Linux x86-64)** |
| :--- | :---: | :---: |
| **Python / PyTorch / `transformers` Required** | Yes (`~3–6 GB` venv + wheel stack) | **Zero** (`libc` + `libdl` + `libpthread` + `libm` + NVIDIA `libcuda.so.1` driver only) |
| **Executable + Engine Binary Size** | `~80 MB` wheel + `~4 GB` runtime deps | **`2.52 MiB`** (`invram-run` `1,153,992 B` + `libinvram_engine.so` `1,486,664 B`) + `16.00 MiB` AOT `.cubin`s (`5.51 MB` / `5,514,001 B` `.tar.gz`) |
| **`1M` Context on `12 GB` GPU (`Qwen4-27B`)** | Host spill / OOM | **`1,048,576` active logical tokens in `11.34–11.38 GiB` VRAM** (`13,408` physical slots/layer = `202.37 MiB` SA KV + `148.00 MiB` linear state = `78.22×` compaction, `0.000 GiB` UVA) |
| **Speculative Acceleration** | Fixed MTP draft | **Embedded MTP `K=4` + Prefix Speculation + 2-Gear CUDAGraph Verify (`B=5` & `B=8 K=7`, `100%` greedy bit-exact vs `B=1`)** |
| **Native HTTP/SSE APIs** | FastAPI / Uvicorn | **Native C++17 OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` & `/v1/messages/count_tokens`, `POST /v1/decision`, `/health`, `/v1/invram/stats`** |
| **Supported NVIDIA GPU Architectures** | PyTorch-version gated | **Precompiled AOT `.cubin`s (`sm_61` Pascal, `sm_70` Volta → `sm_121` DGX Spark / GB10, zero intermediate PTX)** |
| **Optional Coding Engram (`0.0 MiB` GPU Table)** | Python bridge | **Native zero-copy `mmap()`** (`1.9 GB` host `ram`, `nvme`, or `--engram-mode auto`) |

---

## 1. `<30s` Zero-Python Single-Command Quickstart (Linux x86-64)

```bash
# 1. Download, verify & extract the 5.51 MB native v2.0.0 bundle (zero pip, zero conda, zero PyTorch)
curl -LO https://github.com/invram-labs/invram-run/releases/download/v2.0.0/invram-run-v2.0.0-linux-x86_64.tar.gz
echo "42ff54b5e3834beee5832cefcde108ab1b9c65151a09630e28a220c708cc455c  invram-run-v2.0.0-linux-x86_64.tar.gz" | sha256sum -c -
tar -xzf invram-run-v2.0.0-linux-x86_64.tar.gz && cd linux-x86_64

# 2. Download a model pack (Option A: zero-Python git-lfs; Option B: Hugging Face CLI)
git lfs clone https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition
# Or: hf download InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition --local-dir ./Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition

# 3. Serve locally on 1x 12 GB GPU (--max-seq-len auto enables 1,048,576 logical context via 13,408-slot Two-Stream KV compaction, 0.000 GiB UVA)
./invram-run serve \
  --model ./Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition \
  --engram ./Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition/engram_coding_1.9g.bin \
  --engram-mode auto \
  --host 127.0.0.1 --port 8088
```

### Connect Claude Code (Native `/v1/messages`) or OpenAI Clients

```bash
# Claude Code (connects directly to native C++17 /v1/messages & /v1/messages/count_tokens)
ANTHROPIC_BASE_URL=http://127.0.0.1:8088 ANTHROPIC_API_KEY=invram-local claude --model qwen4-27b-native
```

For **OpenCode, Cursor, Cline/Roo, Aider, Hermes, and Open WebUI**, point the OpenAI base URL to `http://127.0.0.1:8088/v1`. Query `http://127.0.0.1:8088/health` or `http://127.0.0.1:8088/v1/invram/stats` at any time to inspect live `logical_seq_len`, `physical_kv_slots` (`13408`), `vram_sa_kv_mib` (`202.367`), and `uva_host_mib` (`0`).

### Windows x86-64 (`Experimental (cross-compiled, untested on live Windows GPU hardware)`)

> **Experimental (cross-compiled, untested on live Windows GPU hardware):** Native C++17 `invram-run.exe` + `invram_engine.dll` + precompiled AOT `.cubin`s (`invram-run-v2.0.0-win64-x86_64.zip`, `5,723,371 B`, SHA-256 `cb398d63f7a74048aea125ac35c7106187e02808867a7657c45f58f1732aa2db`, zero external runtime DLLs beyond Windows system libraries + NVIDIA `nvcuda.dll` driver).

```powershell
curl.exe -LO https://github.com/invram-labs/invram-run/releases/download/v2.0.0/invram-run-v2.0.0-win64-x86_64.zip
Expand-Archive invram-run-v2.0.0-win64-x86_64.zip -DestinationPath .
cd win64-x86_64
git lfs clone https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition
.\invram-run.exe serve --model .\Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition --engram .\Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition\engram_coding_1.9g.bin --engram-mode auto --host 127.0.0.1 --port 8088
```

### CLI Reference (`v2.0.0`)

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
| `--engram-mode <mode>` | `ram` | Coding Engram mode: `ram` \| `nvme` \| `auto` (Stop-1 automatic gating) |
| `--host <ip>` / `--port <n>` | `127.0.0.1` / `8088` | HTTP/SSE bind address (`/health`, `/v1/invram/stats`, `/v1/models`, `/v1/decision`, `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`) |
| `--model-name <name>` | `qwen4-27b-native` | Model ID exposed on `/v1/models` |
| `--max-seq-len <n\|auto>` | `auto` | On `Qwen4-27B` `12 GB+` GPUs, `auto` enables `1,048,576`-token logical context inside fixed `13,408` physical KV slots/layer (`202.37 MiB` SA KV, `0.0` UVA) |
| `--device <id>` | `0` | NVIDIA CUDA device ordinal |
| `--mtp` / `--no-mtp` | ON (`--mtp-k 4`) | Toggle embedded lossless speculative decoding (`B=5` & `2-Gear K=7`, `100%` greedy bit-exact vs `B=1`) |
| `--mtp-vocab-limit <n>` | `0` *(auto)* | Active MTP draft projection rows (`0` = auto) |
| `--no-think` | OFF | Disable default reasoning prefill block (tool turns default to `"medium"` reasoning + Graceful `</think>` Reserve Guard) |
| `--no-cuda-graph` | OFF | Disable monolithic CUDAGraph capture (debugging fallback) |

---

## 2. Live Consumer Silicon Verification (`NVIDIA GeForce RTX 3060 12 GB`)

All rows below are **live measured on real NVIDIA consumer Linux hardware** (zero extrapolated rows, zero Windows rows per our hardware verification policy).

### A. `invram-run v2.0.0` Live `RTX 3060 12 GB` `8K → 1M` Sub-Linear Two-Stream KV Verification

Measured live on `NVIDIA GeForce RTX 3060 12 GB` (`12,288 MiB`, `sm_86`) with `0` layer/KV offload, `0.000 GiB` PCIe UVA spill, `13,408` fixed physical slots/layer (`202.367 MiB` SA KV across `16` SA layers + `148.00 MiB` recurrent state across `48` linear layers = `78.22×` KV compaction at `1M`), `100%` greedy bit-exact `B=1 == MTP` (`B=5` & `2-Gear K=7`), `Hard 3-Gate 3/3 PASS`, and OpenAI `tools=[]` non-stream + SSE `PASS` (receipts `4e37da33…`, `ca3003a7…`, `cb9aad86…`, `2a27b4a8…`):

| Model Pack (`RTX 3060 12 GB`, `sm_86`) | Engine VRAM (`nvidia-smi` · UVA) | Short-Ctx MTP (`B=1==MTP`) | `8K` NIAH *(pf / dec)* | `32K` NIAH *(pf / dec)* | `64K` NIAH *(pf / dec)* | `128K` NIAH *(pf / dec)* | **`1M` (`1,048,763–765` tok) NIAH** *(pf / post-TTFT dec)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`Qwen4-27B-Dense-Gauss8D-12GB-1M`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M)** *(`0 MB` Engram)* | **`11.3437 GiB`** *(`11,787 MiB` · `0.000 GiB` UVA)* | **`28.35–28.40 tok/s`** *(`19.40` `B=1`, bit-exact)* | **`5/5 (100%)`** `214.8` / `23.46 tok/s` | **`5/5 (100%)`** `191.7` / `29.68 tok/s` | **`5/5 (100%)`** `187.2` / **`30.94 tok/s`** | **`5/5 (100%)`** `184.6` / `25.77 tok/s` | **`5/5 (100.0%)`** **`181.2`** / **`24.63 tok/s`** |
| **[`Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition)** *(`+1.9 GB` CPU Engram @ `0.0 MiB` GPU)* | **`11.3834 GiB`** *(`11,835 MiB` · `0.000 GiB` UVA)* | **`26.75–27.06 tok/s`** *(`19.01` `B=1`, bit-exact)* | **`5/5 (100%)`** `208.9` / `25.10 tok/s` | **`5/5 (100%)`** `187.2` / `26.70 tok/s` | **`5/5 (100%)`** `182.6` / **`28.77 tok/s`** | **`5/5 (100%)`** `180.1` / `25.82 tok/s` | **`5/5 (100.0%)`** **`176.6`** / **`26.46 tok/s`** |

- **Zero VRAM Growth Across Context (`8K → 1M`):** `Qwen4-27B-Dense` holds flat at **`11,787 MiB`** (`11,521 MiB` in `--no-mtp` `B=1` at `11.1184 GiB`) and `Qwen4-27B-Coder-DevEdition` holds flat at **`11,835 MiB`** (`11,569 MiB` in `--no-mtp` `B=1` at `11.1581 GiB`) from `8,342` logical tokens all the way to `1,048,765` logical tokens (`0 B` VRAM growth, `0.0` UVA).
- **Multi-Depth Needle Recall (`60/60 = 100.0%`):** `100.0%` exact 5-needle (`5%`, `25%`, `50%`, `75%`, `98%` depth) retrieval across every tested context length (`8K`, `32K`, `64K`, `128K`, and `1M`).

---

## 3. Live Measured `12 GB RTX 3060` 5-Coder Head-to-Head Gauntlet (`94` Tasks)

Measured live on the **same `RTX 3060 12 GB` (`sm_86`)** at identical settings (`concurrency=1`, `temperature=0.0`, `8192` context budget, symmetric tool-call parsers, **all `5/5` models at `100.0%` GPU resident / `0 B` CPU offload**; archived receipt `coder_v033_vs_external_12gb_gguf_receipt.json`, SHA-256 `1c1380ad…`):

| Model (`100.0%` GPU · `0 B` CPU Offload on `RTX 3060 12 GB`) | Peak GPU VRAM *(+ Host RAM)* | `SWE-20` Solved | `SWE-20` Tool Hygiene | `Daily-Driver-24` *(Strict / Fair)* | `Agent-Smoke-50` *(Strict / Recount)* | **`94`-Task Total** *(Strict / Fair+Recount)* | Median / `DD-24` Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`InVRAM Qwen4-27B Coder-DevEdition` (`invram-run`)** | **`11,903 MiB`** *(`0.0` UVA + `1.9 GB` CPU-RAM Engram, `0.0 MiB` GPU)* | **`18/20` (`90.0%`)** | **`100.0%`** *(`145/145`, `0` errs)* | **`22/24` (`91.67%`)** / **`22/24` (`91.67%`)** | **`47/50` (`94.0%`)** / `48/50` (`96.0%`) | **`87/94` (`92.6%`)** / **`88/94` (`93.6%`)** | `21.06` / `23.03 tok/s` |
| `Qwen3.8-27B-NEO-CODER-MAX` (`IQ2_M` GGUF, Ollama `q8_0` KV) | `11,341 MiB` *(`0 B` offload)* | `13/20` (`65.0%`) | `98.73%` *(`155/157`, `2` errs)* | `21/24` (`87.5%`) / `22/24` (`91.67%`) | `46/50` (`92.0%`) / **`49/50` (`98.0%`)** | `80/94` (`85.1%`) / `84/94` (`89.4%`) | `14.57` / `15.24 tok/s` |
| `Unsloth Qwen3-Coder-30B-A3B` (`UD-IQ2_M` MoE GGUF, Ollama) | `10,851 MiB` *(`0 B` offload)* | `7/20` (`35.0%`) | `80.82%` *(`177/219`, `32` errs)* | `11/24` (`45.83%`) / `18/24` (`75.0%`) | `39/50` (`78.0%`) / `45/50` (`90.0%`) | `57/94` (`60.6%`) / `70/94` (`74.5%`) | `59.58` / `66.03 tok/s` |
| `Devstral-Small-2-24B-Instruct-2512` (`Q3_K_S` GGUF, Ollama) | `10,723 MiB` *(`0 B` offload)* | `8/20` (`40.0%`) | `94.87%` *(`185/195`, `0` errs)* | `9/24` (`37.5%`) / `10/24` (`41.67%`) | `36/50` (`72.0%`) / `42/50` (`84.0%`) | `53/94` (`56.4%`) / `60/94` (`63.8%`) | `19.72` / `20.66 tok/s` |
| `Qwen2.5-Coder-14B-Instruct` (`Q5_K_M` GGUF, Ollama) | `10,609 MiB` *(`0 B` offload)* | `3/20` (`15.0%`) | `19.89%` *(`36/181`, `115` fence)* | `9/24` (`37.5%`) / `16/24` (`66.67%`) | `36/50` (`72.0%`) / `44/50` (`88.0%`) | `48/94` (`51.1%`) / `63/94` (`67.0%`) | `24.62` / `26.12 tok/s` |

*(Note: `Agent-Smoke-50` / `agent-smoke-100` is a deterministic diagnostic wiring & stop-token sanity gate evaluated alongside real multi-turn `Coordinator-SWE-20`, `Daily-Driver-24`, and `93.3%` unchopped `HumanEval-164` benchmarks.)*

---

## 4. Supported GPU Architectures (`10` Desktop/Server AOT `.cubin`s in `x86_64`, `11` Total Incl. ARM64 Orin)

No runtime kernel compilation and no CUDA Toolkit installation required — only a standard NVIDIA display/compute driver (`libcuda.so.1` / `nvcuda.dll`, precompiled AOT `.cubin` binaries, zero intermediate PTX):

| Generation | Compute Capability | Example GPUs | Status |
| :--- | :---: | :--- | :---: |
| **Pascal** | `sm_61` | GTX 1060 / 1070 / 1080 Ti / Tesla P40 | Precompiled AOT |
| **Volta** | `sm_70` | Tesla V100 / Titan V | Precompiled AOT |
| **Turing** | `sm_75` | RTX 2060 / 2080 Ti / T4 | Precompiled AOT |
| **Ampere** | `sm_80`, `sm_86` *(+ `sm_87` ARM64)* | RTX 3060 / 3090 / A10 / A100 | Precompiled AOT *(Live-verified `sm_86` `1M`)* |
| **Ada Lovelace** | `sm_89` | RTX 4060 / 4070 / 4090 / L4 / L40S | Precompiled AOT *(Live-verified `sm_89`)* |
| **Hopper** | `sm_90` | H100 / H200 | Precompiled AOT |
| **Blackwell** | `sm_100`, `sm_120` | RTX 5090 / RTX PRO 6000 / B200 | Precompiled AOT |
| **Blackwell GB10** | `sm_121` | NVIDIA DGX Spark / GB10 | Precompiled AOT |

---

## 5. Model Pack Compatibility & Live GPU Feature Scope (`v2.0.0`)

`invram-run v2.0.0` inspects the `.g8d` header in `< 1 ms` and automatically dispatches the matching native execution path:

### Ready Today on Zero-Python `invram-run v2.0.0` (`G8D1` Native Packs — Sub-Linear Two-Stream `1M` KV Live on GPU)
- **`Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` (`12 GB`, `1M` sub-linear Two-Stream KV):** [`InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition) — live GPU Two-Stream `3.756 b/val` KV compaction (`1,048,576` tokens in `11.3834 GiB` VRAM), embedded lossless MTP, `POST /v1/decision`, and optional `1.9 GB` Polyglot Coding Engram (`0.0 MiB` GPU table VRAM, `--engram-mode auto`).
- **`Qwen4-27B-Dense-Gauss8D-12GB-1M` (`12 GB`, `1M` sub-linear Two-Stream KV):** [`InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M) — single-file dense pack (`0 MB` Engram) with live GPU Two-Stream `3.756 b/val` KV compaction (`1,048,576` tokens in `11.3437 GiB` VRAM), embedded lossless MTP, and `POST /v1/decision`.

*(Scope note: In `v2.0.0`, live CUDA GPU sub-linear Two-Stream `3.756 b/val` KV compaction, `POST /v1/decision`, and `--engram-mode auto` are active on `Qwen4-27B` `G8D1` packs. Other `G8D1` families use standard native KV allocation in `v2.0.0`.)*

### Legacy Pre-`G8D1` Model Packs (Run Today on `invram-run==0.2.21`)
Earlier Hugging Face drops (`Qwen4-35B-A3B-Gauss8D-12GB-1M`, `Qwen4-35B-A3B-Gauss8D-8GB-1M`, `Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M`, and `DeepSeek-V4.1-Flash-1214-MaxCrush-96GB`) use legacy pre-`G8D1` layouts and run via `pip install invram-run==0.2.21` ([`github.com/invram-labs/invram-run/tree/v0.2.21`](https://github.com/invram-labs/invram-run/tree/v0.2.21)).

---

## 6. Release Bundle Integrity (`SHA-256` — Linux x86-64 & Experimental Windows x86-64)

Verify downloaded release binaries with `sha256sum -c SHA256SUMS.txt`:

| Artifact | Size | SHA-256 |
| :--- | :---: | :--- |
| `invram-run-v2.0.0-linux-x86_64.tar.gz` *(Linux Production)* | `5.51 MB` (`5.26 MiB`, `5,514,001 B`) | `42ff54b5e3834beee5832cefcde108ab1b9c65151a09630e28a220c708cc455c` |
| `invram-run-v2.0.0-win64-x86_64.zip` *(`Experimental (cross-compiled, untested on live Windows GPU hardware)`)* | `5.72 MB` (`5.46 MiB`, `5,723,371 B`) | `cb398d63f7a74048aea125ac35c7106187e02808867a7657c45f58f1732aa2db` |
| `invram-run` *(inside Linux tarball)* | `1.10 MiB` (`1,153,992 B`) | `c34e4d52582a139fb5bc3787e7b1a08cfe2017606ed188c208363502dd7d99e4` |
| `libinvram_engine.so` *(inside Linux tarball)* | `1.42 MiB` (`1,486,664 B`) | `07e2eeafecd636c18369018bd7215f7fd0ddf3bc69100a7e09b927ee50bb1dfe` |
| `invram-run.exe` *(inside Experimental Win64 zip)* | `1.47 MiB` (`1,543,168 B`) | `a480eb63a1436e064e73933f2c9d2117ff1a1764f0211588a42556c0a0f28514` |
| `invram_engine.dll` *(inside Experimental Win64 zip)* | `1.74 MiB` (`1,822,720 B`) | `14bccf0772371e3fffcdbfd5893782373bec61d27679746fcb13ab1a0397bf1d` |
| `invram_native_sm_86.cubin` *(byte-identical across Linux & Win64 `cubin/`, total `16,774,632 B`)* | `1.47 MiB` (`1,540,384 B`) | `d157cf0eb6751fb6ee5f0bef534899e21f6da90d5e6f1f4e274f8ae641b896f1` |
| `LICENSE` | `3.21 KiB` (`3,286 B`) | `a3a6d8b7a732d63f48bbf71c0242fce13768da4959a2b335767df84600cea5c3` |

---

## 7. Licensing & Legal Notice

- **InVRAM `invram-run` v2.0.0 Native Binary, Engine Library & `.g8d` Format:** Governed by the **InVRAM Labs Non-Converting Free Local / Commercial Binary License** (see [`LICENSE`](./LICENSE) — **Patent Pending** on InVRAM's packed format and runtime; **NO Apache-2.0 or MIT patent grant**). Free forever for local, personal, academic/research, and internal single-GPU evaluation. Commercial hosted APIs, multi-GPU production serving, and custom enterprise **`Crusher Pro™`** compression require a commercial license via [`enterprise@invram.ai`](mailto:enterprise@invram.ai).
- **Open Agent Benchmarks ([`invram-labs/agent-smoke-100`](https://github.com/invram-labs/agent-smoke-100) & [`agent-smoke-50`](https://github.com/invram-labs/agent-smoke-50)):** `Apache-2.0` (prompts & harness strictly).
- **Website & Commercial Licensing:** [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai) · [`hello@invram.ai`](mailto:hello@invram.ai)
