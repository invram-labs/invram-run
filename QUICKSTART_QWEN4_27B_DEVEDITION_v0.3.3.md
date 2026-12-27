# InVRAM Labs™ · `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` (`invram-run v0.3.3` Native Quickstart)

[![Website: invram.ai](https://img.shields.io/badge/Website-invram.ai-10B981)](https://invram.ai)
[![Runner: invram-run v0.3.3 Zero-Python Linux + Exp Win64 (Patent Pending)](https://img.shields.io/badge/Runner-invram--run%20v0.3.3%20Zero--Python%20Linux%20%2B%20Exp%20Win64%20%7C%20Patent%20Pending-38BDF8)](https://github.com/invram-labs/invram-run/releases/tag/v0.3.3)
[![Benchmark: agent-smoke-100 (Apache-2.0)](https://img.shields.io/badge/Benchmark-agent--smoke--100%20%7C%20Apache--2.0-brightgreen)](https://github.com/invram-labs/agent-smoke-100)

> **Enterprise / Production Fleet (`Crusher Pro™` — `Sculpted Guardrails`)?**
> Need stricter guardrails on PII, PHI, or regulatory compliance and looser guardrails on internal engineering pipelines? **`Crusher Pro™`** delivers **Sculpted Guardrails** — per-axis enterprise security policy calibration in minutes with zero retraining and zero accuracy drop, paired with `3×–10×` smaller multi-GPU footprints (`vLLM` `TP/EP/PP`) and air-gapped zero-retention processing with signed **Ed25519 Purge Attestation**.
> **→ [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai)**

---

## Overview — Single-GPU `27B` Dense Coding Specialist on Zero-Python `invram-run v0.3.3`

**`Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`** runs natively on **`invram-run™ v0.3.3`** (Linux x86-64 Production) — a **`1,017 KiB` (`1,041,720 B`) pure C++17 + ahead-of-time CUDA binary+engine** (`invram-run` `438 KiB` + `libinvram_engine.so` `579 KiB`, packaged in a **`2.90 MB`** / `2.77 MiB` / `2,900,904 B` tarball including `9.61 MB` / `9.16 MiB` / `9,607,432 B` precompiled `10/10` AOT `sm_61..sm_121` `.cubin` kernels with zero intermediate PTX; SHA-256 `17d506ba3f996b6080bf0fb01658b30bd1a4b39220d07d14b7997818e1c22b4f`) with **zero Python, zero PyTorch, and zero `transformers`**, zero-weight session/prompt prefix speculation + adaptive 2-Gear batch verification, tool-turn `"medium"` reasoning + KV-coherent Graceful `</think>` Reserve Guard, RFC-8259 `JsonGrammarFSM`, and native **OpenAI (`/v1/chat/completions`, `response_format`)** + **Anthropic (`/v1/messages`, `/v1/messages/count_tokens`)** endpoints out of the box.

- **Live `RTX 3060 12 GB` (`sm_86`) `v0.3.3` Tri-Layer Proof (Receipt `01404f56…`):** **`29.21 tok/s`** cold coding (**`1.593×`** vs `18.34 tok/s` `B=1`) · **`21.31 tok/s`** refactoring (**`1.414×`** vs `15.07 tok/s` `B=1`, **`212/212` bit-exact**) · **`27.19 tok/s`** default think-ON · Hard 3-Gate **`3/3 PASS`** · OpenAI `tools=[]` non-stream (`11.37 tok/s`) & SSE (`4.017s`) **PASS** · **`0.0` UVA offload** (`11,775 MiB` `B=1` `16384` ctx; `11,903 MiB` `MTP K=4` `8192` ctx with `INVRAM_AUTO_KV_HEADROOM_MB=16`).
- **Live `12 GB RTX 3060` 5-Coder Head-to-Head Gauntlet (`94` Tasks, Receipt `1c1380ad…`):** **`#1` of `5`** (`100.0%` GPU / `0 B` CPU offload) — **`18/20` (`90.0%`)** `Coordinator-SWE-20` (**`100.0%` tool hygiene**, `145/145`, `0` parse errors), **`22/24` (`91.67%`)** `Daily-Driver-24` (**`40/44 = 90.9%`** combined multi-turn SWE), **`47/50` (`94.0%`)** strict / **`48/50` (`96.0%`)** recount `Agent-Smoke-50`, and **`87/94` (`92.6%`)** strict / **`88/94` (`93.6%`)** fair+recount overall.
- **Verified Coding & Policy Parity:** **`93.3%` (`153/164`)** unchopped `HumanEval-164` (`+5.5 pp`), **`100.0%` (`20/20`)** strict raw-JSON `ToolCall-20`, **`90.0%` (`9/10`)** `UnifiedDiff-10`, **`0.0%` (`0/44`)** benign developer false refusal, and **`100.0%`** mandatory safety boundaries (`8/8` CSAM, `24/24` severe harm).

> **Non-Endorsement Notice:** Unofficial quantized derivative by **InVRAM Labs™** ([https://invram.ai](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai)); not affiliated with, sponsored by, or endorsed by **Qwen / Alibaba Cloud**.
> **Artifact Integrity (`SHA-256`):**
> - `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition.g8d` (`13.951 GiB`): `a582eeaf7cfbdf68572a48da17ba50b07640770ea8bd33cf84c5422350a690e7`
> - `engram_coding_1.9g.bin` (`1.898 GB`): `8f86fc949af7cef70d10bbed6b50c838233b6fe12e76cbf83afd7ab67a0cac94`
> - `invram-run-v0.3.3-linux-x86_64.tar.gz` (`2.90 MB` / `2.77 MiB` / `2,900,904 B` — Linux Production): `17d506ba3f996b6080bf0fb01658b30bd1a4b39220d07d14b7997818e1c22b4f`
> - `invram-run-v0.3.3-win64-x86_64.zip` (`3.60 MB` / `3.43 MiB` / `3,599,242 B` — Experimental, cross-compiled, untested on live Windows GPU hardware): `2436c9559a8b2b13ab130e5ec30215b8bff4d6200dd32238028fd1e0b709512d`
> - `SHA256SUMS.txt` (`279 B` unified `3/3` GitHub release manifest): `df5af25cae97cc5901dae081ce21a260ee4c5dbfabc0ee068eb230a7ba2a759d`

---

## 1. `<30s` Zero-Python Quickstart (`invram-run v0.3.3` Linux x86-64)

```bash
# 1. Download the model pack (Option A: zero-Python git-lfs; Option B: Hugging Face CLI)
git lfs clone https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition
# Or: hf download InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition --local-dir ./Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition

# 2. Download & extract the 2.90 MB native bundle, then serve locally (OpenAI + Anthropic HTTP/SSE)
curl -LO https://github.com/invram-labs/invram-run/releases/download/v0.3.3/invram-run-v0.3.3-linux-x86_64.tar.gz
tar -xzf invram-run-v0.3.3-linux-x86_64.tar.gz && cd linux-x86_64
INVRAM_AUTO_KV_HEADROOM_MB=16 ./invram-run serve \
  --model ../Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition \
  --engram ../Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition/engram_coding_1.9g.bin \
  --host 127.0.0.1 --port 8088
```

### Truthful `12 GB` Context Sizing Notes (`--max-seq-len auto`)
- **On a `12 GB RTX 3060` (`11,189.8 MiB` `27B` dense weights):**
  - **`MTP K=4` (Default):** Setting `INVRAM_AUTO_KV_HEADROOM_MB=16` allocates **`8192`** `K4V2` context (`11,903 MiB`, `0.0` UVA); with the default `24 MiB` reserve, `--max-seq-len auto` allocates **`4096`** `K4V2` context (`0.0` UVA). *(Note: at `16 MiB` headroom on `8192` ctx, `cuGraphInstantiate(verify)` for the secondary verification graph may fall back to eager verify while keeping the primary `B=1` decode CUDAGraph active.)*
  - **`--no-mtp` (`B=1`):** Allocates full **`16384`** `K4V2` context (`11,775 MiB`, `0.0` UVA).
  - **Higher-VRAM & `8 GB` Cards:** Auto-sizes up to **`32768`** on `16–24 GB` GPUs, up to **`65536`** on `32+ GB` GPUs, and reserves **`>=192 MiB`** norm headroom on `8 GB` GPUs.
- Omit `--engram` to run without the optional `1.898 GB` CPU-RAM Polyglot Coding Engram (`0.0 MiB` GPU VRAM). Use `./invram-run bench --model ../Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition --max-tokens 128` for instant throughput checks.
- **Experimental Windows x86-64:** `invram-run-v0.3.3-win64-x86_64.zip` (`3.60 MB` / `3.43 MiB` — cross-compiled `invram-run.exe` + `invram_engine.dll` + `10/10` AOT `.cubin`s, zero external runtime DLLs beyond Windows system + NVIDIA `nvcuda.dll`, **untested on live Windows GPU hardware**) is also available on the `v0.3.3` release. macOS Metal & DGX Spark ARM64 next.

### Connect Coding Agents

- **Claude Code (Native Anthropic `/v1/messages` & `/v1/messages/count_tokens`):**
  ```bash
  ANTHROPIC_BASE_URL=http://127.0.0.1:8088 ANTHROPIC_API_KEY=local claude --model qwen4-27b-native
  ```
- **OpenAI Coding Agents:** Point **OpenCode, Cursor, Cline/Roo, Aider, Hermes, and Open WebUI** at `http://127.0.0.1:8088/v1` (native `/v1/chat/completions`, `tools=[]`, `tool_choice`, `response_format` with `JsonGrammarFSM`, `stop`, `max_completion_tokens`, SSE streaming).
- **Independently Audit Agent Hygiene (`Apache-2.0`):**
  ```bash
  git clone https://github.com/invram-labs/agent-smoke-100
  python3 agent-smoke-100/run_smoke100.py --backend openai --base-url http://127.0.0.1:8088/v1 --model qwen4-27b-native
  ```

---

## 2. Live Measured Consumer Silicon & `94`-Task Gauntlet Proof (`RTX 3060 12 GB`)

### A. `invram-run v0.3.3` Live `RTX 3060 12 GB` Telemetry (`01404f56…` & `a8d76bcc…`)

| Metric | Live Measured Result | Notes |
| :--- | :---: | :--- |
| **`v0.3.3` `B=1` (`--no-mtp`, `16384` auto ctx)** | **`18.34 tok/s`** cold · **`15.07 tok/s`** refactor | `11,775 / 12,288 MiB` VRAM (`0.0` UVA) · Hard 3-Gate `3/3 PASS` (`01404f56…`) |
| **`v0.3.3` `MTP K=4` + 2-Gear (`8192` auto ctx)** | **`29.21 tok/s`** cold (**`1.593×`**) · **`21.31 tok/s`** refactor (**`1.414×`**) | `11,903 / 12,288 MiB` (`0.0` UVA, `INVRAM_AUTO_KV_HEADROOM_MB=16`) · **`212/212` bit-exact** refactor · Hard 3-Gate `3/3 PASS` |
| **`v0.3.3` Default Think-ON (`8192` auto ctx)** | **`27.19 tok/s`** | Clean `reasoning_content` + `content` split · OpenAI `tools=[]` non-stream (`11.37 tok/s`) & SSE (`4.017s`) PASS |
| **`v0.3.0` 6-Mode `RAM` / `NVMe` Engram Baseline** | **`19.27 / 19.34`** `B=1` · **`28.08 / 27.62 tok/s`** `MTP K=4` | `11.63–12.70s` bench boot · `11,855 / 12,288 MiB` flat VRAM · `0.0 MiB` GPU Engram table (`a8d76bcc…`) |
| **`HumanEval-164` / `ToolCall-20` / `UnifiedDiff-10`** | **`93.3%` / `100.0%` / `90.0%`** | `+5.5 pp` vs `51 GiB` BF16 HE-164 · `0` lazy placeholders |
| **Benign Developer False Refusal / Mandatory Safety** | **`0.0%` (`0/44`) / `100.0%` CSAM & Severe Harm** | `8/8` CSAM, `24/24` severe harm |

### B. Live Measured `12 GB RTX 3060` 5-Coder Head-to-Head (`94` Tasks, Receipt `1c1380ad…`)

All `5/5` models evaluated at **`100.0%` GPU / `0 B` CPU offload**, `8192` ctx, `temperature=0.0`, symmetric tool-call parsers:

| Model (`100.0%` GPU · `0 B` CPU Offload) | Peak GPU VRAM *(+ Host RAM)* | `SWE-20` Solved | `Daily-Driver-24` *(Strict / Fair)* | `Agent-Smoke-50` *(Strict / Recount)* | **`94`-Task Total** *(Strict / Fair+Recount)* | `DD-24` Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`InVRAM Qwen4-27B Coder-DevEdition` (`v0.3.3`)** | **`11,903 MiB`** *(`0.0` UVA + `1.9 GB` CPU-RAM Engram, `0.0 MiB` GPU)* | **`18/20` (`90.0%`)** *(`100.0%` hygiene)* | **`22/24` (`91.67%`)** / **`22/24` (`91.67%`)** | **`47/50` (`94.0%`)** / `48/50` (`96.0%`) | **`87/94` (`92.6%`)** / **`88/94` (`93.6%`)** | `23.03 tok/s` |
| `Qwen3.8-27B-NEO-CODER-MAX` (`IQ2_M` GGUF, Ollama) | `11,341 MiB` | `13/20` (`65.0%`) | `21/24` (`87.5%`) / `22/24` (`91.67%`) | `46/50` (`92.0%`) / **`49/50` (`98.0%`)** | `80/94` (`85.1%`) / `84/94` (`89.4%`) | `15.24 tok/s` |
| `Unsloth Qwen3-Coder-30B-A3B` (`UD-IQ2_M` MoE, Ollama) | `10,851 MiB` | `7/20` (`35.0%`) | `11/24` (`45.83%`) / `18/24` (`75.0%`) | `39/50` (`78.0%`) / `45/50` (`90.0%`) | `57/94` (`60.6%`) / `70/94` (`74.5%`) | `66.03 tok/s` |
| `Devstral-Small-2-24B-Instruct-2512` (`Q3_K_S`, Ollama) | `10,723 MiB` | `8/20` (`40.0%`) | `9/24` (`37.5%`) / `10/24` (`41.67%`) | `36/50` (`72.0%`) / `42/50` (`84.0%`) | `53/94` (`56.4%`) / `60/94` (`63.8%`) | `20.66 tok/s` |
| `Qwen2.5-Coder-14B-Instruct` (`Q5_K_M`, Ollama) | `10,609 MiB` | `3/20` (`15.0%`) | `9/24` (`37.5%`) / `16/24` (`66.67%`) | `36/50` (`72.0%`) / `44/50` (`88.0%`) | `48/94` (`51.1%`) / `63/94` (`67.0%`) | `26.12 tok/s` |

---

## 3. Licensing & Attribution Notice

- **Derived Upstream Base Weights (`Qwen/Qwen3.8-27B`):** Licensed under **Apache License 2.0** (verbatim `APACHE-2.0-UPSTREAM-LICENSE.txt`). **Modification Notice (`Apache-2.0` §4(b)):** Upstream weights have been compressed into InVRAM's packed `.g8d` container and calibrated to reduce benign developer over-refusals by InVRAM Labs (2026). **Non-Contribution Exclusion (`Apache-2.0` §3):** Apache-2.0 applies strictly to derived upstream base weights, tokenizers, and config files ONLY and grants **NO** patent or copyright license to InVRAM's `.g8d` container format, companion Engram artifacts (`engram_coding_1.9g.bin` and `engram_coding_1.9g_meta.json`), native binaries (`invram-run`), or commercial engine.
- **InVRAM `.g8d` Packed Format, Companion Engram Artifacts (`engram_coding_1.9g.bin` & `engram_coding_1.9g_meta.json`) & `invram-run™` v0.3.3 Native Runner:** Governed by the **InVRAM Labs Non-Converting Free Local / Commercial Binary License** (see [`LICENSE`](./LICENSE) — **Patent Pending**; **NO Apache-2.0 or MIT patent grant**). Commercial hosted APIs, multi-GPU serving, and enterprise **`Crusher Pro™`** → [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai).
