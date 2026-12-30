# InVRAM Labs™ · `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` (`invram-run v2.0.0` Native `1M`-Context Quickstart)

[![Website: invram.ai](https://img.shields.io/badge/Website-invram.ai-10B981)](https://invram.ai)
[![Runner: invram-run v2.0.0 Zero-Python Linux + Exp Win64 (Patent Pending)](https://img.shields.io/badge/Runner-invram--run%20v2.0.0%20Zero--Python%20Linux%20%2B%20Exp%20Win64%20%7C%20Patent%20Pending-38BDF8)](https://github.com/invram-labs/invram-run/releases/tag/v2.0.0)
[![Benchmark: agent-smoke-100 (Apache-2.0)](https://img.shields.io/badge/Benchmark-agent--smoke--100%20%7C%20Apache--2.0-brightgreen)](https://github.com/invram-labs/agent-smoke-100)

> **Enterprise / Production Fleet (`Crusher Pro™` & Crusher-as-a-Service™)?**
> Need `3×–10×` smaller multi-GPU footprints (`vLLM` `TP/EP/PP`), **`Sculpted Guardrails`**, or air-gapped zero-retention compression with signed **Ed25519 Purge Attestation**?
> **→ [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai) · [`hello@invram.ai`](mailto:hello@invram.ai)**

---

## Overview & Sub-Linear `1M` KV Transparency Disclosure

**`Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`** runs natively on **`invram-run™ v2.0.0`** (Linux x86-64 Production, C ABI `0x02000000`) — a **`5.51 MB` (`5,514,001 B`) pure C++17 + ahead-of-time CUDA native bundle** (`invram-run` `1,153,992 B` + `libinvram_engine.so` `1,486,664 B` + precompiled AOT `.cubin` GPU kernels across `sm_61..sm_121` with zero intermediate PTX; SHA-256 `42ff54b5e3834beee5832cefcde108ab1b9c65151a09630e28a220c708cc455c`) with **zero Python, zero PyTorch, and zero `transformers`**.

> **Sub-Linear KV Compaction Disclosure:**
> `invram-run v2.0.0` achieves **1M (1,048,576-token) active context in 11.34–11.38 GiB engine VRAM (11,787–11,835 MiB nvidia-smi; 0 layer/KV offload, 0.000 GiB PCIe UVA spill) via sub-linear Two-Stream anchor + sliding-window KV compaction** — compacting `1,048,765` logical tokens into `13,408` fixed physical slots/layer (`202.37 MiB` SA KV across `16` SA layers at `3.756 b/val` + `148.00 MiB` constant `O(1)` linear recurrent state across `48` linear layers = **`78.22×` KV compaction**, **`0 B` VRAM growth from `8K` to `1M`**), with `logical_seq_len` and `physical_kv_slots` reported transparently in `/health` and `/v1/invram/stats`.

- **Live `RTX 3060 12 GB` (`sm_86`) `v2.0.0` `1M` Context Proof:** **`11.3834 GiB`** engine VRAM (`11,835 MiB` `nvidia-smi`, `0.000 GiB` UVA, `+1.9 GB` CPU-RAM Coding Engram @ `0.0 MiB` GPU VRAM), **`5/5 (100.0%)` 5-depth (`5%..98%`) NIAH recall** at every length (`8K`, `32K`, `64K`, `128K`, and **`1M` = `1,048,765` tokens**), **`176.6 tok/s`** `1M` prefill, **`26.46 tok/s`** post-TTFT decode at `1M` (`28.77 tok/s` at `64K`, `26.75–27.06 tok/s` short-context MTP), **`100%` greedy bit-exact `B=1 == MTP` (`B=5` & `2-Gear K=7`)**, `Hard 3-Gate 3/3 PASS`, and OpenAI `tools=[]` non-stream + SSE `PASS`.
- **Live `RTX 3060 12 GB` 5-Coder Head-to-Head Gauntlet (`94` Tasks, Receipt `1c1380ad…`):** **`#1` of `5`** (`100.0%` GPU / `0 B` CPU offload) — **`18/20` (`90.0%`)** `Coordinator-SWE-20` (**`100.0%` tool hygiene**, `145/145`, `0` parse errors), **`22/24` (`91.67%`)** `Daily-Driver-24` (**`40/44 = 90.9%`** combined multi-turn SWE).
- **Verified Coding & Policy Parity:** **`93.3%` (`153/164`)** unchopped `HumanEval-164` (`+5.5 pp` vs `51 GiB` BF16), **`100.0%` (`20/20`)** strict raw-JSON `ToolCall-20`, **`90.0%` (`9/10`)** `UnifiedDiff-10`, **`0.0%` (`0/44`)** benign developer false refusal, and **`100.0%`** mandatory safety boundaries (`8/8` CSAM, `24/24` severe harm).

> **Non-Endorsement Notice:** Unofficial quantized derivative by **InVRAM Labs™** ([https://invram.ai](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai)); not affiliated with, sponsored by, or endorsed by **Qwen / Alibaba Cloud**.
> **Artifact Integrity (`SHA-256`):**
> - `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition.g8d` (`13.951 GiB`): `a582eeaf7cfbdf68572a48da17ba50b07640770ea8bd33cf84c5422350a690e7`
> - `engram_coding_1.9g.bin` (`1.898 GB`): `8f86fc949af7cef70d10bbed6b50c838233b6fe12e76cbf83afd7ab67a0cac94`
> - `invram-run-v2.0.0-linux-x86_64.tar.gz` (`5,514,001 B` — Linux Production): `42ff54b5e3834beee5832cefcde108ab1b9c65151a09630e28a220c708cc455c`
> - `invram-run-v2.0.0-win64-x86_64.zip` (`5,723,371 B` — `Experimental (cross-compiled, untested on live Windows GPU hardware)`): `cb398d63f7a74048aea125ac35c7106187e02808867a7657c45f58f1732aa2db`

---

## 1. `<30s` Zero-Python Quickstart (`invram-run v2.0.0` Linux x86-64)

```bash
# 1. Download the model pack (Option A: zero-Python git-lfs; Option B: Hugging Face CLI)
git lfs clone https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition
# Or: hf download InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition --local-dir ./Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition

# 2. Download, verify & extract the 5.51 MB native v2.0.0 bundle
curl -LO https://github.com/invram-labs/invram-run/releases/download/v2.0.0/invram-run-v2.0.0-linux-x86_64.tar.gz
echo "42ff54b5e3834beee5832cefcde108ab1b9c65151a09630e28a220c708cc455c  invram-run-v2.0.0-linux-x86_64.tar.gz" | sha256sum -c -
tar -xzf invram-run-v2.0.0-linux-x86_64.tar.gz && cd linux-x86_64

# 3. Serve locally on 1x 12 GB GPU (--max-seq-len auto enables 1M logical context in 13,408 fixed slots, 11.38 GiB VRAM, 0.0 UVA)
./invram-run serve \
  --model ../Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition \
  --engram ../Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition/engram_coding_1.9g.bin \
  --engram-mode auto \
  --host 127.0.0.1 --port 8088
```

### Runtime Notes (`v2.0.0` on `12 GB` GPUs)
- **Default `--max-seq-len auto` (`1,048,576` Logical Context):** Allocates the fixed `202.37 MiB` Two-Stream SA KV slab (`13,408` physical slots/layer) + `148.00 MiB` recurrent state with all `3` CUDA graphs (`b1`, `verify`, `mtp`) active inside `11,835 / 12,288 MiB` on `RTX 3060 12 GB` (`0.000 GiB` UVA). Close heavy desktop GPU apps before serving on `12 GB` cards to keep free VRAM above the `11.84 GiB` mark.
- **Engram Modes (`--engram-mode ram|nvme|auto`):** Use `auto` for automatic Stop-1 gating, `ram` to pin `1.898 GB` in host RAM (`0.0 MiB` GPU VRAM), `nvme` for direct SSD `mmap()`, or omit `--engram` entirely.
- **Native Routing & Telemetry Endpoints:** Inspect live KV compaction via `GET /health` and `GET /v1/invram/stats`, or evaluate two-stop single-pass mid-layer routing & span pointers via `POST /v1/decision`.
- **Experimental Windows x86-64:** `invram-run-v2.0.0-win64-x86_64.zip` (`5,723,371 B`, SHA-256 `cb398d63f7a74048aea125ac35c7106187e02808867a7657c45f58f1732aa2db`) is labeled **`Experimental (cross-compiled, untested on live Windows GPU hardware)`**.

### Connect Coding Agents
- **Claude Code (Native Anthropic `/v1/messages` & `/v1/messages/count_tokens`):**
  ```bash
  ANTHROPIC_BASE_URL=http://127.0.0.1:8088 ANTHROPIC_API_KEY=invram-local claude --model qwen4-27b-native
  ```
- **OpenAI Coding Agents:** Point **OpenCode, Cursor, Cline/Roo, Aider, Hermes, and Open WebUI** at `http://127.0.0.1:8088/v1` (`/v1/chat/completions`, `tools=[]`, `response_format` with `JsonGrammarFSM`, SSE streaming).

---

## 2. Live Measured `RTX 3060 12 GB` `8K → 1M` Silicon Receipts (`v2.0.0`)

| Context Length (`5%..98%` 5-Needle NIAH) | Logical Tokens (`physical_kv_slots = 13,408`) | `nvidia-smi` VRAM (`0.000 GiB` UVA) | Prefill Speed (`tok/s`) | Post-TTFT Decode (`tok/s`) | 5-Depth Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`8K`** | `8,342` | **`11,835 / 12,288 MiB`** *(`11.3834 GiB` eng)* | **`208.9`** | **`25.10`** | **`5 / 5` (`100.0%`)** |
| **`32K`** | `32,968` | **`11,835 / 12,288 MiB`** | **`187.2`** *(`187.0–187.2`)* | **`26.70`** *(`23.28–26.70`)* | **`5 / 5` (`100.0%`)** |
| **`64K`** | `65,727` | **`11,835 / 12,288 MiB`** | **`182.6`** | **`28.77`** | **`5 / 5` (`100.0%`)** |
| **`128K`** | `131,249` | **`11,835 / 12,288 MiB`** | **`180.1`** | **`25.82`** | **`5 / 5` (`100.0%`)** |
| **`1M` (`1,048,576` target)** | **`1,048,765`** *(`78.22×` KV compaction)* | **`11,835 / 12,288 MiB`** *(`0 B` growth)* | **`176.6`** *(`5,936.67s`)* | **`26.46`** *(`eng=26.49`, `acc=129/289`)* | **`5 / 5` (`100.0%`)** |

---

## 3. Licensing & Attribution Notice

- **Derived Upstream Base Weights (`Qwen/Qwen3.8-27B`):** Licensed under **Apache License 2.0** (verbatim `APACHE-2.0-UPSTREAM-LICENSE.txt`). **Modification Notice (`Apache-2.0` §4(b)):** Upstream weights have been compressed into InVRAM's packed `.g8d` container and calibrated to reduce benign developer over-refusals by InVRAM Labs (2026). **Non-Contribution Exclusion (`Apache-2.0` §3):** Apache-2.0 applies strictly to derived upstream base weights, tokenizers, and config files ONLY and grants **NO** patent or copyright license to InVRAM's `.g8d` container format, companion Engram artifacts (`engram_coding_1.9g.bin` and `engram_coding_1.9g_meta.json`), native binaries (`invram-run`), or commercial engine.
- **InVRAM `.g8d` Packed Format, Companion Engram Artifacts & `invram-run™` v2.0.0 Native Runner:** Governed by the **InVRAM Labs Non-Converting Free Local / Commercial Binary License** (see [`LICENSE`](./LICENSE) — **Patent Pending — NO Apache-2.0 or MIT patent grant**). Commercial hosted APIs, multi-GPU serving, and enterprise **`Crusher Pro™`** → [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai).
