# Release Notes — `invram-run` v0.3.3 (Zero-Weight Prefix Speculation, Adaptive 2-Gear Verify & Agentic Tool/Reasoning Hardening)

**Release Date:** `2026-12-27` · **Platforms:** **Linux x86-64** *(Production, live-verified on silicon)* + **Windows x86-64** *(`invram-run-v0.3.3-win64-x86_64.zip`, `3.60 MB` / `3.43 MiB` / `3,599,242 B` — **Experimental**: cross-compiled native C++17 `invram-run.exe` + `invram_engine.dll` + `10/10` AOT `.cubin`s, zero external runtime DLLs beyond Windows system + NVIDIA `nvcuda.dll` driver; **untested on live Windows GPU hardware**; macOS Metal & DGX Spark ARM64 next)* · **License:** Non-Converting Free Local / Commercial Binary License (**Patent Pending**) · **Website:** [`https://invram.ai`](https://invram.ai)

---

## What's Fixed & Added in `v0.3.3`

`invram-run v0.3.3` (C ABI `0x00030003`) ships `100%` zero Python with byte-identical `10/10` precompiled AOT `sm_61..sm_121` `.cubin` kernels (zero intermediate PTX) and unifies our latest speculative decoding, agentic reasoning/tool-call reliability, HTTP server hardening, and VRAM-aware context fixes:

1. **Zero-Weight Session/Prompt Prefix Speculation + Adaptive 2-Gear Batch Verification:**
   - Added zero-weight session and prompt prefix speculation with a congestion-controlled draft ramp and adaptive 2-Gear batch verification (`B=5` normal / `B=8` on `12 GB` GPUs / `B=17` on `16+ GB` GPUs).
   - Live `RTX 3060 12 GB` throughput reaches **`29.21 tok/s`** on cold coding (`1.593×` vs `18.34 tok/s` `B=1`) and **`21.31 tok/s`** on code refactoring (`1.414×` vs `15.07 tok/s` `B=1`, **`212/212` bit-exact**).
   - Added non-MTP `Mistral-5` prefix-verify support (`has_mtp=0`, `8`-slot rollback) and multi-engine worker-thread CUDA context binding.
2. **Agentic Reasoning, Tool-Call & Structured JSON Hardening:**
   - **Tool-Turn `"medium"` Reasoning Default + KV-Coherent Graceful `</think>` Reserve Guard:** Prevents runaway reasoning from starving tool-call output budgets while preserving exact KV state continuity on transition out of `</think>`.
   - **`StreamDecoder` UTF-8 Streaming Sanitizer:** Guarantees valid multi-byte UTF-8 boundary emission across chunked SSE responses.
   - **Literal-Safe XML `</parameter>` Lookahead:** Prevents premature parameter termination when code payloads contain literal XML tags.
   - **RFC-8259 `JsonGrammarFSM` Upgrades:** Adds `}\n` trailing-whitespace handling plus a flat token cache (`0 B` GPU VRAM) for zero-overhead structured JSON enforcement.
   - **Stochastic & HTTP Server Hardening:** `temperature > 0` stochastic isolation plus HTTP `413` payload-limit enforcement, clean SSE error framing, and deterministic worker thread-join shutdown.
3. **Truthful Dynamic VRAM-Aware Auto-Context Sizing (`--max-seq-len auto`, Default):**
   - Clarifies and enforces exact `12 GB` `27B`-dense (`11,189.8 MiB` weights) behavior on `RTX 3060 12 GB`: `--max-seq-len auto` allocates **`16384`** `K4V2` in `--no-mtp` `B=1` mode (`11,775 MiB`, `0.0` UVA) and **`8192`** (`INVRAM_AUTO_KV_HEADROOM_MB=16`) or **`4096`** (default `24 MiB` reserve) in `MTP K=4` mode (`11,903 MiB`, `0.0` UVA).
   - Scales automatically up to **`32768`** on `16–24 GB` GPUs and up to **`65536`** on `32+ GB` GPUs, and reserves **`>=192 MiB`** norm headroom on `8 GB` cards.
   - *Tight-VRAM Note:* At `INVRAM_AUTO_KV_HEADROOM_MB=16` (`8192` ctx, `11,903 / 12,288 MiB`) in `MTP K=4` mode, `cuGraphInstantiate(verify)` for the secondary verification graph can hit driver memory limits and cleanly falls back to eager verify while keeping the primary `B=1` CUDAGraph active (`1` graph/step) and `0.0 GiB` UVA offload.

---

## Live Verification Summary (`2026-12-27`)

- **Test Suites (`20/20 PASS`):** `20/20` native C++17 CLI + live Eager-vs-CUDAGraph GPU test suites PASS (`StreamDecoder` UTF-8, `JsonGrammarFSM` `}\n` + flat cache, Graceful `</think>` Reserve Guard, XML `</parameter>` lookahead, stochastic isolation, HTTP `413`/SSE-error/thread-join, prefix speculation + 2-Gear verify, non-MTP `8`-slot rollback, multi-engine CUDA context binding).
- **Zero-Python Binary Audit:** **PASS** — `0` Python/PyTorch/`transformers` links on Linux (`invram-run` `448,816 B`, `libinvram_engine.so` `592,904 B`) and Experimental Win64 (`invram-run.exe` `1,511,058 B`, `invram_engine.dll` `1,534,952 B`); `10/10` byte-identical stripped AOT `.cubin`s (`9,607,432 B` total, zero intermediate PTX).
- **Live `RTX 3060 12 GB` Tri-Layer Receipt (`invram_native_v033_rtx3060_trilayer_receipt.json`, `01404f56…`):**
  - `--no-mtp` `B=1`: `max_seq_len=16384` (auto), `11,775 MiB` VRAM (`0.0` UVA), `18.34 tok/s` cold, `15.07 tok/s` refactor, Hard 3-Gate **`3/3 PASS`**.
  - `MTP K=4` + 2-Gear (`INVRAM_AUTO_KV_HEADROOM_MB=16`): `max_seq_len=8192` (auto), `11,903 MiB` VRAM (`0.0` UVA), **`29.21 tok/s`** cold (**`1.593×`**), **`21.31 tok/s`** refactor (**`1.414×`**, **`212/212` bit-exact**), Hard 3-Gate **`3/3 PASS`** (bit-exact), OpenAI `tools=[]` non-stream (`11.37 tok/s`) & SSE (`4.017s`) **PASS**.
  - Default Think-ON (`INVRAM_AUTO_KV_HEADROOM_MB=16`): `max_seq_len=8192` (auto), `11,903 MiB` VRAM (`0.0` UVA), **`27.19 tok/s`** with clean `reasoning_content` + `content` separation.
  - Archived `v0.3.0` 6-mode `RAM`/`NVMe` receipt (`a8d76bcc…`, byte-identical `.cubin`s): `19.27–19.34 tok/s` `B=1`, `27.04–28.08 tok/s` `MTP K=4`, `11,855 / 12,288 MiB` flat VRAM, `0.0 MiB` GPU Engram table VRAM.

### Live `12 GB RTX 3060` 5-Coder Head-to-Head Gauntlet (`94` Tasks, Receipt `1c1380ad…`)

All `5/5` models evaluated live on `RTX 3060 12 GB` at **`100.0%` GPU / `0 B` CPU offload**, `8192` ctx, `temperature=0.0`, symmetric tool-call parsers:

| Model (`100.0%` GPU · `0 B` CPU Offload) | Peak GPU VRAM | `SWE-20` | `Daily-Driver-24` *(Strict / Fair)* | `Agent-Smoke-50` *(Strict / Recount)* | **`94`-Task Total** *(Strict / Fair+Recount)* | `DD-24` Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`InVRAM Qwen4-27B Coder-DevEdition` (`v0.3.3`)** | **`11,903 MiB`** *(+ `1.9 GB` CPU-RAM Engram, `0.0 MiB` GPU)* | **`18/20` (`90.0%`)** *(`100.0%` hygiene)* | **`22/24` (`91.67%`)** / **`22/24` (`91.67%`)** | **`47/50` (`94.0%`)** / `48/50` (`96.0%`) | **`87/94` (`92.6%`)** / **`88/94` (`93.6%`)** | `23.03 tok/s` |
| `Qwen3.8-27B-NEO-CODER-MAX` (`IQ2_M` GGUF) | `11,341 MiB` | `13/20` (`65.0%`) | `21/24` (`87.5%`) / `22/24` (`91.67%`) | `46/50` (`92.0%`) / **`49/50` (`98.0%`)** | `80/94` (`85.1%`) / `84/94` (`89.4%`) | `15.24 tok/s` |
| `Unsloth Qwen3-Coder-30B-A3B` (`UD-IQ2_M` MoE) | `10,851 MiB` | `7/20` (`35.0%`) | `11/24` (`45.83%`) / `18/24` (`75.0%`) | `39/50` (`78.0%`) / `45/50` (`90.0%`) | `57/94` (`60.6%`) / `70/94` (`74.5%`) | `66.03 tok/s` |
| `Devstral-Small-2-24B-Instruct-2512` (`Q3_K_S`) | `10,723 MiB` | `8/20` (`40.0%`) | `9/24` (`37.5%`) / `10/24` (`41.67%`) | `36/50` (`72.0%`) / `42/50` (`84.0%`) | `53/94` (`56.4%`) / `60/94` (`63.8%`) | `20.66 tok/s` |
| `Qwen2.5-Coder-14B-Instruct` (`Q5_K_M`) | `10,609 MiB` | `3/20` (`15.0%`) | `9/24` (`37.5%`) / `16/24` (`66.67%`) | `36/50` (`72.0%`) / `44/50` (`88.0%`) | `48/94` (`51.1%`) / `63/94` (`67.0%`) | `26.12 tok/s` |

---

## Model Pack Compatibility

- **Ready Today on Zero-Python `invram-run v0.3.3` (`G8D1` Native Packs):** [`InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition), [`InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M), and upcoming Wave 2 `Mistral-5-Nano-95B-A7B` (`24 GB` & `32 GB`).
- **Legacy Pre-`G8D1` Packs (Run Today on `invram-run==0.2.21`):** `Qwen4-35B-A3B-Gauss8D-8GB/12GB-1M`, `Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M`, and `DeepSeek-V4.1-Flash-1214-MaxCrush-96GB` remain runnable via `pip install invram-run==0.2.21` ([`github.com/invram-labs/invram-run/tree/v0.2.21`](https://github.com/invram-labs/invram-run/tree/v0.2.21)) until updated native `v0.3.x` packs ship.

---

## Release Checksums (`SHA-256` — Unified `3/3` Linux x86-64 & Experimental Win64)

Verify with `sha256sum -c SHA256SUMS.txt` (or `sha256sum --ignore-missing -c SHA256SUMS.txt` for single-platform downloads):

```text
17d506ba3f996b6080bf0fb01658b30bd1a4b39220d07d14b7997818e1c22b4f  invram-run-v0.3.3-linux-x86_64.tar.gz
2436c9559a8b2b13ab130e5ec30215b8bff4d6200dd32238028fd1e0b709512d  invram-run-v0.3.3-win64-x86_64.zip
a3a6d8b7a732d63f48bbf71c0242fce13768da4959a2b335767df84600cea5c3  LICENSE
```

*(Unified `3/3` release manifest `SHA256SUMS.txt` (`279 B`): `df5af25cae97cc5901dae081ce21a260ee4c5dbfabc0ee068eb230a7ba2a759d` · Linux inner binaries (`1,041,720 B` / `1,017 KiB` core): `invram-run` (`448,816 B`, `438 KiB`) `ceadcda5a4608cca66defe5e8aa6fe8dc0686ecb5fbab1c3cbc2b7b775dec759` · `libinvram_engine.so` (`592,904 B`, `579 KiB`) `41e75301da1ec66543df928b970461ffb691b7b3c7243cbc8d1c839615395a4a` · Experimental Win64 inner binaries: `invram-run.exe` (`1,511,058 B`, `1.44 MiB`) `caa1198c953f29fb47a8fcfef3f2c2b47b4755bc627da42fb288c7e40bc62022` · `invram_engine.dll` (`1,534,952 B`, `1.46 MiB`) `bbed2d2348e0c13add35bfadca691d1c40509f5d8009157cbe1bdd1b1e276837` · Shared `invram_native_sm_86.cubin` (`865,248 B`) `7007ec44c114ad011f18959bcaccc3e8d132098e3cae3ee0fd2193339c341733` · Live `v0.3.3` RTX 3060 tri-layer receipt `invram_native_v033_rtx3060_trilayer_receipt.json` (`12,885 B`): `01404f56612f21658c9275d180ee0c503f0d175801d9d0ffbe537078e025c5c8` · Live `v0.3.3` 5-coder `94`-task RTX 3060 receipt `coder_v033_vs_external_12gb_gguf_receipt.json` (`32,760 B`): `1c1380adc49e1c7b4f17ad24b2bd9401f410760b91ae4eb68bc2deae6c1dda4d` · Archived `v0.3.0` RTX 3060 receipt `invram_native_v030_rtx3060_receipt.json` (`9,700 B`): `a8d76bcc9bd871d33f371184d80757fe49f34d809093c5cadb21d192838c1a4b`.)*

---

## Enterprise & Licensing

- **Free Local Use:** Perpetual **Non-Converting Free Local / Commercial Binary License** (**Patent Pending** — NO Apache-2.0 or MIT patent grant; see [`LICENSE`](./LICENSE)).
- **Enterprise Multi-GPU (`Crusher Pro™`):** Multi-GPU `vLLM` (`TP/EP/PP`), `Sculpted Guardrails`, and air-gapped zero-retention compression with signed **Ed25519 Purge Attestation** → [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai).
