# Release Notes — `invram-run` v0.3.0 (Zero-Python Native Engine — Linux x86-64 & Experimental Win64)

**Release Date:** `2026-12-26` · **Platforms:** **Linux x86-64** *(Production, live-verified on silicon)* + **Windows x86-64** *(`invram-run-v0.3.0-win64-x86_64.zip`, `3.5 MB` / `3.30 MiB` — **Experimental**: cross-compiled native C++17 `invram-run.exe` + `invram_engine.dll` + `10/10` AOT `.cubin`s, zero external runtime DLLs beyond Windows system + NVIDIA `nvcuda.dll` driver; **NOT YET TESTED on live Windows GPU hardware**; macOS Metal & DGX Spark ARM64 next)* · **License:** Non-Converting Free Local / Commercial Binary License (**Patent Pending**) · **Website:** [`https://invram.ai`](https://invram.ai)

---

## Headline: Zero Python. `2.8 MB` Linux Bundle (`845 KiB` Native Binary+Engine). `10/10` NVIDIA GPU Architectures.

`invram-run v0.3.0` replaces the legacy Python / PyTorch / `transformers` stack with a **100% native C++17 + ahead-of-time CUDA single binary**:

- **Zero Runtime Dependencies:** Links only standard system libraries (`libc`, `libstdc++`, `libm`, `libgcc_s`) and dynamically loads the installed NVIDIA GPU driver (`libcuda.so.1`). No Python interpreter, no PyTorch, no `transformers`, no `pip`, no `venv`, and no CUDA Toolkit install required.
- **`845 KiB` (`865,584 B`) Core + `9.61 MB` (`9.16 MiB`, `9,607,432 B`) Precompiled AOT Kernel Pack (`2.8 MB` / `2.69 MiB` `.tar.gz`, `10/10` stripped `.cubin`):** Covers **all `10/10` NVIDIA compute capabilities** out of the box — `sm_61` (Pascal GTX 1060/1080 Ti/P40), `sm_70` (Volta V100), `sm_75` (Turing), `sm_80`/`sm_86` (Ampere), `sm_89` (Ada Lovelace), `sm_90` (Hopper), `sm_100`/`sm_120` (Blackwell), and **`sm_121` (DGX Spark / GB10)** with zero JIT warmup wait.
- **Single Monolithic CUDAGraph Decode:** Collapses the full transformer decode step into **`1` monolithic CUDAGraph launch per step**, eliminating Python host-launch overhead.
- **`O(1)` Microsecond Streaming & Native Tokenizers:** Native C++17 `248K` BPE (`tokenizer.json`) and Mistral `tekken.json` tokenizers with bit-exact parity plus `O(1)` UTF-8 streaming (`0.064 ms` per `2,000` generated tokens).
- **Agent-Ready OpenAI HTTP/SSE Server:** Native `/v1/chat/completions` (`tools=[]`, `tool_choice`, `max_completion_tokens`, SSE & non-streaming) + embedded lossless MTP (`K=4`, `--mtp-vocab-limit 65536|32768`) + zero-weight session prefix acceleration + zero-copy `mmap()` Coding Engram (`0.0 MiB` GPU table VRAM).

---

## Live Measured Silicon Verification (`2026-12-26`)

Measured end-to-end with the pure native `invram-run v0.3.0` Linux x86-64 binary on consumer NVIDIA GPUs (zero interpolation; receipt SHA-256 `a8d76bcc9bd871d33f371184d80757fe49f34d809093c5cadb21d192838c1a4b`):

| Hardware & Model Pack | Cold Boot | Active / Peak VRAM | `B=1` Decode | `MTP K=4` Decode | Hard 3-Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`RTX 3060 12 GB` (`sm_86`)** · `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` (`RAM` Engram) | `11.78s` `B=1` / `12.65–12.70s` `MTP` (`14.15–14.35s` HTTP) | **`11,855 / 12,288 MiB`** *(`0.000 GiB` UVA, `0.0 MiB` table)* | **`19.27` tok/s** | **`27.04` tok/s** *(`v=65536`, `+40.3%`, `25.86` HTTP)* · **`28.08` tok/s** *(`v=32768`, `+45.7%`, `25.74` HTTP)* | **`3/3 PASS`** + `tools=[]` PASS (`3.457s` / `3.018s`) |
| **`RTX 3060 12 GB` (`sm_86`)** · `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` (`NVMe` Engram) | `11.63s` `B=1` / `12.22–12.25s` `MTP` (`13.24–13.34s` HTTP) | **`11,855 / 12,288 MiB`** *(`0.000 GiB` UVA, `0.0 MiB` table)* | **`19.34` tok/s** | **`27.62` tok/s** *(`v=65536`, `+42.8%`, `25.81` HTTP)* · **`27.55` tok/s** *(`v=32768`, `+42.5%`, `26.14` HTTP)* | **`3/3 PASS`** (`100%` token-identical across all 6 modes) |
| **`RTX 4060 8 GB` (`sm_89`)** · `Qwen4-27B` `16L` Resident (`98.2%` raw STREAM) | `3.35s` | `3.88 GiB` | **`53.2` tok/s** | — | `1` CUDAGraph/step |
| **`RTX 4060 8 GB` (`sm_89`)** · `Qwen4-27B` Full `64L` Auto-Spillover | `9.34s` | `5.99 GiB` VRAM + `5.32 GiB` host | Coherent E2E | — | **`3/3 PASS`** |

---

## Model Pack Compatibility & Roadmap

- **Wave 1 Flagship Drop (Today):** [`InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition) (`12 GB` GPU, `0` offload, `1.9 GB` Polyglot Coding Engram @ `0.0 MiB` GPU table VRAM).
- **Drop-In Compatible (`100%` as-is):** `Qwen4-27B` Dense, `Mistral-5-Nano-95B-A7B` (`24 GB` & `32 GB`, Wave 2 release next), `Qwen4-35B-A3B` (`8 GB` & `12 GB`), and `DeepSeek-V4.1-Flash-1214` (`96 GB`).
- **`Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M`:** Updated `v0.3.0` native pack coming next (prior pack remains runnable on `invram-run==0.2.21`).
- **Platforms:** **Linux x86-64** ships as Production (live-verified on silicon). **Windows x86-64** (`invram-run-v0.3.0-win64-x86_64.zip`, `3.5 MB` / `3.30 MiB` / `3,455,819 B`) ships explicitly labeled **Experimental** (cross-compiled native C++17 `invram-run.exe` + `invram_engine.dll` + `10/10` AOT `.cubin`s, zero external runtime DLLs beyond Windows system + NVIDIA `nvcuda.dll` driver; **NOT YET TESTED on live Windows GPU hardware**, therefore omitted from the Verified Silicon table above). macOS Metal & DGX Spark ARM64 next.

---

## Release Checksums (`SHA-256` — Unified `3/3` Linux x86-64 & Experimental Win64)

Verify with `sha256sum -c SHA256SUMS.txt` (or `sha256sum --ignore-missing -c SHA256SUMS.txt` for single-platform downloads):

```text
ecaeecdc4e4070b8776a3b451c154efc18053dcc6af4f6f05e153a3eafa54148  invram-run-v0.3.0-linux-x86_64.tar.gz
3a3a5ea9822c89f1e6be2c4dd65aeda869a93624f1405f030bdc34ed13844e09  invram-run-v0.3.0-win64-x86_64.zip
a3a6d8b7a732d63f48bbf71c0242fce13768da4959a2b335767df84600cea5c3  LICENSE
```

*(Unified `3/3` release manifest `SHA256SUMS.txt`: `f61909593ed46140eb9bdad9a09dfbdc96189900821f03ac474bc32a5c877bdb` · Linux inner binaries: `invram-run` (`276,784 B`) `058cf2fde3d09caa7ff72e7639980b5fec689519c04564dd0334a2eaacea9b8f` · `libinvram_engine.so` (`588,800 B`) `df5b49276481b7d4e52b51df80a939ee3b24466d11aae1c066d6d44f332a695d` · Experimental Win64 inner binaries: `invram-run.exe` (`1,354,308 B`) `65f6fe30bef7e60318ba59a19bedf72dfb58b7d34c154b83883c418e68f0ad78` · `invram_engine.dll` (`1,532,363 B`) `a3dfb03d53f5999afec28efb57f7685980792413f6df6f653546c81e137cd94b` · Shared `invram_native_sm_86.cubin` (`865,248 B`) `7007ec44c114ad011f18959bcaccc3e8d132098e3cae3ee0fd2193339c341733` · Live Linux RTX 3060 receipt `invram_native_v030_rtx3060_receipt.json`: `a8d76bcc9bd871d33f371184d80757fe49f34d809093c5cadb21d192838c1a4b`.)*

---

## Enterprise & Licensing

- **Free Local Use:** Perpetual **Non-Converting Free Local / Commercial Binary License** (**Patent Pending** — NO Apache-2.0 or MIT patent grant; see [`LICENSE`](./LICENSE)).
- **Enterprise Multi-GPU (`Crusher Pro™`):** Multi-GPU `vLLM` (`TP/EP/PP`), `Sculpted Guardrails`, and air-gapped zero-retention compression with signed **Ed25519 Purge Attestation** → [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai).
