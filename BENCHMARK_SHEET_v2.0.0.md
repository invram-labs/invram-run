# `invram-run` v2.0.0 — Zero-Python Native `1M`-Context Benchmark Sheet (Linux x86-64)

**Live Silicon Verified:** `NVIDIA GeForce RTX 3060 12 GB` (`12,288 MiB`, `sm_86`, 28 SMs) · **Release Date:** `2026-12-30` · **C ABI:** `0x02000000` · **Linux Tarball SHA-256:** `42ff54b5e3834beee5832cefcde108ab1b9c65151a09630e28a220c708cc455c` (`5,514,001 B`) · **License:** Non-Converting Free Local / Commercial Binary License (**Patent Pending — NO Apache-2.0 or MIT patent grant**) · [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai)

> **Sub-Linear KV Compaction Disclosure:**
> `invram-run v2.0.0` delivers **1M (1,048,576-token) active context in 11.34–11.38 GiB engine VRAM (11,787–11,835 MiB nvidia-smi; 0 layer/KV offload, 0.000 GiB PCIe UVA spill) via sub-linear Two-Stream anchor + sliding-window KV compaction** — compacting up to `1,048,765` logical tokens into `13,408` fixed physical slots/layer (`202.37 MiB` [`202.367 MiB`] SA KV across `16` SA layers at `3.756 b/val` + `148.00 MiB` constant `O(1)` linear recurrent state across `48` linear layers = **`78.22×` KV compaction**, **`0 B` VRAM growth from `8K` to `1M`**), with `logical_seq_len` and `physical_kv_slots` exposed transparently in `/health` and `/v1/invram/stats`.

---

## 1. Runtime Architecture & Memory Geometry (`v0.3.3` Linear KV vs. `v2.0.0` Sub-Linear Two-Stream KV)

| Metric (`RTX 3060 12 GB` · `Qwen4-27B` `64L`) | `invram-run v0.3.3` (Linear `K4V2` KV) | **`invram-run v2.0.0` (Sub-Linear Two-Stream `3.756 b/val` KV)** | Measured Gain |
| :--- | :---: | :---: | :---: |
| **Runtime Dependencies** | Zero Python (`libc` + `libstdc++` + `libcuda.so.1`) | **Zero Python & Zero `libstdc++`** (`libc` + `libdl` + `libpthread` + `libm` + `libcuda.so.1`) | Pure C-ABI (`20/20` `invram_*` exports) |
| **Auto Context (`MTP` ON, `0.0` UVA on `12 GB`)** | `4,096`–`8,192` tokens (`273.0 MiB` KV) | **`1,048,576` logical tokens (`1M`)** in **`13,408` physical slots/layer** | **`128×–256×` logical context** |
| **SA KV + Recurrent State Footprint** | `273.0–393.75 MiB` (grows linearly with `T`) | **`202.367 MiB` SA KV (`16L`) + `148.00 MiB` linear (`48L`) = `350.367 MiB` fixed** | **`78.22×` KV compaction @ `1M` (`0 B` growth)** |
| **Engine / `nvidia-smi` VRAM (`Dense` / `Coder`)** | `11,881 / 11,903 MiB` (`8K` `MTP`) | **`11.3437 GiB` (`11,787 MiB`) / `11.3834 GiB` (`11,835 MiB`)** @ **`1M` `MTP`** | Lower VRAM at `1M` than `v0.3.3` at `8K` |
| **CUDA Graphs Active (`MTP` Mode on `12 GB`)** | `3/3` Dense (`8K`) / `b1`+eager verify Coder (`8K`) | **All `3/3` (`b1`, `verify` `B=5`/`B=8 K=7`, `mtp`) active on both Dense & Coder** | **`100%` greedy bit-exact `B=1 == MTP`** |
| **Native HTTP/SSE Surface** | `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages` | **+ `/v1/invram/stats` (`logical_seq_len` / `physical_kv_slots`) & `POST /v1/decision`** | Transparent KV & single-pass routing |

---

## 2. Live Measured `RTX 3060 12 GB` (`sm_86`) `8K → 1M` End-to-End Silicon Receipts

All values below are captured directly from physical **`NVIDIA GeForce RTX 3060 12 GB` (`sm_86`, 28 SMs)** Linux hardware running the exact staged `invram-run v2.0.0` binary (`invram-run` `c34e4d52…`, `libinvram_engine.so` `07e2eeaf…`, `invram_native_sm_86.cubin` `d157cf0e…`). **Zero projected/extrapolated numbers and zero Windows rows** (archived receipts: `ord030_v20_32k_64k_sha_parity_07e2eeaf.json` `4e37da33…`, `ord030_v20_1m_k2v0_rtx3060_gateA.json` `ca3003a7…`, `ord030_v20_1m_k2v0_rtx3060_dense_1m_live.log` `cb9aad86…`, `ord030_v20_1m_k2v0_rtx3060_coder_1m_live.log` `2a27b4a8…`):

### A. Short-Context Mode Parity, Boot, Hard 3-Gate & OpenAI `tools=[]` (`RTX 3060 12 GB`)

| Model Pack (`64L`, `0.000 GiB` UVA) | `--no-mtp` (`B=1`, `1M` cap) Boot · VRAM · Decode | `--mtp` (`auto` = `1M` cap) Boot · VRAM · Decode | `B=1 == MTP` Greedy Parity | Hard 3-Gate & OpenAI `tools=[]` |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen4-27B-Dense-Gauss8D-12GB-1M`** *(`806a5483…`, `0 MB` Engram)* | `26.15–26.40s` · **`11.1184 GiB`** (`11,521 MiB`) · **`19.40 tok/s`** | `26.34–26.84s` · **`11.3437 GiB`** (`11,787 MiB`) · **`28.35–28.40 tok/s`** *(`26.87–26.91` E2E)* | **`100%` bit-exact** *(`f74ccc7c6f1c…`)* | **`3/3 PASS`** · non-stream (`32.51 tok/s`) & SSE (`2.438s`) **PASS** |
| **`Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`** *(`a582eeaf…`, `+1.9 GB` CPU Engram @ `0.0 MiB` GPU)* | `13.05–13.30s` · **`11.1581 GiB`** (`11,569 MiB`) · **`19.01–19.03 tok/s`** | `13.55s` · **`11.3834 GiB`** (`11,835 MiB`) · **`26.75–27.06 tok/s`** *(`25.37–25.67` E2E)* | **`100%` bit-exact** *(`f74ccc7c6f1c…`)* | **`3/3 PASS`** · non-stream (`30.27 tok/s`) & SSE (`2.513s`) **PASS** |

### B. 5-Depth (`5%`, `25%`, `50%`, `75%`, `98%`) Multi-Needle NIAH Across `8K → 1M` (`60/60 = 100.0%` Recall)

| Target Context | `Qwen4-27B-Dense` Logical Len (`phys=13,408`) | `Dense` Prefill / Post-TTFT Decode (`11,787 MiB`, `0.0` UVA) | `Dense` Recall | `Qwen4-27B-Coder-DevEdition` Logical Len (`phys=13,408`) | `Coder` Prefill / Post-TTFT Decode (`11,835 MiB`, `0.0` UVA) | `Coder` Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`8K`** | `8,344` | **`214.8`** / **`23.46 tok/s`** | **`5/5 (100.0%)`** | `8,342` | **`208.9`** / **`25.10 tok/s`** | **`5/5 (100.0%)`** |
| **`32K`** | `32,968` | **`191.7`** *(`191.7–192.8`)* / **`29.68 tok/s`** *(`22.19–29.68`)* | **`5/5 (100.0%)`** | `32,968` | **`187.2`** *(`187.0–187.2`)* / **`26.70 tok/s`** *(`23.28–26.70`)* | **`5/5 (100.0%)`** |
| **`64K`** | `65,727` | **`187.2`** / **`30.94 tok/s`** | **`5/5 (100.0%)`** | `65,727` | **`182.6`** / **`28.77 tok/s`** | **`5/5 (100.0%)`** |
| **`128K`** | `131,246` | **`184.6`** / **`25.77 tok/s`** | **`5/5 (100.0%)`** | `131,249` | **`180.1`** / **`25.82 tok/s`** | **`5/5 (100.0%)`** |
| **`1M` (`1,048,576`)** | **`1,048,763`** | **`181.2 tok/s`** *(`5,787.16s`)* / **`24.63 tok/s`** *(`eng=24.64`)* | **`5/5 (100.0%)`** | **`1,048,765`** | **`176.6 tok/s`** *(`5,936.67s`)* / **`26.46 tok/s`** *(`eng=26.49`)* | **`5/5 (100.0%)`** |

---

## 3. Platform Status & Commercial Enterprise (`Crusher Pro™`)

- **Platforms:** **Linux x86-64** ships as Production, live-verified on silicon (`invram-run-v2.0.0-linux-x86_64.tar.gz`, `5,514,001 B`, SHA-256 `42ff54b5e3834beee5832cefcde108ab1b9c65151a09630e28a220c708cc455c`). **Windows x86-64** (`invram-run-v2.0.0-win64-x86_64.zip`, `5,723,371 B`, SHA-256 `cb398d63f7a74048aea125ac35c7106187e02808867a7657c45f58f1732aa2db`) ships alongside it explicitly labeled **`Experimental (cross-compiled, untested on live Windows GPU hardware)`** and is omitted from the Verified Silicon tables above.
- **Enterprise Multi-GPU (`Crusher Pro™` & Crusher-as-a-Service™):** Cut multi-GPU cluster costs **`3×–10×`** (`vLLM` `TP/EP/PP`), add **`Sculpted Guardrails`**, and compress private weights in an air-gapped zero-retention sandbox with signed **Ed25519 Purge Attestation** → **[`enterprise@invram.ai`](mailto:enterprise@invram.ai)** · **[`https://invram.ai`](https://invram.ai)**.
