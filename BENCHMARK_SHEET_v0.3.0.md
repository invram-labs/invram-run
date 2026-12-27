# `invram-run` v0.3.0 — Zero-Python Native Benchmark Sheet (Linux x86-64)

**Live Silicon Verified:** `NVIDIA GeForce RTX 3060 12 GB` (`sm_86`) & `NVIDIA GeForce RTX 4060 8 GB` (`sm_89`) · **Receipt Date:** `2026-12-26` · **Receipt SHA-256:** `a8d76bcc9bd871d33f371184d80757fe49f34d809093c5cadb21d192838c1a4b` · **License:** Non-Converting Free Local / Commercial Binary License (**Patent Pending**) · [`https://invram.ai`](https://invram.ai)

---

## 1. Runtime Architecture Comparison (`v0.2.x` Python Bridge vs. `v0.3.0` Pure Native)

| Metric | Legacy `invram-run v0.2.x` (Python + PyTorch) | **`invram-run v0.3.0` (Pure Native C++17/CUDA)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Runtime Dependencies** | Python 3.10–3.13 + PyTorch + `transformers` | **Zero** (`libc` + `libstdc++` + NVIDIA driver) | **100% dependency elimination** |
| **Download & Core Binary Footprint** | `~80 MB` wheel (+ `~3–6 GB` venv) | **`2.8 MB`** (`2.69 MiB`) tarball (`845 KiB` / `865,584 B` binary+engine + `9.61 MB` / `9.16 MiB` `10/10` AOT `.cubin`) | **`>250×` smaller install** |
| **CUDAGraph Launches / Decode Step** | Multi-hop Python dispatch | **`1` monolithic CUDAGraph launch** | Zero Python dispatch overhead |
| **UTF-8 Streaming CPU Cost (`2,000` toks)** | `7.85 ms` (`O(1)` Python) / `>100 ms` (`O(N²)` legacy) | **`0.064 ms` (`64 µs`)** | **`>120×` faster** |
| **Tokenizer Cold Load (`248K` BPE)** | Python `AutoTokenizer` | **`383.2 ms`** (bit-exact `4/4` parity) | Zero Python startup tax |
| **Precompiled GPU Arch Coverage** | Tied to PyTorch wheel CUDA target | **`10/10` Precompiled AOT (`sm_61` Pascal → `sm_121` DGX Spark)** | Zero JIT stall |

---

## 2. Live Measured `RTX 3060 12 GB` (`sm_86`) End-to-End Benchmarks (`invram-run v0.3.0`)

All values below are captured directly from live **`NVIDIA GeForce RTX 3060 12 GB` (`sm_86`, 28 SMs, driver `580.196.07`)** hardware running the pure native `invram-run v0.3.0` Linux x86-64 bundle on full `64`-layer **`Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`** (zero Python, **`0` layer offload / `0.000 GiB` UVA host spillover**, `100%` token-identical across all 6 modes with output SHA-256 `ff8d1bb0ab0a7fa07e9a189dd76b9af2668e0a0596fc8446ed933a17e1af05b1`, zero interpolation):

| Engram Mode | Layers / Params | Cold Boot (`B=1` / `MTP` / HTTP) | Active & Peak VRAM (`nvidia-smi`) | GPU Engram Table VRAM | `B=1` Decode (`tok/s`) | `MTP K=4` Decode (`tok/s`) | HTTP E2E `128 tok` (`tok/s`, `tau`) | Hard 3-Gate & OpenAI Tools |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RAM` Engram (`1.898 GB`)** | `64L` / `27B` Dense | `11.78s` / `12.65–12.70s` / `14.15–14.35s` | **`11,855 / 12,288 MiB`** *(`11.577 GiB`, `433 MiB` free, `0.000 GiB` UVA)* | **`0.0 MiB`** | **`19.27`** *(`6,641.41 ms`)* | **`27.04`** *(`v=65536`, `4,733.42 ms`, `+40.3%`, `tau=2.207`)* · **`28.08`** *(`v=32768`, `4,558.38 ms`, `+45.7%`, `tau=2.246`)* | **`25.86`** *(`v=65536`, `4.950s`, `tau=2.228`)* · **`25.74`** *(`v=32768`, `4.973s`, `tau=2.190`)* | **`3/3 PASS`** · `tools=[]` **PASS** (non-stream `3.457s` & SSE `3.018s`) |
| **`NVMe` Engram (`1.898 GB`)** | `64L` / `27B` Dense | `11.63s` / `12.22–12.25s` / `13.24–13.34s` | **`11,855 / 12,288 MiB`** *(`11.577 GiB`, `433 MiB` free, `0.000 GiB` UVA)* | **`0.0 MiB`** | **`19.34`** *(`6,617.82 ms`)* | **`27.62`** *(`v=65536`, `4,635.09 ms`, `+42.8%`, `tau=2.246`)* · **`27.55`** *(`v=32768`, `4,645.41 ms`, `+42.5%`, `tau=2.207`)* | **`25.81`** *(`v=65536`, `4.959s`, `tau=2.228`)* · **`26.14`** *(`v=32768`, `4.896s`, `tau=2.228`)* | **`3/3 PASS`** · `1` monolithic CUDAGraph / step · `100%` token-identical |

*(Zero-VRAM Engram proof on `RTX 3060`: `--engram none` `11,855 MiB` == `--engram ram` `11,855 MiB` == `--engram nvme` `11,855 MiB`; weights `11,189.8 MiB`, KV `224.0 MiB`, UVA `0.000 GiB`. Session MTP totals on `v=65536` RAM HTTP session: `81` steps, `323` drafted, `114` accepted. Prior legacy `v0.2.21` Python bridge reference on `NVIDIA RTX PRO 6000 Blackwell`: `52.09 tok/s` NVMe MTP, `11.302 GiB` active / `11.508 GiB` peak VRAM, `6.3s` RAM / `6.4s` NVMe boot. Native `v0.3.0` Blackwell `sm_120` throughput is not yet measured on live Blackwell silicon and is therefore omitted from this Verified Silicon table.)*

---

## 3. Live Measured `RTX 4060 8 GB` (`sm_89`) Verification

- **Bandwidth Saturation (`16L` Resident):** Single monolithic CUDAGraph decode reaches **`53.2 tok/s`** (`204.1 GB/s` = **`98.2%`** of raw `207.9 GB/s` hardware STREAM bandwidth) with **`0.0 MiB`** GPU Engram table VRAM and `RAM` vs `NVMe` cosine parity **`0.999999`**.
- **Full `64/64` Layer Overflow Resilience:** Loads full `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` on an `8 GB` card (`5.99 GiB` VRAM + `5.32 GiB` automatic pinned-host spillover, `boot = 9.34 s`, `graphs/step = 1`) and passes Hard 3-Gate `3/3` (`Paris`, `391`, Python code) with zero Python.
- **`Mistral-5-Nano-24GB` Native `tekken.json` Dispatch (`8`-Step Proof):** `5/5` bit-exact Tekken `v15` parity vs `mistral-common`, **`130.6 tok/s`** (`8`-step monolithic CUDAGraph), cosine parity **`0.999998`**, exact `top1` token match.
- **Zero-Weight Session Prefix Acceleration (`100%` Lossless):** Native C++17 session prefix menu reranker executes in **`5.03 µs`** (`0 B` extra model weights, bit-exact greedy verification).

---

## 4. Platform Roadmap & Enterprise (`Crusher Pro™`)

- **Platforms:** **Linux x86-64** ships as Production, live-verified on silicon (`2.8 MB` / `2.69 MiB` tarball, `2,823,117 B`, SHA-256 `ecaeecdc4e4070b8776a3b451c154efc18053dcc6af4f6f05e153a3eafa54148`). **Windows x86-64** (`invram-run-v0.3.0-win64-x86_64.zip`, `3.5 MB` / `3.30 MiB`, `3,455,819 B`, SHA-256 `3a3a5ea9822c89f1e6be2c4dd65aeda869a93624f1405f030bdc34ed13844e09`) ships alongside it explicitly labeled **Experimental** (cross-compiled native C++17 `invram-run.exe` + `invram_engine.dll` + `10/10` AOT `.cubin`s, zero external runtime DLLs beyond Windows system + NVIDIA `nvcuda.dll` driver; **NOT YET TESTED on live Windows GPU hardware**, therefore omitted from the Verified Silicon tables above). Unified `3/3` release `SHA256SUMS.txt`: `f61909593ed46140eb9bdad9a09dfbdc96189900821f03ac474bc32a5c877bdb`. macOS Metal & DGX Spark ARM64 next.
- **Enterprise Multi-GPU (`Crusher Pro™`):** Need `3×–10×` smaller multi-GPU serving (`vLLM` `TP/EP/PP`), `Sculpted Guardrails`, or air-gapped zero-retention compression with signed **Ed25519 Purge Attestation**? Contact **[`enterprise@invram.ai`](mailto:enterprise@invram.ai)** · **[`https://invram.ai`](https://invram.ai)**.
