# Release Notes — `invram-run` v2.0.0 (Live `1M` Sub-Linear Two-Stream KV Compaction on `12 GB` GPUs, `POST /v1/decision` & `--engram-mode auto`)

**Release Date:** `2026-12-30` · **C ABI:** `0x02000000` · **Platforms:** **Linux x86-64** *(Production, live-verified on silicon — `invram-run-v2.0.0-linux-x86_64.tar.gz`, `5,514,001 B`, SHA-256 `42ff54b5e3834beee5832cefcde108ab1b9c65151a09630e28a220c708cc455c`)* + **Windows x86-64** *(`invram-run-v2.0.0-win64-x86_64.zip`, `5,723,371 B`, SHA-256 `cb398d63f7a74048aea125ac35c7106187e02808867a7657c45f58f1732aa2db` — **`Experimental (cross-compiled, untested on live Windows GPU hardware)`**)* · **License:** Non-Converting Free Local / Commercial Binary License (**Patent Pending — NO Apache-2.0 or MIT patent grant**) · **Website:** [`https://invram.ai`](https://invram.ai)

> **Enterprise / Crusher-as-a-Service™ (`Crusher Pro™`):** Cut multi-GPU production inference costs **`3×–10×`** (`vLLM` `TP/EP/PP`) with BF16-matching task quality, `Sculpted Guardrails`, and air-gapped zero-retention compression with signed **Ed25519 Purge Attestation** → [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai) · [`hello@invram.ai`](mailto:hello@invram.ai)

---

## Mandatory Sub-Linear KV Transparency Disclosure

`invram-run v2.0.0` enables **1M (1,048,576-token) active context in 11.34–11.38 GiB engine VRAM (11,787–11,835 MiB nvidia-smi; 0 layer/KV offload, 0.000 GiB PCIe UVA spill) via sub-linear Two-Stream anchor + sliding-window KV compaction** on `Qwen4-27B` (`Dense` and `Coder-DevEdition`).

- **Fixed Physical KV Footprint (`78.22×` Compaction at `1M`):** Compacts up to `1,048,765` logical tokens into `13,408` fixed physical slots per self-attention layer (`3.756 b/val` packed Two-Stream anchor + sliding-window layout = **`202.37 MiB`** [`202.367 MiB`] SA KV across `16` full self-attention layers + **`148.00 MiB`** constant `O(1)` linear recurrent state across `48` linear layers = **`350.37 MiB`** total KV/recurrent state).
- **`0 B` VRAM Growth (`8K → 1M`):** Peak GPU memory remains completely flat from `8K` through `1M` tokens (`11,787 MiB` on `Qwen4-27B-Dense`, `11,835 MiB` on `Qwen4-27B-Coder-DevEdition`).
- **Transparent Runtime Telemetry:** Both `/health` and `/v1/invram/stats` report `logical_seq_len` (`0..1048576`), `physical_kv_slots` (`13408`), `active_kv_slots`, `vram_kv_mib`, `vram_sa_kv_mib`, and `uva_host_mib`.

---

## What's New in `v2.0.0` (`ABI = 0x02000000`)

1. **Live CUDA GPU Sub-Linear Two-Stream Anchor + Sliding-Window `3.756 b/val` KV Compaction (`Qwen4-27B`):**
   - Under `--max-seq-len auto` (default) and `--max-seq-len 1048576` on `12 GB+` GPUs, `Qwen4-27B` serves up to `1,048,576` logical tokens with chunked `O(T * C_retained)` prefill (`176.6–181.2 tok/s` sustained across `1M` tokens on `RTX 3060 12 GB`) and device-resident CUDAGraph decode + MTP verification (`b1`, `verify`, `mtp` all active).
   - Preserves **`100%` lossless greedy bit-exact parity** between `B=1` (`--no-mtp`) and speculative `MTP` (`B=5` & `2-Gear B=8 K=7`).
2. **Native Single-Pass Routing Endpoint (`POST /v1/decision`) & `--engram-mode auto`:**
   - Adds native C++17 `POST /v1/decision` two-stop mid-layer routing and zero-hallucination span-pointer evaluation plus `--engram-mode auto` (Stop-1 automatic Coding Engram gating alongside `ram` and `nvme`).
3. **Pure Zero-Python Hardened Packaging:**
   - Zero Python, zero PyTorch, zero `transformers`, and zero `libstdc++` runtime dependency (`libc`, `libdl`, `libpthread`, `libm`, and NVIDIA `libcuda.so.1` driver only), bundled with precompiled AOT `.cubin` GPU kernel binaries across `sm_61..sm_121` (`10` targets in `x86_64` bundles, `11` total including ARM64 `sm_87`; zero intermediate PTX).
   - *Live GPU Scope Note:* In `v2.0.0`, sub-linear Two-Stream `3.756 b/val` KV compaction, `POST /v1/decision`, and `--engram-mode auto` are live on CUDA GPU for `Qwen4-27B` (`Dense` & `Coder-DevEdition`).

---

## Live `NVIDIA GeForce RTX 3060 12 GB` (`sm_86`) Verification Summary

All metrics below are **live measured on physical Linux `RTX 3060 12 GB` hardware** (`0` projected numbers, `0` Windows rows):

| Model Pack (`invram-run v2.0.0`) | Engine VRAM (`nvidia-smi` · UVA) | `B=1 == MTP` Bit-Exact Decode | `8K` `5/5` NIAH *(pf / dec)* | `32K` `5/5` NIAH *(pf / dec)* | `64K` `5/5` NIAH *(pf / dec)* | `128K` `5/5` NIAH *(pf / dec)* | **`1M` `5/5` NIAH** *(pf / post-TTFT dec)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-27B-Dense-Gauss8D-12GB-1M`** | **`11.3437 GiB`** *(`11,787 MiB` · `0.000 GiB`)* | **`28.35–28.40 tok/s`** *(`f74ccc7c…`)* | `214.8` / `23.46 tok/s` | `191.7` / `29.68 tok/s` | `187.2` / **`30.94 tok/s`** | `184.6` / `25.77 tok/s` | **`181.2`** / **`24.63 tok/s`** *(`1,048,763` tok)* |
| **`Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`** *(`+1.9 GB` CPU Engram @ `0.0 MiB` GPU)* | **`11.3834 GiB`** *(`11,835 MiB` · `0.000 GiB`)* | **`26.75–27.06 tok/s`** *(`f74ccc7c…`)* | `208.9` / `25.10 tok/s` | `187.2` / `26.70 tok/s` | `182.6` / **`28.77 tok/s`** | `180.1` / `25.82 tok/s` | **`176.6`** / **`26.46 tok/s`** *(`1,048,765` tok)* |

- **Gate & Tool Parity:** `Hard 3-Gate` **`3/3 PASS`**, OpenAI `tools=[]` non-stream (`32.51 tok/s` Dense / `30.27 tok/s` Coder) & streaming SSE (`2.438s` Dense / `2.513s` Coder) **`PASS`**, `60/60 = 100.0%` 5-depth (`5%..98%`) NIAH recall across `8K`, `32K`, `64K`, `128K`, and `1M`.

---

## Release Checksums (`SHA-256`)

```text
42ff54b5e3834beee5832cefcde108ab1b9c65151a09630e28a220c708cc455c  invram-run-v2.0.0-linux-x86_64.tar.gz
cb398d63f7a74048aea125ac35c7106187e02808867a7657c45f58f1732aa2db  invram-run-v2.0.0-win64-x86_64.zip
a3a6d8b7a732d63f48bbf71c0242fce13768da4959a2b335767df84600cea5c3  LICENSE
```

- **Linux x86-64 inner binaries:** `invram-run` (`1,153,992 B`) `c34e4d52582a139fb5bc3787e7b1a08cfe2017606ed188c208363502dd7d99e4` · `libinvram_engine.so` (`1,486,664 B`) `07e2eeafecd636c18369018bd7215f7fd0ddf3bc69100a7e09b927ee50bb1dfe`
- **Experimental Win64 inner binaries (`Experimental (cross-compiled, untested on live Windows GPU hardware)`):** `invram-run.exe` (`1,543,168 B`) `a480eb63a1436e064e73933f2c9d2117ff1a1764f0211588a42556c0a0f28514` · `invram_engine.dll` (`1,822,720 B`) `14bccf0772371e3fffcdbfd5893782373bec61d27679746fcb13ab1a0397bf1d`
- **Shared `invram_native_sm_86.cubin` (`1,540,384 B`):** `d157cf0eb6751fb6ee5f0bef534899e21f6da90d5e6f1f4e274f8ae641b896f1`
- **Archived Live `RTX 3060` Receipts:** `ord030_v20_32k_64k_sha_parity_07e2eeaf.json` (`57,639 B`) `4e37da333ac5b50878cd8b26c644d963ce3d5b2262cfc5a44275074dcd37f2f8` · `ord030_v20_1m_k2v0_rtx3060_gateA.json` (`51,803 B`) `ca3003a7344f6f0b061fef30f2cf293ddfdc68b9a1859af095c399071f393dea` · `ord030_v20_1m_k2v0_rtx3060_dense_1m_live.log` (`1,535 B`) `cb9aad860432f17bbae7ffc735bd5474d6aedc7460fcd97044be6543460ccade` · `ord030_v20_1m_k2v0_rtx3060_coder_1m_live.log` (`1,534 B`) `2a27b4a8b10a0d1195732bb31fd88a5dd5aeb11d048726bb55a6c0f05faed1d2`

---

## Enterprise & Licensing

- **Free Local Use:** Perpetual **Non-Converting Free Local / Commercial Binary License** (**Patent Pending — NO Apache-2.0 or MIT patent grant**; see [`LICENSE`](./LICENSE)).
- **Enterprise Multi-GPU (`Crusher Pro™`):** Multi-GPU `vLLM` (`TP/EP/PP`), `Sculpted Guardrails`, and air-gapped zero-retention compression with signed **Ed25519 Purge Attestation** → [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai).
