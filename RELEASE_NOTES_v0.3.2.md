# Release Notes — `invram-run` v0.3.2 (Dynamic VRAM-Aware Auto-Context + Structured JSON & Tool-Call Hardening)

**Release Date:** `2026-12-26` · **Platforms:** **Linux x86-64** *(Production, live-verified on silicon)* + **Windows x86-64** *(`invram-run-v0.3.2-win64-x86_64.zip`, `3.51 MB` / `3.35 MiB` — **Experimental**: cross-compiled native C++17 `invram-run.exe` + `invram_engine.dll` + `10/10` AOT `.cubin`s, zero external runtime DLLs beyond Windows system + NVIDIA `nvcuda.dll` driver; **NOT YET TESTED on live Windows GPU hardware**; macOS Metal & DGX Spark ARM64 next)* · **License:** Non-Converting Free Local / Commercial Binary License (**Patent Pending**) · **Website:** [`https://invram.ai`](https://invram.ai)

---

## What's Fixed & Added in `v0.3.2`

`invram-run v0.3.2` builds on `v0.3.1` (`100%` zero Python, byte-identical `10/10` precompiled AOT `sm_61..sm_121` `.cubin` kernels, `0` `.ptx`) with **automatic VRAM-aware context sizing** so `12 GB` desktop GPUs never OOM under display/compositor pressure, plus **native C++17 structured JSON output enforcement** and multi-turn coding-agent parser fixes:

1. **Dynamic VRAM-Aware Auto-Context Sizing (`--max-seq-len auto`, Now Default):**
   - Instead of forcing a fixed `16384` KV allocation before checking display/desktop VRAM overhead, `invram-run v0.3.2` loads model weights, recurrent slabs, scratch buffers, and on-GPU speculative rollback snapshots first, then queries remaining free VRAM (`cuMemGetInfo`) and automatically selects the highest safe tiered `K4V2` context window:
     - `<= 14 GB` GPUs (`RTX 3060 12 GB`, `RTX 4060 8 GB`, etc.): selects from `{16384, 12288, 8192, 4096, 2048}` (full `16384` on headless `12 GB` cards; automatic step-down on tight desktop `12 GB` cards with `0` OOM and `0.000 GiB` unnecessary weight spill).
     - `16–24 GB` GPUs (`RTX 3090`, `RTX 4090`, `L4`): auto-sizes up to `32768`.
     - `32+ GB` GPUs (`RTX 5090`, `A100`, `H100`, `RTX PRO 6000`): auto-sizes up to `65536`.
   - Includes **fragmentation/race-safe rollback-and-step-down** during KV allocation so even if another desktop app claims VRAM mid-boot, `invram-run` cleanly releases partial buffers and steps down one tier instead of crashing.
   - Supports explicit `--max-seq-len <n>` overrides and `INVRAM_AUTO_KV_HEADROOM_MB` reserve tuning; `/health` and the startup banner report the exact allocated `max_seq_len` (synced directly into HTTP `400` overflow checks and `max_tokens` clamping).
   - Bumped `invram_engine.h` C ABI to `0x00030002` (`v0.3.2`), exposing `allocated_max_seq_len` in `invram_model_info_t`.
2. **Structured JSON Outputs (`response_format`) & Multi-Turn Tool-Call Hardening:**
   - Added native C++17 OpenAI `response_format` (`json_object` and `json_schema`) backed by an incremental RFC-8259 JSON grammar state machine (`0 B` GPU VRAM) and a raw-newline guard inside JSON tool-call strings.
   - Added deterministic `repair_json_tool_call_body()` recovery for malformed multi-line code strings and unescaped interior quotes in JSON `<tool_call>` payloads, plus literal-safe `</parameter>` lookahead in XML tool parsing.
   - Aligned multi-turn `chat_template.jinja` formatting: groups consecutive `role=="tool"` messages into a single `<|im_start|>user` turn and preserves historical assistant `<think>\n...\n</think>\n\n` structure consistently.

---

## Verification Summary (`2026-12-26`)

- **C++17 E2E Suite (`make -C cli test`):** **`10/10 PASS`** (tokenizer round-trip, `0.073 ms` `O(1)` UTF-8 streaming, XML & JSON `<tool_call>` + `<think>`, live HTTP/SSE + MTP K=4 concurrency, `MenuTrie` reranker, `tekken.json`, `tiktoken.model`, multi-turn XML history + parser recovery, Anthropic `/v1/messages` + `count_tokens`, context clamping + HTTP `400` + `stop` + `100-continue` + chunked POST).
- **Zero-Python Binary Audit (`ldd` / `objdump -p`):** **PASS** — `0` Python/PyTorch/`transformers` links on Linux (`invram-run`, `libinvram_engine.so`) and Win64 (`invram-run.exe`, `invram_engine.dll`: imports `KERNEL32.dll`, `msvcrt.dll`, `WS2_32.dll` ONLY); **`0` `.ptx` files** in both release bundles (`10/10` stripped AOT `.cubin`s).
- **Live Silicon Verification (`RTX 4060 8 GB`, `sm_89`):**
  - Default `--max-seq-len auto` (`16L` `Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition` + NVMe Engram): allocated `max_seq_len=16384 (auto)`, `UVA=0 GiB`, `1` CUDAGraph/step, `B=1 52.03 tok/s`, `MTP K=4 88.60–90.28 tok/s (tau=2.37)`, **`64/64` exact token parity** (`B=1 == MTP K=4`).
  - Tight-VRAM auto step-down (`INVRAM_AUTO_KV_HEADROOM_MB` stress & extreme `99999 MiB` floor): stepped down cleanly to `max_seq_len=2048 (auto)` with **`0` OOM**, `1` CUDAGraph/step, and **`64/64` exact token parity**.
  - Explicit `--max-seq-len 8192` override & live `/health` (`version=0.3.2`, `max_seq_len=16384`, `python=false`): **PASS**.
  - `10/10` AOT `.cubin` kernels are byte-identical to `v0.3.0` (archived live **`RTX 3060 12 GB`** silicon receipt SHA-256 `a8d76bcc9bd871d33f371184d80757fe49f34d809093c5cadb21d192838c1a4b`: `19.27–19.34 tok/s` `B=1`, `27.04–28.08 tok/s` `MTP K=4`, `11,855 / 12,288 MiB` flat VRAM, `0.0 MiB` GPU Engram table VRAM, Hard 3-Gate `3/3 PASS`).

---

## Model Pack Compatibility

- **Ready Today on Zero-Python `invram-run v0.3.2` (`G8D1` Native Packs):** [`InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition), [`InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M), and upcoming Wave 2 `Mistral-5-Nano-95B-A7B` (`24 GB` & `32 GB`).
- **Legacy Pre-`G8D1` Packs (Run Today on `invram-run==0.2.21`):** `Qwen4-35B-A3B-Gauss8D-8GB/12GB-1M`, `Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M`, and `DeepSeek-V4.1-Flash-1214-MaxCrush-96GB` remain runnable via `pip install invram-run==0.2.21` ([`github.com/invram-labs/invram-run/tree/v0.2.21`](https://github.com/invram-labs/invram-run/tree/v0.2.21)) until updated native `v0.3.x` packs ship.

---

## Release Checksums (`SHA-256` — Unified `3/3` Linux x86-64 & Experimental Win64)

Verify with `sha256sum -c SHA256SUMS.txt` (or `sha256sum --ignore-missing -c SHA256SUMS.txt` for single-platform downloads):

```text
3509785f5412f4bed5cb78efef7e77fff72da486625486f157affd387665cbfd  invram-run-v0.3.2-linux-x86_64.tar.gz
ed4a7e64d04b1c57316e49921fe10c1f2406c4cbf6fe241d0af7a59716f0fd33  invram-run-v0.3.2-win64-x86_64.zip
a3a6d8b7a732d63f48bbf71c0242fce13768da4959a2b335767df84600cea5c3  LICENSE
```

*(Unified `3/3` release manifest `SHA256SUMS.txt`: `ffc9847f8fd276b3af37d85ce66a598b2c5122bfe83f4904b1cecaef0e9163af` · Linux inner binaries: `invram-run` (`416,048 B`) `4be672dd99b10469e2f186df91e4b177810564dc827171ea80556c4798f45fed` · `libinvram_engine.so` (`592,912 B`) `3acb90967c14ddfc7367a5f74a71f0def4208ac45206d6481769664f86827d23` · Experimental Win64 inner binaries: `invram-run.exe` (`1,484,387 B`) `900b9c2c8e2c332dea116088ccd27b4113ca9d1243a8c91e8a3d03e99f95dc72` · `invram_engine.dll` (`1,534,440 B`) `818afa9e84cfe8bbfbb9e74f82e2c759280a3a0aac75c660f2bef8760b0fdbf4` · Shared `invram_native_sm_86.cubin` (`865,248 B`) `7007ec44c114ad011f18959bcaccc3e8d132098e3cae3ee0fd2193339c341733` · Archived live Linux RTX 3060 receipt `invram_native_v030_rtx3060_receipt.json`: `a8d76bcc9bd871d33f371184d80757fe49f34d809093c5cadb21d192838c1a4b`.)*

---

## Enterprise & Licensing

- **Free Local Use:** Perpetual **Non-Converting Free Local / Commercial Binary License** (**Patent Pending** — NO Apache-2.0 or MIT patent grant; see [`LICENSE`](./LICENSE)).
- **Enterprise Multi-GPU (`Crusher Pro™`):** Multi-GPU `vLLM` (`TP/EP/PP`), `Sculpted Guardrails`, and air-gapped zero-retention compression with signed **Ed25519 Purge Attestation** → [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai).
