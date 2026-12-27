# Release Notes — `invram-run` v0.3.1 (Zero-Python Native Engine — Agent & API Hardening)

**Release Date:** `2026-12-26` · **Platforms:** **Linux x86-64** *(Production, live-verified on silicon)* + **Windows x86-64** *(`invram-run-v0.3.1-win64-x86_64.zip`, `3.50 MB` / `3.34 MiB` — **Experimental**: cross-compiled native C++17 `invram-run.exe` + `invram_engine.dll` + `10/10` AOT `.cubin`s, zero external runtime DLLs beyond Windows system + NVIDIA `nvcuda.dll` driver; **NOT YET TESTED on live Windows GPU hardware**; macOS Metal & DGX Spark ARM64 next)* · **License:** Non-Converting Free Local / Commercial Binary License (**Patent Pending**) · **Website:** [`https://invram.ai`](https://invram.ai)

---

## What's Fixed & Added in `v0.3.1`

`invram-run v0.3.1` is a drop-in hardening release atop `v0.3.0` (`100%` zero Python, identical `10/10` precompiled AOT `sm_61..sm_121` `.cubin` kernels) focused on coding-agent reliability, native Anthropic API compatibility, context/HTTP hardening, and truthful pack diagnostics:

1. **Native Anthropic Messages API (`/v1/messages` & `/v1/messages/count_tokens`):**
   - Full pure-C++17 `POST /v1/messages` (non-streaming and Anthropic named-event SSE: `message_start`, `ping`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`) with `thinking`, `text`, and `tool_use` blocks, `tool_result` history, `stop_sequences`, and `POST /v1/messages/count_tokens`.
   - Direct Claude Code support via `ANTHROPIC_BASE_URL=http://127.0.0.1:8088` (with CORS headers for `x-api-key`, `anthropic-version`, and `anthropic-beta`).
2. **Multi-Turn Tool Calling & Zero-Loss Streaming Fixes:**
   - Fixed multi-turn assistant `tool_calls` prompt serialization in `format_chat_prompt()` to emit native Qwen4 XML (`<function=name><parameter=k>v</parameter></function>`) instead of legacy JSON.
   - Ported the closing-tag FSM (`</tool_call>` enforcement after `</function>\n` or balanced `}\n`) into C++17 `NativeScheduler`, hardened `parse_assistant_output()` for chained/malformed closing tags and literal `<tool_call>` strings inside arguments or prose, and ensured clean EOF flush when truncated.
   - Fixed silent SSE token loss in `http_server.cpp` when `<tool_call>` appears after preceding text.
3. **Context Window, `stop` Sequences & HTTP Server Hardening:**
   - Raised default `--max-seq-len` from `4096` to `16384` (activating tiered `K4V2` KV cache by default).
   - Prompts exceeding `max_seq_len` now return HTTP `400` (`invalid_request_error`) cleanly instead of failing mid-decode; `max_tokens` / `max_completion_tokens` automatically clamp to remaining KV capacity to prevent HTTP `500` `"KV cache full"`.
   - Added OpenAI `stop` and Anthropic `stop_sequences` support with UTF-8-safe streaming holdback (zero partial stop-sequence leaks).
   - Added `30s` socket receive timeout (`SO_RCVTIMEO`), `Expect: 100-continue` handling, `Transfer-Encoding: chunked` request decoding, and monotonic request IDs.
   - Fixed latent `eos_token_id = 0` initialization across secondary engine loaders that could prematurely stop generation on token ID `0` (`"!"`).
4. **Native `tiktoken.model` Loader & Actionable Legacy Pack Diagnostics:**
   - Added native C++17 `tiktoken.model` + sibling `tokenizer_config.json` auto-loading (`248,077` vocab in `~93 ms`, bit-exact parity).
   - Made multi-`.g8d` directory auto-selection deterministic and required `<stem>_meta.json` when auto-detecting Engram files.
   - Clear, actionable guidance pointing users of legacy pre-`G8D1` packs (`Qwen4-35B-A3B` `v1.1.5`/`v1.2`, `Muse-Glimmer-1.5-30B`, `DeepSeek-V4.1` `96 GB` `.safetensors`) to `pip install invram-run==0.2.21` while native `v0.3.x` repacks are prepared.

---

## Verification Summary (`2026-12-26`)

- **C++17 E2E Suite (`make -C cli test`):** **`10/10 PASS`** (includes `tiktoken.model` bit-exact parity, multi-turn XML tool calling, closing-tag FSM, literal `<tool_call>` parser & zero-loss SSE, Anthropic `/v1/messages` non-stream + SSE + `count_tokens`, `max_tokens` clamping, HTTP `400` overflow, OpenAI `stop`, `100-continue`, and chunked POST).
- **Zero-Python Binary Audit (`ldd` / `objdump`):** **PASS** — `0` Python/PyTorch/`transformers` links on Linux (`invram-run`, `libinvram_engine.so`) and Win64 (`invram-run.exe`, `invram_engine.dll`); **`0` `.ptx` files** in both release bundles (`10/10` stripped AOT `.cubin`s).
- **Live Silicon Verification:**
  - `v0.3.1` live-verified on **`RTX 4060 8 GB` (`sm_89`)** (`Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`, `16L`, `/health` `version=0.3.1` & `max_seq_len=16384`, `1` CUDAGraph/step, live OpenAI `/v1/chat/completions`, live Anthropic `/v1/messages/count_tokens`, and live Anthropic `/v1/messages` named-event SSE).
  - `10/10` AOT `.cubin` kernels are byte-identical to `v0.3.0` (archived live **`RTX 3060 12 GB`** silicon receipt SHA-256 `a8d76bcc9bd871d33f371184d80757fe49f34d809093c5cadb21d192838c1a4b`: `19.27–19.34 tok/s` `B=1`, `27.04–28.08 tok/s` `MTP K=4`, `11,855 / 12,288 MiB` flat VRAM, `0.0 MiB` GPU Engram table VRAM, Hard 3-Gate `3/3 PASS`).

---

## Model Pack Compatibility

- **Ready Today on Zero-Python `invram-run v0.3.1` (`G8D1` Native Packs):** [`InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-12GB-1M-Gauss8D-Coder-DevEdition), [`InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M`](https://huggingface.co/InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M), and upcoming Wave 2 `Mistral-5-Nano-95B-A7B` (`24 GB` & `32 GB`).
- **Legacy Pre-`G8D1` Packs (Run Today on `invram-run==0.2.21`):** `Qwen4-35B-A3B-Gauss8D-8GB/12GB-1M`, `Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M`, and `DeepSeek-V4.1-Flash-1214-MaxCrush-96GB` remain runnable via `pip install invram-run==0.2.21` ([`github.com/invram-labs/invram-run/tree/v0.2.21`](https://github.com/invram-labs/invram-run/tree/v0.2.21)) until updated native `v0.3.x` packs ship.

---

## Release Checksums (`SHA-256` — Unified `3/3` Linux x86-64 & Experimental Win64)

Verify with `sha256sum -c SHA256SUMS.txt` (or `sha256sum --ignore-missing -c SHA256SUMS.txt` for single-platform downloads):

```text
11edc38ad73d55bed85403750189b8e366237e383b5e9cccd20b056bd05922b4  invram-run-v0.3.1-linux-x86_64.tar.gz
2b3623e0aec08b43f550fec4609d35e167ad9cf2fc43c5392b54a1534a454333  invram-run-v0.3.1-win64-x86_64.zip
a3a6d8b7a732d63f48bbf71c0242fce13768da4959a2b335767df84600cea5c3  LICENSE
```

*(Unified `3/3` release manifest `SHA256SUMS.txt`: `8be09431d4b3286d437a74e3deb8101bd9c0bfcf5c8dcb19c1e9198a38a8b435` · Linux inner binaries: `invram-run` (`403,760 B`) `95c33a77f54850212cc062abc8e1356f51d166da611f49e051c829b4fec0d790` · `libinvram_engine.so` (`588,800 B`) `c84c6e32f80f34eb0f5ab6b098b16d314cbaaf8cbcedeb2236d7b801a4a0e65e` · Experimental Win64 inner binaries: `invram-run.exe` (`1,467,491 B`) `6de0eb628496bd2208f65a4d7729c85c2afb09b11ac06f2b1967fb0d83d9e503` · `invram_engine.dll` (`1,532,363 B`) `60cadc1e896975969b375df88ca6aa2566bbe35556e62b6389680ed8012b6a03` · Shared `invram_native_sm_86.cubin` (`865,248 B`) `7007ec44c114ad011f18959bcaccc3e8d132098e3cae3ee0fd2193339c341733` · Archived live Linux RTX 3060 receipt `invram_native_v030_rtx3060_receipt.json`: `a8d76bcc9bd871d33f371184d80757fe49f34d809093c5cadb21d192838c1a4b`.)*

---

## Enterprise & Licensing

- **Free Local Use:** Perpetual **Non-Converting Free Local / Commercial Binary License** (**Patent Pending** — NO Apache-2.0 or MIT patent grant; see [`LICENSE`](./LICENSE)).
- **Enterprise Multi-GPU (`Crusher Pro™`):** Multi-GPU `vLLM` (`TP/EP/PP`), `Sculpted Guardrails`, and air-gapped zero-retention compression with signed **Ed25519 Purge Attestation** → [`https://invram.ai`](https://invram.ai) · [`enterprise@invram.ai`](mailto:enterprise@invram.ai).
