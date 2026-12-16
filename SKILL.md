---
name: invram-run-local-serve
description: Install, verify, and serve single-GPU InVRAM model packs (Qwen4-35B 8GB/12GB-1M or DeepSeek-V4.1-Flash-1214 96GB) using invram-run (OpenAI /v1/chat/completions + Anthropic /v1/messages SSE).
---

# `invram-run` Local Inference Skill (`v0.2.6+`)

Use this skill when the user asks to install `invram-run`, inspect hardware or a model pack, or start a local single-GPU OpenAI/Anthropic-compatible inference server (NVIDIA Pascal `sm_61` through Blackwell `sm_120`, Python `3.10–3.13`).

## Procedure

1. **Verify installation & GPU environment:**
   ```bash
   invram-run doctor --json
   ```
   - On Pascal / Tesla P40 (`sm_61`), install `torch==2.6.0` (`cu124` or `cu121`) first since PyTorch `2.7+` dropped `sm_61`.
   - If `invram-run` is missing, install with `pip install -U invram-run`.
   - Confirm `cuda_available: true` and `engine.compiled_engine_present: true`.

2. **Download & verify signed weights (or run `invram-run setup`):**
   - Interactive hardware-aware wizard: `invram-run setup` (or `--model InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB`, `InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M`, `InVRAM-Labs/Qwen4-35B-A3B-8GB-v1.2`).
   - For `.g8d` packs (`Qwen4`), optionally verify headers with `invram-run inspect "<MODEL_OR_PACK_PATH>"`.

3. **Start the local server with verified flags:**
   - **DeepSeek-V4.1-Flash-1214 (`1× 96 GB` GPU, full `1M` context):**
     ```bash
     invram-run serve \
       --model "<DEEPSEEK_PACK_DIR>" \
       --engram ram \
       --max-seq-len 1048576 \
       --kv-cache fp4 \
       --host 127.0.0.1 \
       --port 8088
     ```
     *(In `v0.2.4–v0.2.6`, explicitly pass `--max-seq-len 1048576` for full `1M` context; default is `8192`. Use `--engram nvme` if `<48 GB` RAM or `--engram none` for GPU-only.)*
   - **Qwen4-35B (`8–12 GB` GPU):**
     ```bash
     invram-run serve \
       --model "<MODEL_OR_PACK_PATH>" \
       --ram-budget auto \
       --loop-escape rollback \
       --park ram \
       --host 127.0.0.1 \
       --port 8088
     ```
     - Default `--prefill-keep 1.0` runs 100% exact full-MoE prefill (optional `--prefill-keep 0.40` for faster sparse prefill).
     - Optional non-thinking default: `--no-think` (or per-request `reasoning_effort: "none"`).
     - Optional 16 GB host RAM cap: `--ram-budget 16g`.

4. **Verify readiness:**
   ```bash
   curl -sf http://127.0.0.1:8088/health
   ```
   Confirm `"status": "ok"`, `"native_runtime_loaded": true`, and (for DeepSeek `1M`) `"max_seq_len": 1048576` and `"kv_cache_dtype": "fp4"`.

5. **Expose endpoints to the user / coding client:**
   - OpenAI endpoint: `http://127.0.0.1:8088/v1` (`POST /v1/chat/completions`, `GET /v1/models`)
   - Anthropic endpoint: `http://127.0.0.1:8088` (`POST /v1/messages` with SSE streaming)
