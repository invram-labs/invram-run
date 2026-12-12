---
name: invram-run-local-serve
description: Install, verify, and serve a local `.g8d` model pack on a single NVIDIA GPU using `invram-run` (OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` SSE).
---

# `invram-run` Local Inference Skill

Use this skill when the user asks to install `invram-run`, inspect hardware or a `.g8d` checkpoint, or start a local single-GPU OpenAI/Anthropic-compatible inference server.

## Procedure

1. **Verify installation & GPU environment:**
   ```bash
   invram-run doctor --json
   ```
   - If `invram-run` is missing, install it with `pip install invram-run` (or install the local `.whl`).
   - Confirm `cuda_available: true` and `engine.compiled_engine_present: true`.

2. **Inspect the `.g8d` checkpoint or pack directory (safe, zero pickle):**
   ```bash
   invram-run inspect "<MODEL_OR_PACK_PATH>"
   ```
   - Confirm `codebook_sha256` is present and `has_experts_slab: true` for full MoE packs.

3. **Start the local server with verified flags:**
   ```bash
   invram-run serve \
     --model "<MODEL_OR_PACK_PATH>" \
     --ram-budget auto \
     --presence-penalty 1.0 \
     --host 127.0.0.1 \
     --port 8088
   ```
   - Default `--prefill-keep 1.0` runs 100% exact full-MoE prefill (pass `--prefill-keep 0.40` for Pocket-Coalesced MoE prefill).
   - Optional non-thinking default: add `--no-think` (or pass `"reasoning_effort": "none"` / `"chat_template_kwargs": {"enable_thinking": false}` per request).
   - Optional anti-loop penalties: `--presence-penalty 1.0` (or `1.5`) and/or `--repetition-penalty 1.05`.
   - Optional custom served model ID: add `--model-name <id>`.
   - Optional 16 GB host RAM cap: `--ram-budget 16g`.

4. **Verify readiness:**
   ```bash
   curl -sf http://127.0.0.1:8088/health
   ```
   Confirm `"status": "ok"` and `"native_runtime_loaded": true` (for full `.g8d` packs).

5. **Expose endpoints to the user / coding client:**
   - OpenAI endpoint: `http://127.0.0.1:8088/v1` (`POST /v1/chat/completions`, `GET /v1/models`)
   - Anthropic endpoint: `http://127.0.0.1:8088` (`POST /v1/messages` with SSE streaming)
