# `invram-run` Quickstart Guide (<60s Local Setup)

License: **FSL-1.1-Apache-2.0** (free for single-GPU local inference; converts to Apache-2.0 after 2 years; commercial inquiries: `chris@cjworkspace.com`).

## 1. Install & Verify Hardware

```bash
pip install invram-run
invram-run doctor
```

`invram-run doctor` checks CUDA GPU compute capability (`sm_70`–`sm_120`), VRAM, Host DDR4 RAM, Transparent HugePages (THP), `transformers>=5.26.0` (`qwen4_moe`) support, compiled `.ecubin` availability, and prints the recommended memory tier.

Download the Drop #1 checkpoint and inspect it safely (zero Python `pickle` / `torch.load`):

```bash
hf download invram-labs/Qwen4-35B-A3B-Gauss8D-12GB-1M --local-dir ./qwen4-12gb
invram-run inspect ./qwen4-12gb
```

## 2. Serve a Local `.g8d` Model Pack

### 12 GB VRAM + 16 GB Host RAM (e.g., Physical RTX 3060 12 GB)

```bash
invram-run serve \
  --model ./qwen4-12gb \
  --ram-budget auto \
  --presence-penalty 1.0 \
  --host 127.0.0.1 \
  --port 8088
```

- `--ram-budget auto` pins hot INT4 Engram rows (`~1.5–2.5 GB`) in DDR4 and streams cold rows via async Layer-0 -> Layer-2 NVMe `pread` (pins full `10.5 GB` automatically on `64 GB+` RAM hosts).
- **Native 4-bit Tiered `K4V4` KV** (`~0.18 GiB` Hot VRAM on 12 GB + `5.76 GB` Host RAM @ 1M; beats Alibaba's NVFP4 KV at 256K: `0.0639` vs `0.0835` KL) activates automatically on `<= 14.5 GB` GPUs so `1M` context fits inside `11.03 GiB` VRAM and `11.75 GiB` Host RAM!

### 16 GB–32 GB+ VRAM (e.g., RTX 4080 / 4090 / 5090)

```bash
invram-run serve \
  --model ./qwen4-12gb \
  --ram-budget auto \
  --presence-penalty 1.0 \
  --host 127.0.0.1 \
  --port 8088
```

- Pure-VRAM Native 4-bit `K4V4` bypass activates automatically on `>= 16 GB` GPUs for flat decode latency from `4K` to `1M` (`203.1 tok/s` @ 1M on RTX 5090).

### MoE Prefill Keep Ratio (`--prefill-keep`)

- **Default (`--prefill-keep 1.0`):** 100% exact full-MoE prefill is ON by default (routes all prompt tokens through all top-k routed experts — best long-context needle recall).
- **Optional Pocket-Coalesced MoE prefill (`--prefill-keep 0.40`):** opt in to route low-salience filler through the shared expert (zero tokens dropped from DeltaNet/QSA/KV):

```bash
invram-run serve --model ./qwen4-12gb --prefill-keep 0.40 --port 8088
```

### Anti-Loop & Thinking Controls (`--presence-penalty`, `--repetition-penalty`, `--no-think`)

- OpenAI-standard `presence_penalty` (`[-2.0, 2.0]`) and `repetition_penalty` (`> 0.0`, default `1.0`) work per request on both `/v1/chat/completions` and `/v1/messages`, or as server defaults via `--presence-penalty 1.0` / `--repetition-penalty 1.05` (zero overhead when default; exact parity across `B=1` and `K=4` MTP decode).
- Disable thinking by default with `--no-think`, or per request via `chat_template_kwargs: {"enable_thinking": false}`, `reasoning_effort: "none"`, or Anthropic `thinking: {"type": "disabled"}`.

## 3. Verified Launch Receipts (`Qwen4-35B-A3B-Gauss8D-12GB-1M`)

| Hardware | Footprint @ 1M | Decode Speed | Prefill / Warm TTFT | Verified Quality |
|---|---|---|---|---|
| **RTX 3060 12 GB** (`11.68 GiB`) + 16 GB RAM | `10.25 GiB` weights · `11.03 GiB` VRAM / `11.75 GiB` RAM | `86.5 tok/s` FLAT @ 1M (`71–121 tok/s` MTP+SAM) | `993 tok/s` @ 32K · `458 ms` warm `PrefixHashRing` TTFT (`31.3x` faster than `14.4s` cold 16K repo) | MBPP-Exec `78.3%` (`89.9 tok/s` HTTP) · NoLiMa-32K `95%` vis / `100%` incl. think · AgentSmoke50 `90%/92%` · Claude Code `/v1/messages` 100% PASS |
| **RTX 5090 32 GB** | `10.71 GiB` (B3 Race, `-1.53 GiB` vs ISTA `IQ2_S`) | `148–269 tok/s` (`203.1 tok/s` @ 1M; `149.5` vs `131.9 tok/s` ISTA `1.13x`) | `4,713–5,928 tok/s` cold prefill (`32K–514K`) | MBPP-Exec `80.0%` (ties `112.8 GB` BF16) · LCB v6 Easy `97.7%` (`79.2%` non-trunc) · GPQA-198 `52.5%` (`72.1%` non-trunc) · AIME25 `33.3%` (`58.8%` non-trunc) · NoLiMa-32K/128K `100%` |

## 4. Connect Coding Agents & Clients

Verify the server is healthy:

```bash
curl -s http://127.0.0.1:8088/health
```

### OpenAI-Compatible Clients (`curl`, Python `openai`, Cursor, Codex, Hermes, Antigravity)

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8088/v1
export OPENAI_API_KEY=local-invram
```

```bash
curl -s http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-12gb",
    "messages": [{"role": "user", "content": "Reply with OK"}],
    "max_tokens": 32
  }'
```

### Anthropic-Compatible Clients (Claude Code)

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8088
export ANTHROPIC_AUTH_TOKEN=local-invram
```

For interactive 1-link agent setup, see [AGENT_INSTALL.md](AGENT_INSTALL.md) and [SKILL.md](SKILL.md).

## 5. Hybrid Security Transparency

Top-level CLI, HTTP/SSE server, diagnostics, and tool/think parser (`invram_run/cli.py`, `invram_run/server.py`, `invram_run/doctor.py`, `invram_run/tool_parser.py`) ship as plain, readable Python source inside every wheel so you can audit all network and filesystem behavior directly. The runtime loader, prefix cache, and GPU inference math run inside stripped compiled extensions (`invram_run/_engine/*.so` + AOT inference kernels).
