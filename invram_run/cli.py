# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Licensed under FSL-1.1-Apache-2.0 (see LICENSE).
"""`invram-run` CLI entrypoint (`doctor`, `serve`, `inspect`)."""
from __future__ import annotations

import os

# Prevent CUDA allocator fragmentation OOMs on physical 12 GB GPUs (must be set before `import torch`).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
from typing import List, Optional

from invram_run.doctor import doctor_main
from invram_run.server import LocalInferenceState, make_invram_run_server


def _inspect_g8d(path: str) -> int:
    from invram_run._engine.format.g8d import (  # type: ignore
        has_experts_slab_header,
        has_mixed_experts_header,
        read_g8d_header,
    )
    from invram_run._engine.serving.qwen4_loader import resolve_model_pack_paths  # type: ignore

    info = resolve_model_pack_paths(path)
    meta, specs, data_off = read_g8d_header(info["g8d_path"])
    summary = {
        "pack_dir": str(info["pack_dir"]),
        "file": str(info["g8d_path"]),
        "format_version": meta.get("format_version", "g8d-v1"),
        "publisher": meta.get("publisher"),
        "data_offset": data_off,
        "codebook_sha256": meta.get("codebook_sha256"),
        "has_codebook_bank": "__codebook__/cb_bank" in specs,
        "has_err_hwy_1h": isinstance(meta.get("err_hwy_1h"), dict),
        "has_experts_slab": has_experts_slab_header(meta, specs),
        "has_mixed_experts": has_mixed_experts_header(meta, specs),
        "has_engram_int4": info["has_engram_int4"],
        "tablefree": info.get("tablefree", False),
        "has_vision": info.get("has_vision", False),
        "has_config": info["has_config"],
        "has_tokenizer": info["has_tokenizer"],
        "num_tensors": len(specs),
        "total_payload_bytes": sum(s.nbytes for s in specs.values()),
    }
    print(json.dumps(summary, indent=2))
    return 0


def cli_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="invram-run",
        description="Free local single-GPU .g8d inference runner (FSL-1.1-Apache-2.0)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect GPU, VRAM, DDR4, THP HugePages, and compiled engine status")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output")

    p_ins = sub.add_parser("inspect", help="Validate and inspect a .g8d v1 checkpoint header (zero pickle)")
    p_ins.add_argument("path", type=str, help="Path to .g8d checkpoint file")

    p_srv = sub.add_parser("serve", help="Start local OpenAI + Anthropic /v1/messages SSE inference server")
    p_srv.add_argument("--model", type=str, default=None, help="Path to Drop #1 pack directory OR model.g8d file")
    p_srv.add_argument("--model-name", type=str, default="invram-g8d-local", help="Served model ID")
    p_srv.add_argument("--upstream-url", type=str, default=None, help="Optional upstream OpenAI base URL to proxy")
    p_srv.add_argument(
        "--gear",
        type=str,
        choices=("fast", "auto", "deep"),
        default="fast",
        help=argparse.SUPPRESS,
    )
    p_srv.add_argument(
        "--ram-budget",
        type=str,
        default="auto",
        help="Host RAM budget for INT4 Engram hot-pin (auto: ~2.5 GB pin + NVMe pread on 16-32 GB DDR4, full 10.5 GB on 64 GB+)",
    )
    p_srv.add_argument(
        "--prefill-keep",
        type=float,
        default=None,
        help="MoE prefill routed-token keep ratio in (0, 1] (default: 1.0 for 100%% exact full-MoE prefill; pass e.g. 0.40 for Pocket-Coalesced MoE prefill)",
    )
    p_srv.add_argument(
        "--presence-penalty",
        type=float,
        default=0.0,
        help="Default OpenAI presence_penalty in [-2.0, 2.0] when not specified per request (default: 0.0; e.g. 1.5 for Qwen4 anti-loop)",
    )
    p_srv.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Default repetition_penalty > 0.0 when not specified per request (default: 1.0; e.g. 1.05-1.15)",
    )
    p_srv.add_argument(
        "--no-think",
        action="store_true",
        default=False,
        help="Disable thinking by default (appends empty <think>\\n\\n</think>\\n unless overridden per request)",
    )
    p_srv.add_argument(
        "--loop-escape",
        type=str,
        choices=("off", "soft", "rollback"),
        default=None,
        help="Track-2 Loop-Escape controller for stalled <think> blocks ('off' when --no-think is set; default 'rollback' otherwise; overridable per request)",
    )
    p_srv.add_argument(
        "--loop-cliff-tokens",
        type=int,
        default=4500,
        help="Token cliff inside unclosed <think> before Loop-Escape triggers (default: 4500; auto-scaled to 0.75*max_tokens when max_tokens < 6000)",
    )
    p_srv.add_argument(
        "--no-engram",
        action="store_true",
        default=False,
        help="Force TableFree Zero-Engram mode (also auto-detected automatically when Engram files are absent)",
    )
    p_srv.add_argument(
        "--park",
        type=str,
        choices=("none", "ram"),
        default="none",
        help="Idle GPU parking mode ('ram': offload weights to host RAM when idle / via POST /v1/invram/park and auto-wake on next request)",
    )
    p_srv.add_argument(
        "--park-idle-seconds",
        type=float,
        default=300.0,
        help="Auto-park to RAM after N idle seconds when --park ram is set (0 = manual /v1/invram/park only)",
    )
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8088)

    args = parser.parse_args(argv)
    if args.cmd == "doctor":
        return doctor_main(as_json=bool(args.json))
    if args.cmd == "inspect":
        return _inspect_g8d(args.path)
    if args.cmd == "serve":
        if args.prefill_keep is not None and not (0.0 < float(args.prefill_keep) <= 1.0):
            parser.error(f"--prefill-keep must be in (0.0, 1.0], got {args.prefill_keep}")
        if not (-2.0 <= float(args.presence_penalty) <= 2.0):
            parser.error(f"--presence-penalty must be in [-2.0, 2.0], got {args.presence_penalty}")
        if float(args.repetition_penalty) <= 0.0:
            parser.error(f"--repetition-penalty must be > 0.0, got {args.repetition_penalty}")
        if int(args.loop_cliff_tokens) < 32:
            parser.error(f"--loop-cliff-tokens must be >= 32, got {args.loop_cliff_tokens}")
        state = LocalInferenceState(
            model_path=args.model,
            model_name=args.model_name,
            upstream_url=args.upstream_url,
            gear=args.gear,
            ram_budget=args.ram_budget,
            prefill_keep_ratio=args.prefill_keep,
            presence_penalty=args.presence_penalty,
            repetition_penalty=args.repetition_penalty,
            enable_thinking=not bool(args.no_think),
            loop_escape=args.loop_escape,
            loop_cliff_tokens=int(args.loop_cliff_tokens),
            disable_engram=bool(args.no_engram),
            park_mode=args.park,
            park_idle_seconds=float(args.park_idle_seconds),
        )
        srv = make_invram_run_server(args.host, args.port, state)
        pub = state.g8d_meta.get("publisher", "InVRAM Labs")
        print(
            f"=== InVRAM Labs | invram-run v0.2.0 (FSL-1.1-Apache-2.0, local single-GPU) ===\n"
            f"[invram-run] Serving {state.model_name} (publisher={pub}) on http://{args.host}:{args.port}\n"
            f"[invram-run] gear={state.gear} ram_budget={state.ram_budget} prefill_keep={state.prefill_keep_ratio:.2f} "
            f"thinking={'on' if state.enable_thinking else 'off'} loop_escape={state.loop_escape_mode}(cliff={state.loop_cliff_tokens}) "
            f"tablefree={state.tablefree} park={state.park_mode} "
            f"presence_penalty={state.presence_penalty:.2f} repetition_penalty={state.repetition_penalty:.2f} | "
            f"OpenAI /v1/chat/completions + Anthropic /v1/messages SSE + PrefixHashRing",
            flush=True,
        )
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            state.close()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
