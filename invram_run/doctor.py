# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""`invram-run doctor`: Zero-telemetry local hardware, HugePage, & compiled kernel diagnostics."""
from __future__ import annotations

import json
import os
import pathlib
import platform
import sys
from typing import Any, Dict, List


def _read_host_ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def _read_thp_status() -> str:
    p = pathlib.Path("/sys/kernel/mm/transparent_hugepage/enabled")
    if p.is_file():
        try:
            return p.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    return "unknown"


def _probe_engine() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "compiled_engine_present": False,
        "ecubin_count": 0,
        "modules_ok": [],
        "errors": [],
    }
    try:
        import cryptography  # type: ignore  # noqa: F401
        info["cryptography_ok"] = True
    except Exception as exc:
        info["cryptography_ok"] = False
        info["errors"].append(f"cryptography missing (required for .ecubin decrypt; install without --no-deps or `pip install cryptography`): {exc}")

    try:
        import transformers  # type: ignore

        info["transformers_version"] = str(getattr(transformers, "__version__", "unknown"))
        qwen4_ok = False
        for _qm in ("transformers.models.qwen4_moe.modeling_qwen4_moe", "transformers.models.qwen4_exp.modeling_qwen4_exp"):
            try:
                __import__(_qm)
                qwen4_ok = True
                break
            except Exception:
                continue
        info["transformers_qwen4_ok"] = qwen4_ok
        if not qwen4_ok:
            info["errors"].append(
                f"transformers {info['transformers_version']} lacks qwen4_moe support; upgrade with `pip install 'transformers>=5.26.0'`"
            )
    except Exception as exc:
        info["transformers_version"] = None
        info["transformers_qwen4_ok"] = False
        info["errors"].append(
            f"transformers>=5.26.0 missing (required for Qwen4 .g8d packs; run `pip install 'transformers>=5.26.0'`): {exc}"
        )

    try:
        import safetensors  # type: ignore  # noqa: F401
        info["safetensors_ok"] = True
    except Exception as exc:
        info["safetensors_ok"] = False
        info["errors"].append(f"safetensors missing (required for sharded model packs; `pip install safetensors`): {exc}")

    try:
        import invram_run._engine as _eng  # type: ignore
        import invram_run._engine.kernels._cuda_driver as drv  # type: ignore

        info["compiled_engine_present"] = True
        eng_dir = pathlib.Path(_eng.__file__).resolve().parent
        info["compiled_so_count"] = len(list(eng_dir.rglob("*.so")))
        cubin_dir = pathlib.Path(drv.__file__).resolve().parent / "_aot_cubins"
        if cubin_dir.is_dir():
            info["ecubin_count"] = len(list(cubin_dir.glob("*.ecubin")))
        for label, mod_name in (
            ("g8d_container", "invram_run._engine.format.g8d"),
            ("runtime_loader", "invram_run._engine.serving.qwen4_loader"),
            ("dense_loader", "invram_run._engine.serving.qwen4_dense_loader"),
            ("mistral5_nano_loader", "invram_run._engine.serving.mistral5_nano_loader"),
            ("mistral5_nano_vision", "invram_run._engine.serving.mistral5_nano_vision"),
            ("deepseek_v4_loader", "invram_run._engine.serving.deepseek_v4_loader"),
            ("prefix_cache", "invram_run._engine.serving.prefix_ring"),
            ("anthropic_shim", "invram_run._engine.serving.anthropic_shim"),
        ):
            try:
                __import__(mod_name)
                info["modules_ok"].append(label)
            except Exception as exc:
                info["errors"].append(f"{label}: {exc}")
    except Exception as exc:
        info["errors"].append(str(exc))
    return info


def run_doctor() -> Dict[str, Any]:
    """Collect 100% local hardware, CUDA, HugePage, and compiled runtime diagnostics (zero network)."""
    import torch

    host_ram_gb = _read_host_ram_gb()
    thp = _read_thp_status()
    gpus: List[Dict[str, Any]] = []
    prefill_prec = "cpu"
    vram_gb = 0.0

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            cc = props.major * 10 + props.minor
            mem_gb = round(props.total_memory / 1e9, 2)
            if i == 0:
                vram_gb = mem_gb
                prefill_prec = "fp8" if cc >= 100 else ("int8" if cc >= 80 else ("fp16" if cc >= 70 else "fp32"))
            gpus.append(
                {
                    "index": i,
                    "name": props.name,
                    "sm": f"sm_{cc}",
                    "vram_gb": mem_gb,
                    "multi_processors": int(props.multi_processor_count),
                }
            )

    if vram_gb >= 15.5:
        tier = "pure_vram_1m"
        engram_mode = "full_ddr4_pin (10.5 GB)" if host_ram_gb >= 56.0 else "hot_pin_2.5gb + async_nvme_pread (~8 GB cold)"
        rec_ctx = f"1M (pure VRAM Native 4-bit K4V4 KV; Engram: {engram_mode})"
    elif vram_gb >= 11.5 and host_ram_gb >= 15.0:
        tier = "tiered_dram_1m_16gb_spec"
        engram_mode = "full_ddr4_pin (10.5 GB)" if host_ram_gb >= 56.0 else "hot_pin_1.5-2.5gb + async_nvme_pread (0ms L0->L2 stall)"
        rec_ctx = f"1M in 12 GB VRAM + 16 GB RAM (0.18 GiB Hot VRAM + 5.76 GB Host RAM Native 4-bit K4V4 KV + {engram_mode})"
    elif vram_gb >= 7.5:
        tier = "compact_8gb"
        rec_ctx = "1M via tiered host CPU RAM KV (Qwen4-35B-A3B-Gauss8D-8GB-1M: 7.98 GiB weights in VRAM, 0 MB Engram)"
    else:
        tier = "cpu_or_small_gpu"
        rec_ctx = "CPU / small checkpoint mode"

    from invram_run import __version__ as _invram_ver

    return {
        "invram_run_version": _invram_ver,
        "license": "Non-Converting Free Local / Commercial Binary (Patent Pending; zero telemetry — https://invram.ai)",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpus": gpus,
        "host_ram_gb": host_ram_gb,
        "transparent_hugepage": thp,
        "recommended_prefill_precision": prefill_prec,
        "recommended_memory_tier": tier,
        "recommended_qwen4_35b_context": rec_ctx,
        "engine": _probe_engine(),
    }


def format_doctor_report(report: Dict[str, Any]) -> str:
    lines = [
        "=== invram-run doctor (100% local, zero telemetry) ===",
        f"Version          : {report['invram_run_version']} ({report['license']})",
        f"Python / PyTorch : {report['python']} / {report['torch']} ({report['platform']})",
        f"Host RAM / THP   : {report['host_ram_gb']} GB / {report['transparent_hugepage']}",
    ]
    if report["gpus"]:
        for g in report["gpus"]:
            lines.append(
                f"GPU[{g['index']}]           : {g['name']} ({g['sm']}, {g['vram_gb']} GB VRAM, {g['multi_processors']} SMs)"
            )
    else:
        lines.append("GPU              : None detected (CUDA unavailable)")
    lines.extend(
        [
            f"Prefill Kernel   : Native MoE ({report['recommended_prefill_precision'].upper()})",
            f"Memory Profile   : {report['recommended_memory_tier']} -> {report['recommended_qwen4_35b_context']}",
            f"Compiled Engine  : present={report['engine']['compiled_engine_present']} | "
            f"ecubins={report['engine']['ecubin_count']} | "
            f"modules={len(report['engine']['modules_ok'])}",
            f"Transformers     : {report['engine'].get('transformers_version') or 'missing'} "
            f"(qwen4_moe={report['engine'].get('transformers_qwen4_ok', False)})",
        ]
    )
    if report["engine"]["errors"]:
        lines.append(f"Engine Warnings  : {report['engine']['errors']}")
    return "\n".join(lines)


def doctor_main(as_json: bool = False) -> int:
    rep = run_doctor()
    if as_json:
        print(json.dumps(rep, indent=2))
    else:
        rendered = False
        try:
            from invram_run.tui import render_doctor_panel

            rendered = render_doctor_panel(rep)
        except Exception:
            rendered = False
        if not rendered:
            print(format_doctor_report(rep))
    return 0 if rep["engine"]["compiled_engine_present"] else 0
