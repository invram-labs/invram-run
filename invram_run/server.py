# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""Single-GPU Local Inference HTTP Server: OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` SSE + PrefixHashRing."""
from __future__ import annotations

import json
import pathlib
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from invram_run._engine.serving.loop_escape import (  # type: ignore
    LoopEscapeStats,
    resolve_loop_escape_mode,
    wrap_generate_stream_with_loop_escape,
)
from invram_run._engine.serving.prefix_ring import (  # type: ignore
    PrefixHashRing,
    normalize_messages_strip_think,
)
from invram_run._engine.serving.deepseek_v4_loader import (  # type: ignore
    MultiShardG8DStreamLoader,
    is_deepseek_v4_pack_path,
    resolve_deepseek_v4_engram_mode,
    summarize_deepseek_v4_pack,
)
from invram_run._engine.serving.muse_glimmer_loader import (  # type: ignore
    NativeMuseGlimmerRuntime,
    is_muse_glimmer_pack_path,
    summarize_muse_glimmer_pack,
)
from invram_run._engine.serving.qwen4_dense_loader import (  # type: ignore
    NativeQwen4DenseRuntime,
    is_qwen4_dense_g8d,
    summarize_qwen4_dense_pack,
)
try:
    from invram_run._engine.serving.mistral5_nano_loader import (  # type: ignore
        NativeMistral5NanoRuntime,
        is_mistral5_nano_g8d,
        summarize_mistral5_nano_pack,
    )
except ImportError:
    NativeMistral5NanoRuntime = None  # type: ignore[assignment,misc]
    is_mistral5_nano_g8d = None  # type: ignore[assignment]
    summarize_mistral5_nano_pack = None  # type: ignore[assignment]
from invram_run._engine.serving.qwen4_loader import (  # type: ignore
    NativeQwen4Drop1Runtime,
    resolve_model_pack_paths,
)
from invram_run import __version__ as INVRAM_RUN_VERSION
from invram_run.tool_parser import (
    flatten_message_content,
    parse_assistant_output,
    parse_assistant_stream,
    stream_anthropic_sse,
    stream_openai_sse,
)
from invram_run.webui import render_dashboard_html


def _load_anthropic_shim():
    from invram_run._engine.serving.anthropic_shim import (  # type: ignore
        anthropic_to_openai_request,
        openai_to_anthropic_response,
        proxy_anthropic_messages,
        stream_text_as_anthropic_sse,
    )

    return (
        anthropic_to_openai_request,
        openai_to_anthropic_response,
        proxy_anthropic_messages,
        stream_text_as_anthropic_sse,
    )


def _stream_text_as_openai_sse(
    chunks: Iterable[str],
    model: str,
    completion_id: Optional[str] = None,
    stop_sequences: Optional[List[str]] = None,
    parse_tools: bool = True,
    prompt_tokens: Optional[int] = None,
    include_usage: bool = True,
    finish_reason_fn: Optional[Any] = None,
    initial_state: str = "TEXT",
) -> Iterable[bytes]:
    yield from stream_openai_sse(
        chunks,
        model=model,
        completion_id=completion_id,
        stop_sequences=stop_sequences,
        parse_tools=parse_tools,
        prompt_tokens=prompt_tokens,
        include_usage=include_usage,
        finish_reason_fn=finish_reason_fn,
        initial_state=initial_state,
    )


def _extract_stop_sequences(req: Dict[str, Any]) -> Optional[List[str]]:
    raw = req.get("stop") if "stop" in req else req.get("stop_sequences")
    if isinstance(raw, str) and raw:
        return [raw]
    if isinstance(raw, list):
        stops = [str(s) for s in raw if isinstance(s, str) and s]
        return stops or None
    return None


def _build_openai_assistant_message(
    parsed: Dict[str, Any],
    *,
    hit_length: bool = False,
) -> Tuple[Dict[str, Any], str]:
    msg: Dict[str, Any] = {"role": "assistant"}
    if parsed["thinking"]:
        msg["reasoning_content"] = parsed["thinking"]
    tcs = parsed["tool_calls"]
    if tcs:
        msg["content"] = parsed["text"] if parsed["text"] else None
        msg["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {"name": tc["name"], "arguments": tc["arguments_json"]},
            }
            for tc in tcs
        ]
        return msg, "tool_calls"
    msg["content"] = parsed["text"]
    return msg, ("length" if hit_length else "stop")


def _simple_prompt_tokens(messages: List[Dict[str, Any]]) -> List[int]:
    """Deterministic lightweight byte-level token proxy for PrefixHashRing when no external tokenizer is attached."""
    parts: List[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", ""))
        txt = flatten_message_content(m.get("content"))
        tcs = m.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            txt = f"{txt}\n{json.dumps(tcs, sort_keys=True, ensure_ascii=False)}" if txt else json.dumps(tcs, sort_keys=True, ensure_ascii=False)
        parts.append(f"{role}:{txt}")
    return list("\n".join(parts).encode("utf-8"))


class LocalInferenceState:
    """Holds loaded `.g8d` metadata, `PrefixHashRing` session index, and text generator callback."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        model_name: str = "invram-g8d-local",
        upstream_url: Optional[str] = None,
        generate_fn: Optional[Callable[[Dict[str, Any]], Tuple[Iterable[str], int, int]]] = None,
        prefix_block_size: int = 64,
        gear: str = "fast",
        ram_budget: str = "auto",
        prefill_keep_ratio: Optional[float] = None,
        presence_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        enable_thinking: bool = True,
        loop_escape: Optional[str] = None,
        loop_cliff_tokens: int = 4500,
        disable_engram: bool = False,
        engram_tier: str = "auto",
        engram_size: str = "auto",
        engram_storage: str = "auto",
        engram_device: str = "cpu",
        park_mode: str = "none",
        park_idle_seconds: float = 300.0,
        max_seq_len: Optional[int] = None,
        kv_cache_dtype: str = "fp4",
        load_native_weights: bool = True,
    ):
        if gear not in ("fast", "auto", "deep"):
            raise ValueError(f"Unsupported gear={gear!r}; expected 'fast', 'auto', or 'deep'")
        if park_mode not in ("none", "ram"):
            raise ValueError(f"Unsupported park_mode={park_mode!r}; expected 'none' or 'ram'")
        if str(engram_tier).strip().lower() not in (
            "auto", "none", "off", "compact", "512m", "1.9g", "coding", "full", "ram", "nvme"
        ):
            raise ValueError(
                f"Unsupported engram_tier={engram_tier!r}; expected auto|none|compact|full|ram|nvme"
            )
        if str(engram_size).strip().lower() not in ("auto", "none", "off", "compact", "512m", "1.9g", "coding", "full"):
            raise ValueError(f"Unsupported engram_size={engram_size!r}; expected auto|none|compact|full")
        if str(engram_storage).strip().lower() not in ("auto", "ram", "nvme", "none", "off"):
            raise ValueError(f"Unsupported engram_storage={engram_storage!r}; expected auto|ram|nvme|none")
        if str(engram_device).strip().lower() not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported engram_device={engram_device!r}; expected 'cpu' or 'cuda'")
        if prefill_keep_ratio is not None and not (0.0 < float(prefill_keep_ratio) <= 1.0):
            raise ValueError(f"prefill_keep_ratio must be in (0.0, 1.0], got {prefill_keep_ratio!r}")
        if not (-2.0 <= float(presence_penalty) <= 2.0):
            raise ValueError(f"presence_penalty must be in [-2.0, 2.0], got {presence_penalty!r}")
        if float(repetition_penalty) <= 0.0:
            raise ValueError(f"repetition_penalty must be > 0.0, got {repetition_penalty!r}")
        if int(loop_cliff_tokens) < 32:
            raise ValueError(f"loop_cliff_tokens must be >= 32, got {loop_cliff_tokens!r}")
        if max_seq_len is not None and int(max_seq_len) < 256:
            raise ValueError(f"max_seq_len must be >= 256, got {max_seq_len!r}")
        if str(kv_cache_dtype).strip().lower() not in ("auto", "fp8", "fp4", "bf16"):
            raise ValueError(f"Unsupported kv_cache_dtype={kv_cache_dtype!r}; expected 'fp8', 'fp4', or 'bf16'")
        self.model_path = pathlib.Path(model_path) if model_path else None
        self.pack_dir: Optional[pathlib.Path] = None
        self.g8d_path: Optional[pathlib.Path] = None
        self.pack_format: str = "none"
        self.pack_info: Dict[str, Any] = {}
        self.model_name = model_name
        self.upstream_url = upstream_url
        self.gear = gear
        self.ram_budget = str(ram_budget)
        self.max_seq_len: int = int(max_seq_len) if max_seq_len is not None else 8192
        self.kv_cache_dtype: str = "fp4" if str(kv_cache_dtype).strip().lower() == "auto" else str(kv_cache_dtype).strip().lower()
        self.prefill_keep_ratio: float = float(prefill_keep_ratio) if prefill_keep_ratio is not None else 1.0
        self.presence_penalty: float = float(presence_penalty)
        self.repetition_penalty: float = float(repetition_penalty)
        self.enable_thinking: bool = bool(enable_thinking)
        self.loop_escape_mode: str = resolve_loop_escape_mode(
            loop_escape,
            enable_thinking=self.enable_thinking,
            default_mode="rollback",
        )
        self.loop_cliff_tokens: int = max(32, int(loop_cliff_tokens))
        self.last_loop_escape_stats: Dict[str, Any] = LoopEscapeStats(
            loop_escape_mode=self.loop_escape_mode
        ).as_dict()
        try:
            from invram_run._engine.layers.modular_engram import resolve_universal_engram_config  # type: ignore
        except ImportError:
            try:
                from invram_pro.layers.modular_engram import resolve_universal_engram_config  # type: ignore
            except ImportError:
                def resolve_universal_engram_config(  # type: ignore[misc]
                    *,
                    engram_tier: Optional[str] = "auto",
                    engram_size: Optional[str] = "auto",
                    engram_storage: Optional[str] = "auto",
                    disable_engram: bool = False,
                ) -> Dict[str, str]:
                    rt = str(engram_tier or "auto").strip().lower()
                    rs = str(engram_size or "auto").strip().lower()
                    rst = str(engram_storage or "auto").strip().lower()
                    if disable_engram or rt in ("none", "off") or rs in ("none", "off") or rst in ("none", "off"):
                        return {"size": "none", "storage": "none", "legacy_tier": "none"}
                    stor = rst if rst != "auto" else (rt if rt in ("ram", "nvme") else "auto")
                    if rs != "auto":
                        sz = "compact" if rs in ("compact", "512m", "1.9g", "coding") else ("full" if rs == "full" else "auto")
                        lt = "512m" if rs == "512m" else ("1.9g" if sz == "compact" else ("full" if sz == "full" else "auto"))
                    elif rt in ("compact", "512m", "1.9g", "coding", "full"):
                        sz = "full" if rt == "full" else "compact"
                        lt = "512m" if rt == "512m" else ("1.9g" if sz == "compact" else "full")
                        if stor == "auto":
                            stor = "ram"
                    else:
                        sz, lt = "auto", "auto"
                    return {"size": sz, "storage": stor, "legacy_tier": lt}

        _eng_cfg = resolve_universal_engram_config(
            engram_tier=engram_tier,
            engram_size=engram_size,
            engram_storage=engram_storage,
            disable_engram=disable_engram,
        )
        self.disable_engram: bool = bool(disable_engram or _eng_cfg["size"] == "none" or _eng_cfg["storage"] == "none")
        self.engram_size: str = "none" if self.disable_engram else _eng_cfg["size"]
        self.engram_storage: str = "none" if self.disable_engram else _eng_cfg["storage"]
        self.engram_tier: str = "none" if self.disable_engram else (
            _eng_cfg["legacy_tier"] if _eng_cfg["legacy_tier"] != "auto" else self.engram_storage
        )
        self.engram_device: str = str(engram_device).strip().lower()
        self.tablefree: bool = bool(self.disable_engram)
        self.park_mode: str = str(park_mode)
        self.park_idle_seconds: float = max(0.0, float(park_idle_seconds))
        self._park_stop_ev = threading.Event()
        self._park_thread: Optional[threading.Thread] = None
        self.prefix_ring = PrefixHashRing(max_entries=64, block_size=prefix_block_size)
        self.g8d_meta: Dict[str, Any] = {}
        self._g8d_reader = None
        self._native_runtime: Any = None
        self._generate_fn = generate_fn
        self._started_at: float = time.time()
        self._stats_lock = threading.Lock()
        self._runtime_lock = threading.RLock()
        self._last_tok_s: float = 0.0
        self._live_tok_s: float = 0.0
        self._last_ttft_ms: Optional[float] = None
        self._last_prompt_tokens: int = 0
        self._last_completion_tokens: int = 0
        self._last_prefix_hit_tokens: int = 0
        self._total_requests: int = 0
        self._total_tokens_generated: int = 0
        self._generating: bool = False

        if self.model_path is not None:
            if is_deepseek_v4_pack_path(self.model_path):
                if max_seq_len is None:
                    self.max_seq_len = 1048576
                ds_info = summarize_deepseek_v4_pack(self.model_path)
                self.pack_format = str(ds_info.get("pack_format") or "g8d-sharded")
                self.pack_dir = pathlib.Path(ds_info["pack_dir"])
                self.pack_info = ds_info
                if self.pack_format == "g8d-sharded":
                    ds_loader = MultiShardG8DStreamLoader(self.model_path)
                    self.g8d_meta = dict(ds_loader.metadata)
                else:
                    self.g8d_meta = {
                        "format_version": ds_info.get("format_version", "vq1-maxcrush-v1"),
                        "model_arch": ds_info.get("model_arch", "deepseek_v4_1_flash"),
                        "publisher": ds_info.get("publisher", "InVRAM Labs"),
                    }
                self.engram_tier = resolve_deepseek_v4_engram_mode(
                    "none" if self.disable_engram else (self.engram_storage if self.engram_storage != "auto" else engram_tier)
                )
                self.engram_storage = self.engram_tier
                self.engram_size = "none" if self.engram_tier == "none" else (
                    self.engram_size if self.engram_size != "auto" else "full"
                )
                self.tablefree = self.engram_tier == "none"
                if model_name == "invram-g8d-local":
                    self.model_name = self.pack_dir.name
                if load_native_weights and self._generate_fn is None and self.upstream_url is None:
                    from invram_run._engine.serving.deepseek_v4_fast_engine import (  # type: ignore
                        DeepSeekV4ServingRuntime,
                        load_v41_maxcrush_fast,
                    )

                    ds_model, ds_tok, ds_engine, ds_load_stats = load_v41_maxcrush_fast(
                        self.pack_dir,
                        engram_mode=self.engram_tier,
                        max_seq_len=self.max_seq_len,
                        kv_cache_dtype=self.kv_cache_dtype,
                    )
                    self._native_runtime = DeepSeekV4ServingRuntime(
                        ds_model,
                        ds_tok,
                        ds_engine,
                        ds_engine.dsv41_model,
                        use_mtp=bool(ds_load_stats.get("mtp_layers_loaded", 0) > 0),
                        model_id=self.model_name,
                        default_enable_thinking=False,
                        engram_mode=self.engram_tier,
                        load_stats=ds_load_stats,
                    )
                    self._generate_fn = self._native_runtime.generate_stream_request
            elif is_muse_glimmer_pack_path(self.model_path):
                if max_seq_len is None:
                    self.max_seq_len = 1048576
                mg_info = summarize_muse_glimmer_pack(self.model_path)
                self.pack_format = "g8d"
                self.pack_dir = pathlib.Path(mg_info["pack_dir"])
                self.g8d_path = pathlib.Path(mg_info["g8d_path"])
                self.g8d_meta = dict(mg_info.get("metadata") or {})
                self.pack_info = {
                    "has_g8d": True,
                    "has_config": True,
                    "has_tokenizer": bool(mg_info.get("has_tokenizer", False)),
                    "tablefree": True,
                    "engram_tiers": [],
                    "has_engram_int4": False,
                    "has_vision": bool(mg_info.get("has_vision", False)),
                    "has_mixed_experts": False,
                    "has_drafter": bool(mg_info.get("has_drafter", False)),
                }
                if model_name == "invram-g8d-local":
                    self.model_name = self.pack_dir.name if self.model_path.is_dir() else self.g8d_path.stem
                if load_native_weights and self._generate_fn is None and self.upstream_url is None:
                    self._native_runtime = NativeMuseGlimmerRuntime(
                        model_path=self.g8d_path,
                        use_k4v2=True,
                        use_drafter=True,
                        default_enable_thinking=self.enable_thinking,
                    )
                    self._generate_fn = self._native_runtime.generate_stream
            elif is_qwen4_dense_g8d(self.model_path):
                if max_seq_len is None:
                    self.max_seq_len = 1048576
                qd_info = summarize_qwen4_dense_pack(self.model_path)
                self.pack_format = "g8d"
                self.pack_dir = pathlib.Path(qd_info["pack_dir"])
                self.g8d_path = pathlib.Path(qd_info["g8d_path"])
                self.g8d_meta = dict(qd_info.get("metadata") or {})
                qd_engram_tiers = list(qd_info.get("engram_tiers") or [])
                qd_has_engram = bool(qd_info.get("has_engram", False))
                self.pack_info = {
                    "has_g8d": True,
                    "has_config": True,
                    "has_tokenizer": bool(qd_info.get("has_tokenizer", False)),
                    "tablefree": bool(self.disable_engram or (not qd_has_engram)),
                    "engram_tiers": qd_engram_tiers,
                    "engram_sizes": list(qd_info.get("engram_sizes") or (["none", "compact"] if qd_has_engram else ["none"])),
                    "has_engram": qd_has_engram,
                    "has_engram_int4": False,
                    "has_vision": False,
                    "has_mixed_experts": False,
                    "has_drafter": bool(qd_info.get("has_mtp", False)),
                }
                self.tablefree = bool(self.pack_info["tablefree"])
                if not qd_has_engram or self.disable_engram:
                    self.engram_size = "none"
                    self.engram_storage = "none"
                    self.engram_tier = "none"
                else:
                    if self.engram_size == "auto":
                        self.engram_size = "compact"
                    if self.engram_storage == "auto":
                        self.engram_storage = "ram"
                    self.engram_tier = "1.9g" if self.engram_size == "compact" else self.engram_size
                if model_name == "invram-g8d-local":
                    self.model_name = self.pack_dir.name if self.model_path.is_dir() else self.g8d_path.stem
                if load_native_weights and self._generate_fn is None and self.upstream_url is None:
                    self._native_runtime = NativeQwen4DenseRuntime(
                        model_path=self.g8d_path,
                        kv_mode="k4v2",
                        hot_vram_budget_gb=0.05,
                        default_enable_thinking=self.enable_thinking,
                        disable_engram=self.disable_engram,
                        engram_size=self.engram_size,
                        engram_storage=self.engram_storage,
                        engram_device=self.engram_device,
                    )
                    self.engram_size = str(getattr(self._native_runtime, "engram_size", self.engram_size))
                    self.engram_storage = str(getattr(self._native_runtime, "engram_storage", self.engram_storage))
                    self.engram_tier = str(getattr(self._native_runtime, "engram_tier", self.engram_tier))
                    self.tablefree = bool(self.engram_size == "none")
                    self._generate_fn = self._native_runtime.generate_stream
            elif is_mistral5_nano_g8d is not None and is_mistral5_nano_g8d(self.model_path):
                if max_seq_len is None:
                    self.max_seq_len = 1048576
                assert summarize_mistral5_nano_pack is not None
                m5_info = summarize_mistral5_nano_pack(self.model_path)
                self.pack_format = "g8d"
                self.pack_dir = pathlib.Path(m5_info["pack_dir"])
                self.g8d_path = pathlib.Path(m5_info["g8d_path"])
                self.g8d_meta = dict(m5_info.get("metadata") or {})
                self.pack_info = {
                    "has_g8d": True,
                    "has_config": True,
                    "has_tokenizer": bool(m5_info.get("has_tokenizer", False)),
                    "tablefree": True,
                    "engram_tiers": [],
                    "has_engram_int4": False,
                    "has_vision": bool(m5_info.get("has_vision", False)),
                    "has_mixed_experts": False,
                    "has_drafter": bool(m5_info.get("has_mtp", False)),
                }
                if model_name == "invram-g8d-local":
                    self.model_name = self.pack_dir.name if self.model_path.is_dir() else self.g8d_path.stem
                if load_native_weights and self._generate_fn is None and self.upstream_url is None:
                    assert NativeMistral5NanoRuntime is not None
                    self._native_runtime = NativeMistral5NanoRuntime(
                        self.g8d_path,
                        kv_mode=("bf16" if self.kv_cache_dtype == "bf16" else "fp8"),
                        use_mtp=True,
                        max_seq_len=self.max_seq_len,
                    )
                    self._generate_fn = self._native_runtime.generate_stream_request
            else:
                info = resolve_model_pack_paths(self.model_path)
                self.pack_info = info
                self.pack_dir = info["pack_dir"]
                self.g8d_path = info["g8d_path"]
                self.tablefree = bool(self.disable_engram or info.get("tablefree", False))
                if info["has_g8d"]:
                    from invram_run._engine.format.g8d import open_g8d  # type: ignore

                    self.pack_format = "g8d"
                    self._g8d_reader = open_g8d(self.g8d_path, verify_codebook=True, hugepages=True)
                    self.g8d_meta = dict(self._g8d_reader.metadata)
                    if model_name == "invram-g8d-local":
                        self.model_name = self.pack_dir.name if self.model_path.is_dir() else self.g8d_path.stem
                    if (
                        load_native_weights
                        and self._generate_fn is None
                        and self.upstream_url is None
                        and info["is_full_drop1_pack"]
                        and self._g8d_reader.has_experts_slab()
                    ):
                        self._native_runtime = NativeQwen4Drop1Runtime(
                            pack_dir=self.pack_dir,
                            g8d_path=self.g8d_path,
                            ram_budget=self.ram_budget,
                            gear=self.gear,
                            prefill_keep_ratio=prefill_keep_ratio,
                            default_presence_penalty=self.presence_penalty,
                            default_repetition_penalty=self.repetition_penalty,
                            default_enable_thinking=self.enable_thinking,
                            default_loop_escape=self.loop_escape_mode,
                            default_loop_cliff_tokens=self.loop_cliff_tokens,
                            disable_engram=self.disable_engram,
                            engram_tier=self.engram_tier,
                            engram_size=self.engram_size,
                            engram_storage=self.engram_storage,
                            engram_device=self.engram_device,
                            park_mode=self.park_mode,
                        )
                        self.prefill_keep_ratio = float(self._native_runtime.prefill_keep_ratio)
                        self.tablefree = bool(self._native_runtime.tablefree)
                        self.engram_tier = str(getattr(self._native_runtime, "engram_tier", self.engram_tier))
                        self.engram_size = str(getattr(self._native_runtime, "engram_size", self.engram_size))
                        self.engram_storage = str(getattr(self._native_runtime, "engram_storage", self.engram_storage))
                        self._generate_fn = self._native_runtime.generate_stream

        if self.park_mode == "ram" and self.park_idle_seconds > 0.0 and self._native_runtime is not None:
            def _idle_park_loop() -> None:
                while not self._park_stop_ev.wait(timeout=min(5.0, max(0.5, self.park_idle_seconds * 0.25))):
                    with self._runtime_lock:
                        rt = self._native_runtime
                        if rt is not None and not bool(getattr(rt, "is_parked", False)):
                            if (time.time() - float(getattr(rt, "_last_request_ts", 0.0))) >= self.park_idle_seconds:
                                try:
                                    rt.park_to_ram()
                                except Exception:
                                    pass

            self._park_thread = threading.Thread(target=_idle_park_loop, name="invram-idle-park", daemon=True)
            self._park_thread.start()

    def park_to_ram(self) -> Dict[str, Any]:
        with self._runtime_lock:
            if self._native_runtime is not None and hasattr(self._native_runtime, "park_to_ram"):
                return self._native_runtime.park_to_ram()
        return {"parked": False, "native_runtime_loaded": self._native_runtime is not None}

    def wake_from_ram(self) -> Dict[str, Any]:
        with self._runtime_lock:
            if self._native_runtime is not None and hasattr(self._native_runtime, "wake_from_ram"):
                return self._native_runtime.wake_from_ram()
        return {"parked": False, "native_runtime_loaded": self._native_runtime is not None}

    def close(self) -> None:
        self._park_stop_ev.set()
        with self._runtime_lock:
            if self._native_runtime is not None:
                if hasattr(self._native_runtime, "close"):
                    self._native_runtime.close()
                self._native_runtime = None
            if self._g8d_reader is not None:
                self._g8d_reader.close()
                self._g8d_reader = None

    def match_and_register_prefix(self, messages: List[Dict[str, Any]]) -> Tuple[Optional[str], int]:
        norm_msgs = normalize_messages_strip_think(messages)
        toks_norm = _simple_prompt_tokens(norm_msgs)
        sid, matched, _ = self.prefix_ring.lookup_longest_prefix(toks_norm)
        new_sid = f"sess_{uuid.uuid4().hex[:10]}"
        self.prefix_ring.register(new_sid, toks_norm, meta={"ts": time.time()})
        return sid, matched

    def _wrap_telemetry_stream(self, chunks: Iterable[str], prompt_tokens: int) -> Iterable[str]:
        t0 = time.perf_counter()
        with self._stats_lock:
            self._generating = True
            self._total_requests += 1
            self._last_prompt_tokens = int(prompt_tokens)
            self._last_completion_tokens = 0
            self._live_tok_s = 0.0

        def _gen() -> Iterable[str]:
            t_first: Optional[float] = None
            n_toks = 0
            try:
                for piece in chunks:
                    if piece:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                            ttft_ms = round((t_first - t0) * 1000.0, 1)
                            with self._stats_lock:
                                self._last_ttft_ms = ttft_ms
                        n_toks += 1
                        dt = max(1e-6, (now - t_first) if n_toks > 1 else (now - t0))
                        with self._stats_lock:
                            self._last_completion_tokens = n_toks
                            self._live_tok_s = round(n_toks / dt, 1)
                    yield piece
            finally:
                if hasattr(chunks, "close"):
                    try:
                        chunks.close()  # type: ignore[attr-defined]
                    except Exception:
                        pass
                t_end = time.perf_counter()
                with self._stats_lock:
                    self._generating = False
                    self._live_tok_s = 0.0
                    self._total_tokens_generated += n_toks
                    if n_toks > 0:
                        dt_final = max(
                            1e-6,
                            (t_end - t_first) if (t_first is not None and n_toks > 1) else (t_end - t0),
                        )
                        self._last_tok_s = round(n_toks / dt_final, 1)

        return _gen()

    @staticmethod
    def _extract_runtime_kv_cache_mib(rt: Any) -> Optional[float]:
        """Extract active KV cache footprint in MiB from any native runtime without allocating."""
        if rt is None:
            return None
        try:
            for attr in ("last_kv_cache_mib", "kv_cache_mib"):
                val = getattr(rt, attr, None)
                if isinstance(val, (int, float)) and val >= 0:
                    return round(float(val), 2)
            if hasattr(rt, "get_stats") and callable(rt.get_stats):
                st = rt.get_stats()
                if isinstance(st, dict):
                    val = st.get("kv_cache_mib")
                    if isinstance(val, (int, float)) and val >= 0:
                        return round(float(val), 2)
            last_st = getattr(rt, "last_stats", None)
            if isinstance(last_st, dict):
                val = last_st.get("kv_cache_mib")
                if isinstance(val, (int, float)) and val >= 0:
                    return round(float(val), 2)
            for store_attr in ("kv_store", "_kv_store", "kv_cache", "_kv_cache"):
                st_obj = getattr(rt, store_attr, None)
                if st_obj is not None and hasattr(st_obj, "memory_bytes") and callable(st_obj.memory_bytes):
                    nbytes = int(st_obj.memory_bytes())
                    if nbytes >= 0:
                        return round(nbytes / float(1024 * 1024), 2)
            total_bytes = 0
            for holder_attr in ("fast_decoder", "cg_verifier", "_cg_verifier", "fast_engine"):
                holder = getattr(rt, holder_attr, None)
                if holder is None:
                    continue
                for buf_attr in ("k_buf", "v_buf", "k_cache", "v_cache", "kv_cache", "kv_pool"):
                    buf = getattr(holder, buf_attr, None)
                    if buf is not None and hasattr(buf, "numel") and hasattr(buf, "element_size"):
                        total_bytes += int(buf.numel()) * int(buf.element_size())
            if total_bytes > 0:
                return round(total_bytes / float(1024 * 1024), 2)
        except Exception:
            return None
        return None

    @staticmethod
    def _extract_runtime_speculative_avg_tau(rt: Any) -> Optional[float]:
        """Extract latest speculative decode tokens/step (`avg_tau`) across all native runtimes."""
        if rt is None:
            return None
        try:
            direct = getattr(rt, "last_speculative_avg_tau", None)
            if isinstance(direct, (int, float)) and direct > 0:
                return round(float(direct), 2)
            for d_attr in ("last_mtp_stats", "last_stats"):
                d = getattr(rt, d_attr, None)
                if isinstance(d, dict):
                    for k in ("speculative_avg_tau", "avg_tau", "mean_tokens_per_step", "mtp_mean_toks_per_step"):
                        val = d.get(k)
                        if isinstance(val, (int, float)) and val > 0:
                            return round(float(val), 2)
            if hasattr(rt, "get_stats") and callable(rt.get_stats):
                st = rt.get_stats()
                if isinstance(st, dict):
                    for k in ("speculative_avg_tau", "avg_tau", "mean_tokens_per_step", "mtp_mean_toks_per_step"):
                        val = st.get(k)
                        if isinstance(val, (int, float)) and val > 0:
                            return round(float(val), 2)
        except Exception:
            return None
        return None

    def get_live_stats(self) -> Dict[str, Any]:
        """Return lightweight local runtime telemetry for `GET /v1/invram/stats`."""
        rt = self._native_runtime
        gpu_name = "CPU / No CUDA GPU"
        vram_alloc_gib = 0.0
        vram_reserved_gib = 0.0
        vram_total_gib = 0.0
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                gpu_name = str(torch.cuda.get_device_name(0))
                vram_alloc_gib = round(float(torch.cuda.memory_allocated(0)) / float(1024**3), 2)
                vram_reserved_gib = round(float(torch.cuda.memory_reserved(0)) / float(1024**3), 2)
                props = torch.cuda.get_device_properties(0)
                vram_total_gib = round(float(props.total_memory) / float(1024**3), 2)
        except Exception:
            pass

        vis_obj = getattr(rt, "vision", None) if rt is not None else None
        vis_st = (
            vis_obj.status()
            if (vis_obj is not None and hasattr(vis_obj, "status"))
            else {
                "available": bool(self.pack_info.get("has_vision") or self.g8d_meta.get("has_vision")),
                "loaded": False,
                "vision_vram_mb": 0.0,
            }
        )
        with self._stats_lock:
            generating = self._generating
            live_tok_s = self._live_tok_s
            last_tok_s = self._last_tok_s
            last_ttft_ms = self._last_ttft_ms
            last_prompt = self._last_prompt_tokens
            last_comp = self._last_completion_tokens
            last_prefix_hits = self._last_prefix_hit_tokens
            total_reqs = self._total_requests
            total_toks = self._total_tokens_generated

        rt_prefix = getattr(rt, "last_prefix_hit_tokens", None) if rt is not None else None
        prefix_hit_tokens = int(rt_prefix) if isinstance(rt_prefix, (int, float)) else int(last_prefix_hits)
        kv_cache_mib = self._extract_runtime_kv_cache_mib(rt)
        speculative_avg_tau = self._extract_runtime_speculative_avg_tau(rt)

        return {
            "status": "ok",
            "version": INVRAM_RUN_VERSION,
            "model": self.model_name,
            "pack_format": self.pack_format,
            "publisher": self.g8d_meta.get("publisher") or "InVRAM Labs",
            "gpu_name": gpu_name,
            "vram_allocated_gib": vram_alloc_gib,
            "vram_reserved_gib": vram_reserved_gib,
            "vram_total_gib": vram_total_gib,
            "tok_s": live_tok_s if generating else last_tok_s,
            "live_tok_s": live_tok_s,
            "last_tok_s": last_tok_s,
            "last_ttft_ms": last_ttft_ms,
            "generating": generating,
            "context_tokens": last_prompt + last_comp,
            "last_prompt_tokens": last_prompt,
            "last_completion_tokens": last_comp,
            "prefix_hit_tokens": prefix_hit_tokens,
            "kv_cache_mib": kv_cache_mib,
            "speculative_avg_tau": speculative_avg_tau,
            "max_seq_len": self.max_seq_len,
            "kv_cache_dtype": self.kv_cache_dtype,
            "has_vision": bool(vis_st.get("available")),
            "vision_vram_mb": float(vis_st.get("vision_vram_mb", 0.0)),
            "park_mode": self.park_mode,
            "parked": bool(getattr(rt, "is_parked", False)) if rt is not None else False,
            "enable_thinking": self.enable_thinking,
            "loop_escape_mode": self.loop_escape_mode,
            "engram_tier": self.engram_tier,
            "engram_size": self.engram_size,
            "engram_storage": self.engram_storage,
            "engram_device": self.engram_device,
            "native_runtime_loaded": rt is not None,
            "prefix_ring_sessions": len(self.prefix_ring),
            "total_requests": total_reqs,
            "total_tokens_generated": total_toks,
            "uptime_seconds": round(max(0.0, time.time() - self._started_at), 1),
        }

    def generate_stream(self, oai_req: Dict[str, Any]) -> Tuple[Iterable[str], int, int]:
        if self._native_runtime is not None:
            self._runtime_lock.acquire()
            try:
                rt = self._native_runtime
                if hasattr(rt, "generate_stream_request"):
                    it, p_toks, max_new = rt.generate_stream_request(oai_req)
                else:
                    it, p_toks, max_new = rt.generate_stream(oai_req)
            except Exception:
                self._runtime_lock.release()
                raise

            lock_released = False

            def _release_once() -> None:
                nonlocal lock_released
                if not lock_released:
                    lock_released = True
                    self._runtime_lock.release()

            def _sync_stats_iter() -> Iterable[str]:
                try:
                    yield from it
                finally:
                    try:
                        if hasattr(it, "close"):
                            it.close()
                        if self._native_runtime is not None:
                            les = getattr(self._native_runtime, "last_loop_escape_stats", None)
                            if isinstance(les, dict):
                                self.last_loop_escape_stats = dict(les)
                    finally:
                        _release_once()

            return self._wrap_telemetry_stream(_sync_stats_iter(), p_toks), p_toks, max_new
        if self._generate_fn is not None:
            def _sink(st: Dict[str, Any]) -> None:
                self.last_loop_escape_stats = dict(st)

            stream_it, p_toks, max_new = wrap_generate_stream_with_loop_escape(
                self._generate_fn,
                oai_req,
                default_mode=self.loop_escape_mode,
                default_cliff_tokens=self.loop_cliff_tokens,
                default_enable_thinking=self.enable_thinking,
                stats_sink=_sink,
            )
            return self._wrap_telemetry_stream(stream_it, p_toks), p_toks, max_new
        msgs = oai_req.get("messages") or []
        prompt_toks = max(1, sum(len(flatten_message_content(m.get("content")).split()) for m in msgs if isinstance(m, dict)))
        last_user = ""
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "user":
                last_user = flatten_message_content(m.get("content"))
                break
        reply = f"[invram-run:{self.model_name}] Ready (g8d_verified={bool(self.g8d_meta)}). Prompt received: {last_user[:120]}"
        chunks = [w + " " for w in reply.split()]
        return self._wrap_telemetry_stream(chunks, prompt_toks), prompt_toks, len(chunks)


def make_invram_run_server(
    host: str,
    port: int,
    state: LocalInferenceState,
) -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP server exposing OpenAI `/v1/chat/completions` & Anthropic `/v1/messages`."""
    (
        anthropic_to_openai_request,
        openai_to_anthropic_response,
        proxy_anthropic_messages,
        stream_text_as_anthropic_sse,
    ) = _load_anthropic_shim()

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, code: int, body: str) -> None:
            raw = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self' data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "img-src 'self' data: blob:; media-src 'self' data: blob:; connect-src 'self'; "
                "font-src 'self'; object-src 'none'; frame-ancestors 'none'",
            )
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            req_path = self.path.split("?", 1)[0]
            if req_path in ("/", "/index.html"):
                self._send_html(
                    200,
                    render_dashboard_html(
                        model_name=state.model_name,
                        version=INVRAM_RUN_VERSION,
                    ),
                )
            elif req_path == "/v1/invram/stats":
                self._send_json(200, state.get_live_stats())
            elif req_path in ("/health", "/healthz"):
                rt = state._native_runtime
                vis_obj = getattr(rt, "vision", None) if rt is not None else None
                vis_st = (
                    vis_obj.status()
                    if (vis_obj is not None and hasattr(vis_obj, "status"))
                    else {
                        "available": bool(state.pack_info.get("has_vision")),
                        "loaded": False,
                        "vision_vram_mb": 0.0,
                    }
                )
                rt_les = getattr(rt, "last_loop_escape_stats", None) if rt is not None else None
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": "invram-run",
                        "pack_format": state.pack_format,
                        "publisher": state.g8d_meta.get("publisher") or "InVRAM Labs",
                        "model": state.model_name,
                        "gear": state.gear,
                        "ram_budget": state.ram_budget,
                        "max_seq_len": state.max_seq_len,
                        "kv_cache_dtype": state.kv_cache_dtype,
                        "prefill_keep_ratio": state.prefill_keep_ratio,
                        "presence_penalty": state.presence_penalty,
                        "repetition_penalty": state.repetition_penalty,
                        "enable_thinking": state.enable_thinking,
                        "loop_escape": True,
                        "loop_escape_mode": state.loop_escape_mode,
                        "loop_cliff_tokens": state.loop_cliff_tokens,
                        "last_loop_escape": (
                            dict(rt_les) if isinstance(rt_les, dict) else dict(state.last_loop_escape_stats)
                        ),
                        "tablefree": state.tablefree,
                        "v11_mixed_experts": (
                            bool(getattr(rt, "is_v11_mixed_experts", False))
                            if rt is not None
                            else bool(state.pack_info.get("has_mixed_experts"))
                        ),
                        "park_mode": state.park_mode,
                        "parked": bool(getattr(rt, "is_parked", False)) if rt is not None else False,
                        "vision_available": bool(vis_st.get("available")),
                        "vision_vram_mb": float(vis_st.get("vision_vram_mb", 0.0)),
                        "g8d_loaded": bool(state.g8d_meta),
                        "runtime_stats": rt.get_stats() if (rt is not None and hasattr(rt, "get_stats")) else None,
                        "pack_dir": str(state.pack_dir) if state.pack_dir else None,
                        "g8d_file": str(state.g8d_path) if state.g8d_path else None,
                        "engram_tier": state.engram_tier,
                        "engram_size": state.engram_size,
                        "engram_storage": state.engram_storage,
                        "engram_device": state.engram_device,
                        "engram_tiers_available": list(state.pack_info.get("engram_tiers") or []),
                        "engram_sizes_available": list(state.pack_info.get("engram_sizes") or []),
                        "has_engram_int4": bool(state.pack_info.get("has_engram_int4")),
                        "has_config": bool(state.pack_info.get("has_config")),
                        "has_tokenizer": bool(state.pack_info.get("has_tokenizer")),
                        "native_runtime_loaded": rt is not None,
                        "prefix_ring_sessions": len(state.prefix_ring),
                    },
                )
            elif req_path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": state.model_name, "object": "model", "owned_by": "invram-labs"}],
                    },
                )
            else:
                self._send_json(404, {"error": f"Not found: {req_path}"})

        def do_POST(self) -> None:
            try:
                req = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            if self.path == "/v1/chat/completions":
                if "presence_penalty" not in req and state.presence_penalty != 0.0:
                    req["presence_penalty"] = state.presence_penalty
                if "repetition_penalty" not in req and state.repetition_penalty != 1.0:
                    req["repetition_penalty"] = state.repetition_penalty
                msgs = req.get("messages") or []
                stops = _extract_stop_sequences(req)
                # Plain-text `<tool_call>` guard: only extract `tool_calls` when `tools` was supplied and `tool_choice != "none"`!
                allow_tools = bool(req.get("tools")) and req.get("tool_choice") != "none"
                _, matched = state.match_and_register_prefix(msgs)
                model_id = str(req.get("model") or state.model_name)
                with state._runtime_lock:
                    try:
                        chunks, p_toks, max_new = state.generate_stream(req)
                    except Exception as exc:
                        self._send_json(500, {"error": {"type": type(exc).__name__, "message": str(exc)}})
                        return
                    explicit_max = req.get("max_tokens") if req.get("max_tokens") is not None else req.get("max_completion_tokens")
                    req_max_toks = int(explicit_max) if explicit_max is not None else 0

                    def _resolve_finish_reason(emitted_count: int) -> str:
                        rt_fr = (
                            getattr(state._native_runtime, "_last_finish_reason", None)
                            if state._native_runtime is not None
                            else None
                        )
                        if rt_fr in ("length", "stop"):
                            return str(rt_fr)
                        if req_max_toks > 0 and emitted_count >= req_max_toks:
                            return "length"
                        return "stop"

                    init_parser_state = (
                        "THINK"
                        if (
                            state._native_runtime is not None
                            and bool(getattr(state._native_runtime, "_last_prompt_prefilled_think", False))
                        )
                        else "TEXT"
                    )
                    prefix_hdr = (
                        getattr(state._native_runtime, "last_prefix_hit_tokens", matched)
                        if state._native_runtime is not None
                        else matched
                    )
                    with state._stats_lock:
                        state._last_prefix_hit_tokens = int(prefix_hdr or 0)
                    if req.get("stream"):
                        stream_opts = req.get("stream_options")
                        inc_usage = True if not isinstance(stream_opts, dict) else bool(stream_opts.get("include_usage", True))
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("X-InVRAM-Prefix-Matched", str(prefix_hdr))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        try:
                            for ev in _stream_text_as_openai_sse(
                                chunks,
                                model=model_id,
                                stop_sequences=stops,
                                parse_tools=allow_tools,
                                prompt_tokens=p_toks,
                                include_usage=inc_usage,
                                finish_reason_fn=_resolve_finish_reason,
                                initial_state=init_parser_state,
                            ):
                                self.wfile.write(ev)
                                self.wfile.flush()
                        except Exception as exc:
                            try:
                                err_ev = f"data: {json.dumps({'error': {'type': type(exc).__name__, 'message': str(exc)}})}\n\n"
                                self.wfile.write(err_ev.encode("utf-8"))
                                self.wfile.flush()
                            except Exception:
                                pass
                        finally:
                            if hasattr(chunks, "close"):
                                try:
                                    chunks.close()  # type: ignore[attr-defined]
                                except Exception:
                                    pass
                        self.close_connection = True
                        return
                    try:
                        parsed, c_toks, stopped_oai, _ = parse_assistant_stream(
                            chunks,
                            stop_sequences=stops,
                            id_prefix="call_",
                            parse_tools=allow_tools,
                            initial_state=init_parser_state,
                        )
                    except Exception as exc:
                        self._send_json(500, {"error": {"type": type(exc).__name__, "message": str(exc)}})
                        return
                    finally:
                        if hasattr(chunks, "close"):
                            try:
                                chunks.close()  # type: ignore[attr-defined]
                            except Exception:
                                pass
                hit_len = (not stopped_oai) and (_resolve_finish_reason(c_toks) == "length")
                oai_msg, finish_reason = _build_openai_assistant_message(parsed, hit_length=hit_len)
                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": oai_msg,
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": p_toks,
                            "completion_tokens": c_toks,
                            "total_tokens": p_toks + c_toks,
                            "prefix_cached_bytes": matched,
                        },
                    },
                )
                return

            if self.path == "/v1/messages/count_tokens":
                oai_req = anthropic_to_openai_request(req, default_model=state.model_name)
                msgs = oai_req.get("messages") or []
                if state._native_runtime is not None and getattr(state._native_runtime, "tok", None) is not None:
                    from invram_run.tool_parser import encode_qwen_chat_prompt_ids, resolve_enable_thinking

                    p_ids, _ = encode_qwen_chat_prompt_ids(
                        msgs,
                        tools=oai_req.get("tools"),
                        tool_choice=oai_req.get("tool_choice"),
                        tokenizer=state._native_runtime.tok,
                        enable_thinking=resolve_enable_thinking(req, default=state.enable_thinking),
                    )
                    n_toks = max(1, len(p_ids))
                else:
                    n_toks = max(1, len(_simple_prompt_tokens(msgs)) // 4)
                self._send_json(200, {"input_tokens": n_toks})
                return

            if self.path == "/v1/messages":
                if state.upstream_url:
                    try:
                        status, ctype, body_or_iter = proxy_anthropic_messages(
                            req, upstream_base_url=state.upstream_url, default_model=state.model_name
                        )
                    except Exception as exc:
                        self._send_json(500, {"type": "error", "error": {"type": type(exc).__name__, "message": str(exc)}})
                        return
                    self.send_response(status)
                    self.send_header("Content-Type", ctype)
                    if isinstance(body_or_iter, (bytes, bytearray)):
                        self.send_header("Content-Length", str(len(body_or_iter)))
                        self.end_headers()
                        self.wfile.write(body_or_iter)
                    else:
                        self.send_header("Connection", "close")
                        self.end_headers()
                        for chunk in body_or_iter:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        self.close_connection = True
                    return

                oai_req = anthropic_to_openai_request(req, default_model=state.model_name)
                if "presence_penalty" in req and "presence_penalty" not in oai_req:
                    oai_req["presence_penalty"] = req["presence_penalty"]
                elif "presence_penalty" not in oai_req and state.presence_penalty != 0.0:
                    oai_req["presence_penalty"] = state.presence_penalty
                if "repetition_penalty" in req and "repetition_penalty" not in oai_req:
                    oai_req["repetition_penalty"] = req["repetition_penalty"]
                elif "repetition_penalty" not in oai_req and state.repetition_penalty != 1.0:
                    oai_req["repetition_penalty"] = state.repetition_penalty
                for _tk in (
                    "thinking",
                    "reasoning_effort",
                    "enable_thinking",
                    "min_p",
                    "chat_template_kwargs",
                    "loop_escape",
                    "loop_cliff_tokens",
                ):
                    if _tk in req and _tk not in oai_req:
                        oai_req[_tk] = req[_tk]
                stops = _extract_stop_sequences(oai_req)
                allow_tools = bool(oai_req.get("tools")) and oai_req.get("tool_choice") != "none"
                _, matched = state.match_and_register_prefix(oai_req.get("messages") or [])
                model_id = str(oai_req.get("model") or state.model_name)
                with state._runtime_lock:
                    try:
                        chunks, p_toks, _ = state.generate_stream(oai_req)
                    except Exception as exc:
                        self._send_json(500, {"type": "error", "error": {"type": type(exc).__name__, "message": str(exc)}})
                        return
                    exp_max_a = int(oai_req.get("max_tokens") or 0)

                    def _resolve_finish_reason_a(emitted_count: int) -> str:
                        rt_fr_a = (
                            getattr(state._native_runtime, "_last_finish_reason", None)
                            if state._native_runtime is not None
                            else None
                        )
                        if rt_fr_a in ("length", "stop"):
                            return str(rt_fr_a)
                        if exp_max_a > 0 and emitted_count >= exp_max_a:
                            return "length"
                        return "stop"

                    init_parser_state_a = (
                        "THINK"
                        if (
                            state._native_runtime is not None
                            and bool(getattr(state._native_runtime, "_last_prompt_prefilled_think", False))
                        )
                        else "TEXT"
                    )
                    prefix_hdr = (
                        getattr(state._native_runtime, "last_prefix_hit_tokens", matched)
                        if state._native_runtime is not None
                        else matched
                    )
                    with state._stats_lock:
                        state._last_prefix_hit_tokens = int(prefix_hdr or 0)
                    if req.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("X-InVRAM-Prefix-Matched", str(prefix_hdr))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        try:
                            for ev in stream_anthropic_sse(
                                chunks,
                                model=model_id,
                                input_tokens=p_toks,
                                cache_read_input_tokens=prefix_hdr if state._native_runtime is not None else 0,
                                stop_sequences=stops,
                                parse_tools=allow_tools,
                                max_tokens=exp_max_a or None,
                                finish_reason_fn=_resolve_finish_reason_a,
                                initial_state=init_parser_state_a,
                            ):
                                self.wfile.write(ev)
                                self.wfile.flush()
                        except Exception as exc:
                            try:
                                err_ev = f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'type': type(exc).__name__, 'message': str(exc)}})}\n\n"
                                self.wfile.write(err_ev.encode("utf-8"))
                                self.wfile.flush()
                            except Exception:
                                pass
                        finally:
                            if hasattr(chunks, "close"):
                                try:
                                    chunks.close()  # type: ignore[attr-defined]
                                except Exception:
                                    pass
                        self.close_connection = True
                        return

                    try:
                        parsed, c_toks, stopped_a, stop_seq_a = parse_assistant_stream(
                            chunks,
                            stop_sequences=stops,
                            id_prefix="toolu_",
                            parse_tools=allow_tools,
                            initial_state=init_parser_state_a,
                        )
                    except Exception as exc:
                        self._send_json(500, {"type": "error", "error": {"type": type(exc).__name__, "message": str(exc)}})
                        return
                    finally:
                        if hasattr(chunks, "close"):
                            try:
                                chunks.close()  # type: ignore[attr-defined]
                            except Exception:
                                pass
                hit_len_a = (not stopped_a) and (_resolve_finish_reason_a(c_toks) == "length")
                oai_msg, finish_reason = _build_openai_assistant_message(parsed, hit_length=hit_len_a)
                oai_resp = {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                    "model": model_id,
                    "choices": [{"index": 0, "message": oai_msg, "finish_reason": finish_reason}],
                    "usage": {"prompt_tokens": p_toks, "completion_tokens": c_toks},
                }
                anth_resp = openai_to_anthropic_response(oai_resp, requested_model=model_id)
                if stopped_a and not parsed["tool_calls"]:
                    anth_resp["stop_reason"] = "stop_sequence"
                    anth_resp["stop_sequence"] = stop_seq_a
                self._send_json(200, anth_resp)
                return

            if self.path == "/v1/invram/park":
                try:
                    self._send_json(200, state.park_to_ram())
                except Exception as exc:
                    self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
                return

            if self.path == "/v1/invram/wake":
                try:
                    self._send_json(200, state.wake_from_ram())
                except Exception as exc:
                    self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
                return

            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

    return ThreadingHTTPServer((host, int(port)), _Handler)
