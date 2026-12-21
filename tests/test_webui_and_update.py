# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""Automated regression tests for offline WebUI, /v1/invram/stats, update CLI, DeepSeek TTY picker, and inspect parity."""
from __future__ import annotations

import argparse
import http.client
import json
import pathlib
import re
import sys
import tempfile
import threading
import types
from typing import Any, Dict, List, Tuple
from unittest import mock

from invram_run import cli as run_cli
from invram_run import doctor as run_doctor_mod
from invram_run import tui as run_tui
from invram_run import webui as run_webui


_LOCAL_PATH_RE = re.compile(
    r"(?:/home/|/Users/|C:\\\\Users\\\\)",
    re.IGNORECASE,
)

_CDN_RE = re.compile(
    r"<script[^>]+src=|<link[^>]+href=|fonts\.googleapis|cdn\.jsdelivr|"
    r"unpkg\.com|cdnjs\.cloudflare|tailwindcss|bootstrap",
    re.IGNORECASE,
)


def test_webui_html_zero_cdn_and_public_hygiene() -> None:
    html = run_webui.render_dashboard_html(model_name='local-<test>"model', version="0.2.15")
    assert "local-&lt;test&gt;&quot;model" in html
    assert "invram-run v0.2.15" in html
    assert "Patent Pending" in html
    assert "invram.ai" in html
    # Live v0.2.15 telemetry elements & export controls
    for marker in (
        'id="t-prefix-hit"',
        'id="t-kv-mib"',
        'id="t-spec-tau"',
        'id="btn-export-md"',
        'id="btn-export-json"',
        "exportChat('md')",
        "exportChat('json')",
        "prefix_hit_tokens",
        "kv_cache_mib",
        "speculative_avg_tau",
        "X-InVRAM-Prefix-Matched",
    ):
        assert marker in html, f"Missing expected WebUI marker: {marker}"

    assert _CDN_RE.search(html) is None, "Offline WebUI must contain ZERO external CDN/script/link tags"
    assert _LOCAL_PATH_RE.search(html) is None, "Offline WebUI must not embed local host filesystem paths"


def _install_engine_stubs() -> Dict[str, Any]:
    """Install lightweight in-memory `_engine` stubs when running from a source checkout without compiled `.so`."""
    saved: Dict[str, Any] = {}
    if "invram_run._engine.serving.prefix_ring" in sys.modules:
        return saved
    try:
        import invram_run._engine.serving.prefix_ring  # type: ignore  # noqa: F401
        return saved
    except Exception:
        pass

    class _LoopStats:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._data = dict(kwargs)

        def to_dict(self) -> Dict[str, Any]:
            return dict(self._data)

        def as_dict(self) -> Dict[str, Any]:
            return dict(self._data)

    class _PrefixRing:
        def __init__(self, max_entries: int = 64, block_size: int = 16) -> None:
            self._sessions: Dict[str, List[Any]] = {}

        def __len__(self) -> int:
            return len(self._sessions)

        def lookup_longest_prefix(self, toks: List[Any]) -> Tuple[Any, int, Dict[str, Any]]:
            for sid, prev in self._sessions.items():
                if prev == toks:
                    return sid, len(toks), {}
            return None, 0, {}

        def register(self, sid: str, toks: List[Any], meta: Dict[str, Any] | None = None) -> None:
            self._sessions[sid] = list(toks)

    def _wrap_loop(gen_fn, req, **_kw):
        return gen_fn(req)

    def _norm_msgs(msgs):
        return msgs

    pkg_eng = types.ModuleType("invram_run._engine")
    pkg_eng.__path__ = []  # type: ignore[attr-defined]
    pkg_srv = types.ModuleType("invram_run._engine.serving")
    pkg_srv.__path__ = []  # type: ignore[attr-defined]
    mod_loop = types.ModuleType("invram_run._engine.serving.loop_escape")
    mod_loop.LoopEscapeStats = _LoopStats  # type: ignore[attr-defined]
    mod_loop.resolve_loop_escape_mode = lambda mode=None, **kw: (mode or kw.get("default_mode") or ("rollback" if kw.get("enable_thinking", True) else "off"))  # type: ignore[attr-defined]
    mod_loop.wrap_generate_stream_with_loop_escape = _wrap_loop  # type: ignore[attr-defined]

    mod_pref = types.ModuleType("invram_run._engine.serving.prefix_ring")
    mod_pref.PrefixHashRing = _PrefixRing  # type: ignore[attr-defined]
    mod_pref.normalize_messages_strip_think = _norm_msgs  # type: ignore[attr-defined]

    mod_cpro = types.ModuleType("invram_run._engine.serving.cpro_loader")
    mod_cpro.NativeDenseCproRuntime = object  # type: ignore[attr-defined]
    mod_cpro.is_cpro_pack_path = lambda _p: False  # type: ignore[attr-defined]
    mod_cpro.resolve_cpro_manifest = lambda _p: (pathlib.Path("."), {})  # type: ignore[attr-defined]

    mod_ds = types.ModuleType("invram_run._engine.serving.deepseek_v4_loader")
    mod_ds.MultiShardG8DStreamLoader = object  # type: ignore[attr-defined]
    mod_ds.is_deepseek_v4_pack_path = lambda _p: False  # type: ignore[attr-defined]
    mod_ds.resolve_deepseek_v4_engram_mode = lambda *_a, **_kw: "none"  # type: ignore[attr-defined]
    mod_ds.summarize_deepseek_v4_pack = lambda _p: {}  # type: ignore[attr-defined]

    mod_mg = types.ModuleType("invram_run._engine.serving.muse_glimmer_loader")
    mod_mg.NativeMuseGlimmerRuntime = object  # type: ignore[attr-defined]
    mod_mg.is_muse_glimmer_pack_path = lambda _p: False  # type: ignore[attr-defined]
    mod_mg.summarize_muse_glimmer_pack = lambda _p: {}  # type: ignore[attr-defined]

    mod_qd = types.ModuleType("invram_run._engine.serving.qwen4_dense_loader")
    mod_qd.NativeQwen4DenseRuntime = object  # type: ignore[attr-defined]
    mod_qd.is_qwen4_dense_g8d = lambda _p: False  # type: ignore[attr-defined]
    mod_qd.summarize_qwen4_dense_pack = lambda _p: {}  # type: ignore[attr-defined]

    mod_q4 = types.ModuleType("invram_run._engine.serving.qwen4_loader")
    mod_q4.NativeQwen4Drop1Runtime = object  # type: ignore[attr-defined]
    mod_q4.resolve_model_pack_paths = lambda _p: {}  # type: ignore[attr-defined]

    mod_anth = types.ModuleType("invram_run._engine.serving.anthropic_shim")
    mod_anth.anthropic_to_openai_request = lambda req: req  # type: ignore[attr-defined]
    mod_anth.openai_to_anthropic_response = lambda resp, **_kw: resp  # type: ignore[attr-defined]
    mod_anth.proxy_anthropic_messages = lambda *_a, **_kw: {}  # type: ignore[attr-defined]
    mod_anth.stream_text_as_anthropic_sse = lambda *_a, **_kw: iter(())  # type: ignore[attr-defined]

    stubs = {
        "invram_run._engine": pkg_eng,
        "invram_run._engine.serving": pkg_srv,
        "invram_run._engine.serving.loop_escape": mod_loop,
        "invram_run._engine.serving.prefix_ring": mod_pref,
        "invram_run._engine.serving.cpro_loader": mod_cpro,
        "invram_run._engine.serving.deepseek_v4_loader": mod_ds,
        "invram_run._engine.serving.muse_glimmer_loader": mod_mg,
        "invram_run._engine.serving.qwen4_dense_loader": mod_qd,
        "invram_run._engine.serving.qwen4_loader": mod_q4,
        "invram_run._engine.serving.anthropic_shim": mod_anth,
    }
    for name, mod in stubs.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod
    return saved


def _restore_engine_stubs(saved: Dict[str, Any]) -> None:
    if not saved:
        return
    for name, prev in saved.items():
        if prev is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prev
    sys.modules.pop("invram_run.server", None)


def test_server_dashboard_csp_and_live_stats_telemetry() -> None:
    saved = _install_engine_stubs()
    try:
        from invram_run.server import LocalInferenceState, make_invram_run_server

        def _fake_gen(_req: Dict[str, Any]):
            return iter(["Hello ", "from ", "InVRAM!"]), 128, 32

        state = LocalInferenceState(model_name="test-local-27b", generate_fn=_fake_gen)
        # First verify graceful fallback when no native runtime is attached
        base_stats = state.get_live_stats()
        assert base_stats["prefix_hit_tokens"] == 0
        assert base_stats["kv_cache_mib"] is None
        assert base_stats["speculative_avg_tau"] is None

        # Attach a lightweight mock native runtime exposing v0.2.15 telemetry
        class _MockVision:
            def status(self) -> Dict[str, Any]:
                return {"available": True, "loaded": False, "vision_vram_mb": 0.0}

        class _MockRuntime:
            is_parked = False
            is_v11_mixed_experts = False
            last_loop_escape_stats: Dict[str, Any] = {}
            last_prefix_hit_tokens = 1024
            last_mtp_stats = {"avg_tau": 4.35}
            vision = _MockVision()

            def get_stats(self) -> Dict[str, Any]:
                return {"kv_cache_mib": 148.25, "avg_tau": 4.35}

            def generate_stream(self, _req: Dict[str, Any]):
                return iter(["OK ", "verified"]), 128, 16

        state._native_runtime = _MockRuntime()

        srv = make_invram_run_server("127.0.0.1", 0, state)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # 1. GET / -> HTTP 200 + strict zero-egress CSP + 0 CDNs
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8")
            csp = resp.getheader("Content-Security-Policy") or ""
            conn.close()
            assert resp.status == 200
            assert "default-src 'self'" in csp
            assert "connect-src 'self'" in csp
            assert "frame-ancestors 'none'" in csp
            assert _CDN_RE.search(body) is None
            assert _LOCAL_PATH_RE.search(body) is None
            assert "Patent Pending" in body

            # 2. Streaming POST /v1/chat/completions -> X-InVRAM-Prefix-Matched header
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            payload = json.dumps(
                {
                    "model": "test-local-27b",
                    "messages": [{"role": "user", "content": "Say OK"}],
                    "stream": True,
                }
            )
            conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            sse = resp.read().decode("utf-8")
            pref_hdr = resp.getheader("X-InVRAM-Prefix-Matched")
            conn.close()
            assert resp.status == 200
            assert pref_hdr == "1024"
            assert "data: [DONE]" in sse

            # 3. GET /v1/invram/stats -> populated telemetry keys
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/v1/invram/stats")
            resp = conn.getresponse()
            stats = json.loads(resp.read().decode("utf-8"))
            conn.close()
            assert resp.status == 200
            assert stats["prefix_hit_tokens"] == 1024
            assert stats["kv_cache_mib"] == 148.25
            assert stats["speculative_avg_tau"] == 4.35
            assert stats["has_vision"] is True
            assert stats["total_requests"] >= 1
            assert stats["total_tokens_generated"] >= 2
            assert stats["last_ttft_ms"] is not None
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        _restore_engine_stubs(saved)


def test_update_command_and_setup_opt_out(capsys=None) -> None:
    # 1. Explicit `update --check --json` returns structured JSON without live network
    args = argparse.Namespace(check=True, yes=False, json=True)
    fake_payload = {
        "ok": True,
        "installed_version": "0.2.15",
        "latest_version": "0.2.17",
        "update_available": True,
        "upgrade_command": "pip install -U invram-run",
        "pypi_url": "https://pypi.org/project/invram-run/",
        "error": None,
    }
    buf: List[str] = []
    with mock.patch("builtins.print", side_effect=lambda s, **_kw: buf.append(str(s))):
        rc = run_cli.run_update_command(args, check_fn=lambda **_kw: fake_payload)
    assert rc == 0
    parsed = json.loads("\n".join(buf))
    assert parsed["update_available"] is True
    assert parsed["latest_version"] == "0.2.17"

    # 2. Non-interactive setup (--yes / --json) NEVER triggers check_pypi_update
    setup_args = argparse.Namespace(
        yes=True,
        engram=None,
        engram_device="cpu",
        client="claude-code",
        repo=None,
        model_dir=None,
        model_name=run_cli.DEFAULT_MODEL_NAME,
        loop_escape="rollback",
        park="ram",
        ram_budget="auto",
        max_seq_len=None,
        host="127.0.0.1",
        port=8088,
        no_download=True,
        launch=False,
        no_launch=True,
        json=True,
    )
    with mock.patch.object(run_cli, "check_pypi_update", side_effect=AssertionError("Should not query PyPI")), \
         mock.patch("builtins.print"):
        rc, _summary = run_cli.run_setup_wizard(
            setup_args,
            doctor_fn=lambda: {"host_ram_gb": 32.0, "vram_gb": 12.0, "gpus": [{"name": "RTX 3060 12GB"}]},
        )
    assert rc == 0


def test_deepseek_tui_select_contract() -> None:
    """Verify DeepSeek interactive Engram choices match `tui.tui_select` List[Dict] + default_value contract."""
    choices = [
        {"value": "ram", "label": "RAM — CPU-pinned host memory (~24.3 GB)", "detail": "Fastest", "badge": "★ FASTEST", "dim": False},
        {"value": "nvme", "label": "NVMe — Direct SSD memory map", "detail": "Low RAM", "badge": "LOW RAM", "dim": False},
        {"value": "none", "label": "None — Zero-Engram fast bypass", "detail": "0 GB", "badge": "0 GB", "dim": False},
    ]
    picked_default = run_tui.tui_select(
        "DeepSeek-V4.1 Engram Mode (0 MiB VRAM):",
        choices,
        default_value="ram",
        input_fn=lambda _p: "",
        non_interactive=False,
        as_json=True,
    )
    assert picked_default == "ram"
    picked_nvme = run_tui.tui_select(
        "DeepSeek-V4.1 Engram Mode (0 MiB VRAM):",
        choices,
        default_value="ram",
        input_fn=lambda _p: "2",
        non_interactive=False,
        as_json=True,
    )
    assert picked_nvme == "nvme"


def test_inspect_config_parity_warnings() -> None:
    """Verify Issue #2 read-only `config.json` vs `.g8d`/Engram/vision parity diagnostics."""
    with tempfile.TemporaryDirectory() as td:
        pack_dir = pathlib.Path(td)

        # Case 1: Issue #2 mismatch — empty ple_layer_ids on a knowledge-enabled pack + layer count mismatch
        (pack_dir / "config.json").write_text(
            json.dumps(
                {
                    "num_hidden_layers": 40,
                    "ple_layer_ids": [],
                    "vision_config": {"hidden_size": 1152},
                }
            ),
            encoding="utf-8",
        )
        warns = run_cli._collect_g8d_config_warnings(
            pack_dir,
            info={
                "has_config": True,
                "has_tokenizer": True,
                "tablefree": False,
                "engram_tiers": ["full"],
                "has_engram_int4": True,
                "has_vision": False,
            },
            meta={"num_hidden_layers": 36},
            specs={"model.layers.2.ple_gate": object()},
        )
        joined = "\n".join(warns)
        assert "empty ple_layer_ids" in joined
        assert "vision_config" in joined
        assert "Layer count mismatch" in joined

        # Case 2: Clean healthy pack produces zero warnings
        (pack_dir / "config.json").write_text(
            json.dumps(
                {
                    "num_hidden_layers": 36,
                    "ple_layer_ids": [2],
                    "number_of_conv_states": 3,
                }
            ),
            encoding="utf-8",
        )
        clean_warns = run_cli._collect_g8d_config_warnings(
            pack_dir,
            info={
                "has_config": True,
                "has_tokenizer": True,
                "tablefree": False,
                "engram_tiers": ["full"],
                "has_engram_int4": True,
                "has_vision": False,
            },
            meta={"num_hidden_layers": 36},
            specs={"model.layers.2.ple_gate": object()},
        )
        assert clean_warns == []


def test_doctor_8gb_guidance_matches_live_zero_engram_pack() -> None:
    """Verify doctor.py 8 GB guidance reflects live Qwen4-35B-A3B-Gauss8D-8GB-1M (0 MB Engram, 1M host-RAM KV)."""
    src = pathlib.Path(run_doctor_mod.__file__).read_text(encoding="utf-8")
    assert "Qwen4-35B-A3B-Gauss8D-8GB-1M" in src
    assert "0 MB Engram" in src
    assert "128K-256K" not in src


def main() -> None:
    test_webui_html_zero_cdn_and_public_hygiene()
    test_server_dashboard_csp_and_live_stats_telemetry()
    test_update_command_and_setup_opt_out()
    test_deepseek_tui_select_contract()
    test_inspect_config_parity_warnings()
    test_doctor_8gb_guidance_matches_live_zero_engram_pack()
    print("ALL 6 WEBUI / TELEMETRY / UPDATE / INSPECT / DOCTOR TESTS PASSED!")


if __name__ == "__main__":
    main()
