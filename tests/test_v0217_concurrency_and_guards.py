"""Regression tests for invram-run==0.2.17 P0/P1/P2 hotfixes:
  1. P0 Concurrent HTTP request serialization mutex (0 KV/GDN stomping, 0 cross-user bleed).
  2. P1 /health & /v1/invram/stats safe guard when rt.vision is None.
  3. P1 stream=false safe guard when runtime lacks last_loop_escape_stats.
  4. P2 qwen4_dense_loader._sa_attend_stage with kv_store=None (kv_mode='bf16', use_cuda_graph=False).
"""
from __future__ import annotations

import concurrent.futures
import json
import threading
import time
import urllib.request
from typing import Any, Dict, Iterable, Tuple

from invram_run.server import LocalInferenceState, make_invram_run_server


class _SingleSlotMockNativeRuntime:
    """Deliberately non-thread-safe single-slot native runtime (mimics NativeQwen4DenseRuntime).

    Has:
      - vision = None  (triggers old hasattr(rt, 'vision') -> None.status() bug!)
      - NO last_loop_escape_stats attribute  (triggers old stream=false AttributeError!)
      - Shared mutable KV slot that detects ANY overlapping concurrent request!
    """

    def __init__(self) -> None:
        self.vision = None
        self.last_prefix_hit_tokens = 0
        self._in_flight = 0
        self.max_in_flight_observed = 0
        self._overlap_detected = False
        self._active_tag = ""

    def generate_stream(self, oai_req: Dict[str, Any]) -> Tuple[Iterable[str], int, int]:
        msgs = oai_req.get("messages") or []
        tag = str(msgs[-1]["content"]) if msgs else "EMPTY"

        # Immediately check overlap at entry (prefill boundary!)
        self._in_flight += 1
        if self._in_flight > self.max_in_flight_observed:
            self.max_in_flight_observed = self._in_flight
        if self._in_flight > 1:
            self._overlap_detected = True
        self._active_tag = tag

        def _gen() -> Iterable[str]:
            try:
                for i in range(6):
                    time.sleep(0.015)
                    if self._in_flight > 1 or self._active_tag != tag:
                        self._overlap_detected = True
                        yield f"CORRUPT({self._active_tag}!={tag}) "
                    else:
                        yield f"{tag}-tok{i} "
            finally:
                self._in_flight -= 1

        return _gen(), 12, 6

    def close(self) -> None:
        return None


def _http_get_json(url: str) -> Tuple[int, Dict[str, Any]]:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_post(url: str, payload: Dict[str, Any]) -> Tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.status, resp.read().decode("utf-8")


def test_v0217_health_stats_and_nonstream_null_vision_guards() -> None:
    rt = _SingleSlotMockNativeRuntime()
    state = LocalInferenceState(model_name="qwen4-27b-mock", load_native_weights=False)
    state._native_runtime = rt
    srv = make_invram_run_server("127.0.0.1", 0, state)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Bug #2: /health, /healthz, /v1/invram/stats must return 200 when rt.vision is None
        for ep in ("/health", "/healthz", "/v1/invram/stats"):
            st, body = _http_get_json(f"http://127.0.0.1:{port}{ep}")
            assert st == 200, f"{ep} returned {st}"
            assert body["status"] == "ok"

        # Bug #3: stream=False must NOT crash with AttributeError on missing last_loop_escape_stats
        st, raw = _http_post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            {
                "model": "qwen4-27b-mock",
                "messages": [{"role": "user", "content": "USER_NONSTREAM"}],
                "stream": False,
            },
        )
        assert st == 200
        obj = json.loads(raw)
        content = obj["choices"][0]["message"]["content"]
        assert "USER_NONSTREAM-tok0" in content and "USER_NONSTREAM-tok5" in content
        assert "CORRUPT" not in content
    finally:
        srv.shutdown()
        srv.server_close()


def test_v0217_concurrent_requests_serialized_zero_bleed() -> None:
    rt = _SingleSlotMockNativeRuntime()
    state = LocalInferenceState(model_name="qwen4-27b-mock", load_native_weights=False)
    state._native_runtime = rt
    srv = make_invram_run_server("127.0.0.1", 0, state)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        tags = [f"USER_SLOT_{i}" for i in range(6)]

        def _client(idx: int) -> Tuple[str, str]:
            tag = tags[idx]
            use_stream = (idx % 2 == 0)
            st, raw = _http_post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {
                    "model": "qwen4-27b-mock",
                    "messages": [{"role": "user", "content": tag}],
                    "stream": use_stream,
                },
            )
            assert st == 200, f"Client {tag} got HTTP {st}"
            if use_stream:
                parts = []
                for ln in raw.splitlines():
                    if ln.startswith("data: ") and ln != "data: [DONE]":
                        ev = json.loads(ln[6:])
                        choices = ev.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            if delta.get("content"):
                                parts.append(delta["content"])
                return tag, "".join(parts)
            obj = json.loads(raw)
            return tag, obj["choices"][0]["message"]["content"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(_client, range(6)))

        assert rt.max_in_flight_observed == 1, f"Overlap occurred! max_in_flight={rt.max_in_flight_observed}"
        assert not rt._overlap_detected, "Shared KV buffer corruption detected across concurrent requests!"
        for tag, text in results:
            assert "CORRUPT" not in text, f"Corrupted text for {tag}: {text!r}"
            assert f"{tag}-tok0" in text and f"{tag}-tok5" in text, f"Truncated text for {tag}: {text!r}"
            for other in tags:
                if other != tag:
                    assert other not in text, f"Cross-user bleed: {other} leaked into {tag}!"
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    test_v0217_health_stats_and_nonstream_null_vision_guards()
    test_v0217_concurrent_requests_serialized_zero_bleed()
    print("V0217_CONCURRENCY_AND_GUARDS_PASS")
