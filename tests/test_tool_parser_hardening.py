#!/usr/bin/env python3
# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""Unit & HTTP regression tests for GH Issue #4, GH PR #3, and tool_parser/server hardening."""
from __future__ import annotations

import json
import pathlib
import sys
import threading
import urllib.request
from typing import Any, Dict, Iterable, List, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from invram_run.tool_parser import (
    IncrementalToolThinkParser,
    parse_assistant_output,
    parse_assistant_stream,
    parse_single_tool_call_body,
    stream_anthropic_sse,
    stream_openai_sse,
)


OPEN_CALL = '<tool_call>\n{"name": "lookup_weather", "arguments": {"city": "Tokyo"}}\n'
CLOSED_CALL = OPEN_CALL + "</tool_call>"


def _parse_anthropic_sse(raw: str) -> List[Tuple[str, Dict[str, Any]]]:
    frames: List[Tuple[str, Dict[str, Any]]] = []
    cur_ev = ""
    for line in raw.splitlines():
        if line.startswith("event:"):
            cur_ev = line[6:].strip()
        elif line.startswith("data:"):
            frames.append((cur_ev, json.loads(line[5:].strip())))
    return frames


def _post_raw(url: str, payload: Dict[str, Any]) -> Tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, resp.read().decode("utf-8")


# --- GH PR #3 tests (adapted from kenwaytis's PR #3 for HEAD `.strip("\r\n")` semantics) ---


def test_pending_tool_call_flushes_at_eof_when_buf_empty() -> None:
    parser = IncrementalToolThinkParser()
    assert parser.feed(OPEN_CALL) == []
    assert parser._buf == ""
    events = parser.finish()
    assert len(events) == 1
    assert events[0][0] == "tool_call"
    assert events[0][1]["name"] == "lookup_weather"
    assert events[0][1]["arguments"] == {"city": "Tokyo"}


def test_parse_assistant_output_flushes_pending_tool_call() -> None:
    res = parse_assistant_output(OPEN_CALL)
    assert res["text"] == ""
    assert len(res["tool_calls"]) == 1
    assert res["tool_calls"][0]["name"] == "lookup_weather"
    assert res["tool_calls"][0]["arguments"] == {"city": "Tokyo"}


def test_explicit_stop_does_not_flush_pending_call() -> None:
    # Multi-chunk stop after pending unclosed tool call
    parser = IncrementalToolThinkParser(stop_sequences=["STOP"])
    assert parser.feed(OPEN_CALL) == []
    assert parser.feed("STOP") == []
    assert parser.stopped is True
    assert parser.stop_sequence == "STOP"
    assert parser.finish() == []

    # Single-chunk stop after pending unclosed tool call
    parser2 = IncrementalToolThinkParser(stop_sequences=["STOP"])
    assert parser2.feed(OPEN_CALL + "STOP") == []
    assert parser2.stopped is True
    assert parser2.finish() == []

    # Mistral tool call interrupted by explicit stop must also not flush
    parser3 = IncrementalToolThinkParser(stop_sequences=["STOP"])
    assert parser3.feed('[TOOL_CALLS]lookup_weather[ARGS]{"city":"Tokyo"}') == []
    assert parser3.feed("STOP") == []
    assert parser3.stopped is True
    assert parser3.finish() == []


def test_closed_then_pending_call_preserves_text_and_thinking() -> None:
    res = parse_assistant_output(
        "<think>plan</think>Checking " + CLOSED_CALL + OPEN_CALL.replace("Tokyo", "Paris")
    )
    assert res["thinking"] == "plan"
    # Preserves trailing space per `.strip("\r\n")` unified-diff protection (commit 6df2da7)
    assert res["text"] == "Checking "
    assert [tc["arguments"]["city"] for tc in res["tool_calls"]] == ["Tokyo", "Paris"]


# --- GH Issue #4 tests (malformed `<tool_call>` closing tag missing `/`) ---


def test_gh4_malformed_open_tag_as_close_json_non_stream_and_char_stream() -> None:
    raw = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n<tool_call>'
    res = parse_assistant_output(raw)
    assert res["text"] == ""
    assert len(res["tool_calls"]) == 1
    assert res["tool_calls"][0]["name"] == "get_weather"
    assert res["tool_calls"][0]["arguments"] == {"city": "Tokyo"}

    # Char-by-char streaming path (tests `_OPEN_TOOL` suffix holdback)
    parser = IncrementalToolThinkParser()
    evs: List[Tuple[str, Any]] = []
    for ch in raw:
        evs.extend(parser.feed(ch))
    evs.extend(parser.finish())
    tcs = [v for k, v in evs if k == "tool_call"]
    txt = "".join(v for k, v in evs if k == "text_delta")
    assert len(tcs) == 1 and tcs[0]["arguments"] == {"city": "Tokyo"}
    assert txt == ""


def test_gh4_malformed_close_qwen_xml_and_streaming() -> None:
    raw = (
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n<tool_call>\n"
        "Done."
    )
    parser = IncrementalToolThinkParser()
    evs: List[Tuple[str, Any]] = []
    for ch in raw:
        evs.extend(parser.feed(ch))
    evs.extend(parser.finish())
    tcs = [v for k, v in evs if k == "tool_call"]
    txt = "".join(v for k, v in evs if k == "text_delta").strip()
    assert len(tcs) == 1 and tcs[0]["name"] == "get_weather" and tcs[0]["arguments"] == {"city": "Tokyo"}
    assert txt == "Done."


def test_gh4_chained_calls_and_trailing_text_and_doubled_open() -> None:
    # Two chained calls both closed by malformed `<tool_call>`
    raw_chained = (
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n<tool_call>\n'
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n<tool_call>'
    )
    res_c = parse_assistant_output(raw_chained)
    assert res_c["text"] == ""
    assert [tc["arguments"]["city"] for tc in res_c["tool_calls"]] == ["Tokyo", "Paris"]

    # Malformed close followed by visible text
    raw_trail = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n<tool_call>\nChecking now.'
    res_t = parse_assistant_output(raw_trail)
    assert len(res_t["tool_calls"]) == 1
    assert res_t["text"] == "Checking now."

    # Redundant doubled `<tool_call><tool_call>` at start
    raw_dup = '<tool_call><tool_call>\n{"name": "get_weather", "arguments": {"city": "Rome"}}\n</tool_call>'
    res_d = parse_assistant_output(raw_dup)
    assert res_d["text"] == ""
    assert len(res_d["tool_calls"]) == 1 and res_d["tool_calls"][0]["arguments"] == {"city": "Rome"}


def test_gh4_literal_tool_call_inside_json_and_xml_args_not_split() -> None:
    raw_json = '<tool_call>\n{"name": "Edit", "arguments": {"new_str": "tag = <tool_call>"}}\n</tool_call>'
    for step in (len(raw_json), 1, 5):
        parser = IncrementalToolThinkParser()
        evs: List[Tuple[str, Any]] = []
        for i in range(0, len(raw_json), step):
            evs.extend(parser.feed(raw_json[i : i + step]))
        evs.extend(parser.finish())
        tcs = [v for k, v in evs if k == "tool_call"]
        assert len(tcs) == 1
        assert tcs[0]["arguments"] == {"new_str": "tag = <tool_call>"}

    raw_xml = (
        "<tool_call>\n<function=Edit>\n"
        "<parameter=file_path>\na.py\n</parameter>\n"
        "<parameter=new_str>\ntag = <tool_call>\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    res_xml = parse_assistant_output(raw_xml)
    assert len(res_xml["tool_calls"]) == 1
    assert res_xml["tool_calls"][0]["arguments"] == {"file_path": "a.py", "new_str": "tag = <tool_call>"}


def test_gh4_raw_decode_trailing_tag_fragment_and_truncated_json_rejection() -> None:
    # Trailing partial closing tag or extra `<tool_call>` does not break valid JSON
    p_ok = parse_single_tool_call_body('{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call')
    assert p_ok is not None and p_ok["arguments"] == {"city": "Tokyo"}

    # Truncated JSON still returns None (degrades safely to text)
    assert parse_single_tool_call_body('{"name": "get_weather", "arguments":') is None


# --- Ancillary #2: Stop sequences split across chunks inside TOOL / MISTRAL_TOOL ---


def test_stop_sequence_split_across_chunks_inside_tool_states() -> None:
    # TOOL state: stop sequence `STOP_END` split across chunks
    p_tool = IncrementalToolThinkParser(stop_sequences=["STOP_END"])
    evs = []
    for ch in OPEN_CALL + "STOP_END" + "trailing":
        evs.extend(p_tool.feed(ch))
    evs.extend(p_tool.finish())
    assert p_tool.stopped is True
    assert p_tool.stop_sequence == "STOP_END"
    assert evs == []

    # MISTRAL_TOOL state: stop sequence `STOP_END` split across chunks
    p_mistral = IncrementalToolThinkParser(stop_sequences=["STOP_END"])
    evs_m = []
    for ch in '[TOOL_CALLS]lookup[ARGS]{"a":1}STOP_ENDtrailing':
        evs_m.extend(p_mistral.feed(ch))
    evs_m.extend(p_mistral.finish())
    assert p_mistral.stopped is True
    assert p_mistral.stop_sequence == "STOP_END"
    assert evs_m == []


# --- Ancillary #3: stream_anthropic_sse stop_reason (max_tokens / stop_sequence / tool_use / end_turn) ---


def test_stream_anthropic_sse_stop_reasons() -> None:
    # 1. max_tokens via finish_reason_fn
    raw_len = b"".join(
        stream_anthropic_sse(
            ["hello", " world"],
            model="test-model",
            max_tokens=2,
            finish_reason_fn=lambda n: "length" if n >= 2 else "stop",
        )
    ).decode("utf-8")
    md_len = [d for ev, d in _parse_anthropic_sse(raw_len) if ev == "message_delta"][-1]
    assert md_len["delta"]["stop_reason"] == "max_tokens"
    assert md_len["delta"]["stop_sequence"] is None

    # 2. stop_sequence with exact matched stop string
    raw_stop = b"".join(
        stream_anthropic_sse(
            ["hello ", "STOP", "_HERE", " ignored"],
            model="test-model",
            stop_sequences=["STOP_HERE"],
            max_tokens=10,
        )
    ).decode("utf-8")
    md_stop = [d for ev, d in _parse_anthropic_sse(raw_stop) if ev == "message_delta"][-1]
    assert md_stop["delta"]["stop_reason"] == "stop_sequence"
    assert md_stop["delta"]["stop_sequence"] == "STOP_HERE"

    # 3. tool_use
    raw_tool = b"".join(
        stream_anthropic_sse([CLOSED_CALL], model="test-model", parse_tools=True)
    ).decode("utf-8")
    md_tool = [d for ev, d in _parse_anthropic_sse(raw_tool) if ev == "message_delta"][-1]
    assert md_tool["delta"]["stop_reason"] == "tool_use"
    assert md_tool["delta"]["stop_sequence"] is None

    # 4. end_turn
    raw_end = b"".join(stream_anthropic_sse(["done"], model="test-model", max_tokens=10)).decode("utf-8")
    md_end = [d for ev, d in _parse_anthropic_sse(raw_end) if ev == "message_delta"][-1]
    assert md_end["delta"]["stop_reason"] == "end_turn"
    assert md_end["delta"]["stop_sequence"] is None


# --- Ancillary #4: Early-exit on stop_sequences in parse_assistant_stream & HTTP endpoints ---


def test_parse_assistant_stream_early_exits_on_stop_sequence() -> None:
    yielded = 0

    def _gen() -> Iterable[str]:
        nonlocal yielded
        for tok in ["Hello ", "world", " STOP", " NEVER1", " NEVER2", " NEVER3"]:
            yielded += 1
            yield tok

    parsed, c_toks, stopped, stop_seq = parse_assistant_stream(_gen(), stop_sequences=["STOP"])
    assert stopped is True
    assert stop_seq == "STOP"
    assert parsed["text"] == "Hello world"
    assert yielded == 3
    assert c_toks == 3


def test_http_endpoints_early_exit_and_anthropic_stop_reasons() -> None:
    try:
        from invram_run.server import LocalInferenceState, make_invram_run_server
    except ImportError:
        return  # `_engine` not installed in pure-source environment

    yielded_counts: List[int] = []

    def _gen_fn(req: Dict[str, Any]) -> Tuple[Iterable[str], int, int]:
        mode = str(req.get("model") or "")

        def _iter() -> Iterable[str]:
            n = 0
            if mode == "stop-mode":
                toks = ["Hello ", "there", " HALT", " extra1", " extra2", " extra3"]
            else:
                toks = ["tok1 ", "tok2"]
            for t in toks:
                n += 1
                yielded_counts[-1] = n
                yield t

        yielded_counts.append(0)
        return _iter(), 10, int(req.get("max_tokens") or 16)

    state = LocalInferenceState(model_name="test-local", generate_fn=_gen_fn)
    srv = make_invram_run_server("127.0.0.1", 0, state)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"

        # 1. Non-streaming OpenAI early-exit on stop sequence
        st, body = _post_raw(
            f"{base}/v1/chat/completions",
            {
                "model": "stop-mode",
                "messages": [{"role": "user", "content": "hi"}],
                "stop": ["HALT"],
                "max_tokens": 3,
                "stream": False,
            },
        )
        assert st == 200
        j = json.loads(body)
        assert j["choices"][0]["message"]["content"] == "Hello there"
        assert j["choices"][0]["finish_reason"] == "stop"
        assert yielded_counts[-1] == 3  # stopped early, did NOT drain extra1..extra3!

        # 2. Non-streaming Anthropic early-exit + stop_reason="stop_sequence"
        st, body = _post_raw(
            f"{base}/v1/messages",
            {
                "model": "stop-mode",
                "messages": [{"role": "user", "content": "hi"}],
                "stop_sequences": ["HALT"],
                "max_tokens": 10,
                "stream": False,
            },
        )
        assert st == 200
        ja = json.loads(body)
        assert ja["stop_reason"] == "stop_sequence"
        assert ja["stop_sequence"] == "HALT"
        assert yielded_counts[-1] == 3

        # 3. Streaming Anthropic max_tokens
        st, body = _post_raw(
            f"{base}/v1/messages",
            {
                "model": "len-mode",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2,
                "stream": True,
            },
        )
        assert st == 200
        md = [d for ev, d in _parse_anthropic_sse(body) if ev == "message_delta"][-1]
        assert md["delta"]["stop_reason"] == "max_tokens"
    finally:
        srv.shutdown()
        srv.server_close()


# --- Ancillary #5: Qwen XML fallback when `</function>` dropped its slash ---


def test_xml_fallback_missing_function_closing_slash() -> None:
    # Missing `/` on `<function>` closing tag
    p1 = parse_single_tool_call_body(
        "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<function>"
    )
    assert p1 is not None and p1["name"] == "get_weather" and p1["arguments"] == {"city": "Tokyo"}

    # Missing `</function>` completely at EOF with valid parameter pairs
    p2 = parse_single_tool_call_body(
        "<function=get_weather>\n<parameter=city>\nParis\n</parameter>"
    )
    assert p2 is not None and p2["name"] == "get_weather" and p2["arguments"] == {"city": "Paris"}

    # Zero-arg function with malformed `<function>` close tag
    p3 = parse_single_tool_call_body("<function=list_files>\n<function>")
    assert p3 is not None and p3["name"] == "list_files" and p3["arguments"] == {}

    # Unclosed `<parameter=...>` MUST return None (prevents false split on `<tool_call>` inside XML value)
    assert parse_single_tool_call_body("<function=Edit>\n<parameter=new_str>\ntag = ") is None
    assert (
        parse_single_tool_call_body(
            "<function=Edit>\n<parameter=file>a.py</parameter>\n<parameter=new_str>tag = "
        )
        is None
    )


def main() -> None:
    tests = [
        test_pending_tool_call_flushes_at_eof_when_buf_empty,
        test_parse_assistant_output_flushes_pending_tool_call,
        test_explicit_stop_does_not_flush_pending_call,
        test_closed_then_pending_call_preserves_text_and_thinking,
        test_gh4_malformed_open_tag_as_close_json_non_stream_and_char_stream,
        test_gh4_malformed_close_qwen_xml_and_streaming,
        test_gh4_chained_calls_and_trailing_text_and_doubled_open,
        test_gh4_literal_tool_call_inside_json_and_xml_args_not_split,
        test_gh4_raw_decode_trailing_tag_fragment_and_truncated_json_rejection,
        test_stop_sequence_split_across_chunks_inside_tool_states,
        test_stream_anthropic_sse_stop_reasons,
        test_parse_assistant_stream_early_exits_on_stop_sequence,
        test_http_endpoints_early_exit_and_anthropic_stop_reasons,
        test_xml_fallback_missing_function_closing_slash,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} TOOL-PARSER HARDENING TESTS PASSED.")


if __name__ == "__main__":
    main()
