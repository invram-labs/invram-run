#!/usr/bin/env python3
# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""Automated Multi-Turn Claude Code (`/v1/messages`) & Cursor/Codex (`/v1/chat/completions`) Tool-Use Test Suite."""
from __future__ import annotations

import json
import pathlib
import sys
import threading
import urllib.request
from typing import Any, Dict, List, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
try:
    import invram_run  # noqa: F401
except ImportError:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

from invram_run.server import LocalInferenceState, make_invram_run_server
from invram_run.tool_parser import (
    format_qwen_chat_prompt,
    parse_assistant_output,
)


def _chunk_str(s: str, step: int = 3) -> List[str]:
    """Slice string into tiny chunks that deliberately split `<think>` and `<tool_call>` tags."""
    return [s[i : i + step] for i in range(0, len(s), step)]


def _parse_anthropic_sse(raw: str) -> List[Tuple[str, Dict[str, Any]]]:
    frames: List[Tuple[str, Dict[str, Any]]] = []
    cur_ev = ""
    for line in raw.splitlines():
        if line.startswith("event:"):
            cur_ev = line[6:].strip()
        elif line.startswith("data:"):
            frames.append((cur_ev, json.loads(line[5:].strip())))
    return frames


def _parse_openai_sse(raw: str) -> Tuple[List[Dict[str, Any]], bool]:
    chunks: List[Dict[str, Any]] = []
    saw_done = False
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        val = line[5:].strip()
        if val == "[DONE]":
            saw_done = True
            break
        chunks.append(json.loads(val))
    return chunks, saw_done


def _post_raw(url: str, payload: Dict[str, Any]) -> Tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, resp.read().decode("utf-8")


def test_prompt_formatting_and_parsers() -> None:
    # 1. Both JSON & Qwen XML `<tool_call>` formats + `<think>` + multiple parallel tool calls
    raw_multi = (
        "<think>Need to read two files.</think>\n"
        '<tool_call>\n{"name": "Read", "arguments": {"file_path": "/repo/a.py", "limit": 20}}\n</tool_call>\n'
        "<tool_call>\n<function=Edit>\n<parameter=file_path>\n/repo/b.py\n</parameter>\n"
        "<parameter=line>\n42\n</parameter>\n<parameter=dry_run>\ntrue\n</parameter>\n</function>\n</tool_call>"
    )
    p = parse_assistant_output(raw_multi, id_prefix="toolu_")
    assert p["thinking"] == "Need to read two files."
    assert p["text"] == ""
    assert len(p["tool_calls"]) == 2
    assert p["tool_calls"][0]["name"] == "Read"
    assert p["tool_calls"][0]["arguments"] == {"file_path": "/repo/a.py", "limit": 20}
    assert p["tool_calls"][1]["name"] == "Edit"
    assert p["tool_calls"][1]["arguments"] == {"file_path": "/repo/b.py", "line": 42, "dry_run": True}

    # 2. Malformed `<tool_call>` degrades safely to visible text (never crashes!)
    p_bad = parse_assistant_output("Before <tool_call>{not valid json</tool_call> after")
    assert p_bad["tool_calls"] == []
    assert "{not valid json" in p_bad["text"]

    # 3. Stop sequence cuts output cleanly without leaking the stop sequence
    p_stop = parse_assistant_output("Hello world STOP_HERE trailing", stop_sequences=["STOP_HERE"])
    assert p_stop["text"] == "Hello world"

    # 4. Qwen ChatML prompt formatting with tools + multi-turn tool_calls + tool_response + list content
    tools = [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
            },
        }
    ]
    msgs = [
        {"role": "system", "content": "You are Claude Code."},
        {"role": "user", "content": [{"type": "text", "text": "Inspect main.py"}]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "toolu_1", "type": "function", "function": {"name": "Read", "arguments": '{"file_path": "/repo/main.py"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "def add(a, b): return a - b"},
        {"role": "user", "content": "Now fix the bug."},
    ]
    prompt = format_qwen_chat_prompt(msgs, tools=tools, tool_choice="required")
    assert "<tools>" in prompt and '"Read"' in prompt
    assert "MUST call at least one" in prompt
    assert "<|im_start|>assistant\nNone" not in prompt
    assert '<tool_call>\n{"name": "Read", "arguments": {"file_path": "/repo/main.py"}}\n</tool_call>' in prompt
    assert "<tool_response>\ndef add(a, b): return a - b\n</tool_response>" in prompt
    assert prompt.endswith("<|im_start|>assistant\n")
    print("[PASS 1/3] Qwen prompt formatting + JSON/XML <tool_call> + <think> + stop_sequences verified!")


def test_claude_code_multiturn_anthropic_roundtrip() -> None:
    seen_oai_reqs: List[Dict[str, Any]] = []
    scripted_outputs = [
        # Turn 1 (streaming): <think> + JSON <tool_call>
        '<think>Inspecting main.py first.</think>\n<tool_call>\n{"name": "Read", "arguments": {"file_path": "/repo/main.py", "limit": 50}}\n</tool_call>',
        # Turn 2 (streaming): Qwen XML <tool_call> after tool_result + trailing reminder
        "<think>Found subtraction bug; patching it.</think>\n<tool_call>\n<function=Edit>\n<parameter=file_path>\n/repo/main.py\n</parameter>\n<parameter=old_str>\na - b\n</parameter>\n<parameter=new_str>\na + b\n</parameter>\n</function>\n</tool_call>",
        # Turn 3 (non-streaming): final text answer
        "<think>Edit succeeded.</think>Fixed `add` in `/repo/main.py` to return `a + b`.",
    ]

    def _mock_gen(oai_req: Dict[str, Any]):
        idx = len(seen_oai_reqs)
        seen_oai_reqs.append(oai_req)
        out_s = scripted_outputs[idx]
        return _chunk_str(out_s, step=3), 42, len(out_s) // 3

    state = LocalInferenceState(model_name="qwen4-35b-g8d", generate_fn=_mock_gen)
    srv = make_invram_run_server("127.0.0.1", 0, state)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        claude_tools = [
            {
                "name": "Read",
                "description": "Read a file from disk",
                "input_schema": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}, "limit": {"type": "integer"}},
                    "required": ["file_path"],
                },
            },
            {
                "name": "Edit",
                "description": "Edit a file on disk",
                "input_schema": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"}},
                    "required": ["file_path", "old_str", "new_str"],
                },
                "cache_control": {"type": "ephemeral"},
            },
        ]
        claude_system = [
            {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Workspace root: /repo"},
        ]

        # Count tokens endpoint (Claude Code pre-flight check)
        code_ct, body_ct = _post_raw(
            f"{base}/v1/messages/count_tokens",
            {"model": "qwen4-35b-g8d", "system": claude_system, "tools": claude_tools, "messages": [{"role": "user", "content": "Fix add()"}]},
        )
        assert code_ct == 200 and json.loads(body_ct)["input_tokens"] > 0

        # ---- Turn 1: Streaming Claude Code `/v1/messages` with list `system` + `cache_control` + `tools` + `tool_choice` ----
        t1_req = {
            "model": "qwen4-35b-g8d",
            "max_tokens": 512,
            "stream": True,
            "system": claude_system,
            "tools": claude_tools,
            "tool_choice": {"type": "auto"},
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Fix the bug in /repo/main.py", "cache_control": {"type": "ephemeral"}}]}
            ],
        }
        code1, raw1 = _post_raw(f"{base}/v1/messages", t1_req)
        assert code1 == 200
        # Verify translated OpenAI request kept system + tools + tool_choice
        assert seen_oai_reqs[0]["messages"][0]["role"] == "system"
        assert "You are Claude Code." in seen_oai_reqs[0]["messages"][0]["content"]
        assert "Workspace root: /repo" in seen_oai_reqs[0]["messages"][0]["content"]
        assert len(seen_oai_reqs[0]["tools"]) == 2 and seen_oai_reqs[0]["tool_choice"] == "auto"

        frames1 = _parse_anthropic_sse(raw1)
        assert frames1[0][0] == "message_start"
        assert frames1[-1][0] == "message_stop"
        # Check thinking block (index 0) and tool_use block (index 1)
        starts1 = [p for ev, p in frames1 if ev == "content_block_start"]
        assert len(starts1) == 2
        assert starts1[0]["index"] == 0 and starts1[0]["content_block"]["type"] == "thinking"
        assert starts1[1]["index"] == 1 and starts1[1]["content_block"]["type"] == "tool_use"
        assert starts1[1]["content_block"]["name"] == "Read"
        tool_use_id_1 = starts1[1]["content_block"]["id"]
        assert tool_use_id_1.startswith("toolu_")

        think_txt_1 = "".join(
            p["delta"]["thinking"] for ev, p in frames1 if ev == "content_block_delta" and p["delta"]["type"] == "thinking_delta"
        )
        assert think_txt_1 == "Inspecting main.py first."
        arg_json_1 = "".join(
            p["delta"]["partial_json"] for ev, p in frames1 if ev == "content_block_delta" and p["delta"]["type"] == "input_json_delta"
        )
        assert json.loads(arg_json_1) == {"file_path": "/repo/main.py", "limit": 50}
        md1 = [p for ev, p in frames1 if ev == "message_delta"][-1]
        assert md1["delta"]["stop_reason"] == "tool_use"

        # ---- Turn 2: Multi-turn with `thinking` + `tool_use` assistant history & mixed `[tool_result, text]` user turn ----
        t2_req = {
            "model": "qwen4-35b-g8d",
            "max_tokens": 512,
            "stream": True,
            "system": claude_system,
            "tools": claude_tools,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Fix the bug in /repo/main.py"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": think_txt_1},
                        {"type": "tool_use", "id": tool_use_id_1, "name": "Read", "input": {"file_path": "/repo/main.py", "limit": 50}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_use_id_1,
                            "is_error": False,
                            "content": [{"type": "text", "text": "def add(a, b):\n    return a - b\n"}],
                        },
                        {"type": "text", "text": "<system-reminder>Apply minimal edit.</system-reminder>"},
                    ],
                },
            ],
        }
        code2, raw2 = _post_raw(f"{base}/v1/messages", t2_req)
        assert code2 == 200
        # Verify strict OpenAI message ordering: system -> user -> assistant(tool_calls) -> tool -> user(reminder)!
        roles2 = [m["role"] for m in seen_oai_reqs[1]["messages"]]
        assert roles2 == ["system", "user", "assistant", "tool", "user"], f"Bad role order: {roles2}"
        assert seen_oai_reqs[1]["messages"][3]["tool_call_id"] == tool_use_id_1

        frames2 = _parse_anthropic_sse(raw2)
        starts2 = [p for ev, p in frames2 if ev == "content_block_start"]
        assert starts2[-1]["content_block"]["type"] == "tool_use"
        assert starts2[-1]["content_block"]["name"] == "Edit"
        tool_use_id_2 = starts2[-1]["content_block"]["id"]
        arg_json_2 = "".join(
            p["delta"]["partial_json"] for ev, p in frames2 if ev == "content_block_delta" and p["delta"]["type"] == "input_json_delta"
        )
        assert json.loads(arg_json_2) == {"file_path": "/repo/main.py", "old_str": "a - b", "new_str": "a + b"}
        assert [p for ev, p in frames2 if ev == "message_delta"][-1]["delta"]["stop_reason"] == "tool_use"

        # ---- Turn 3: Non-streaming final assistant response after Edit tool_result ----
        t3_req = {
            "model": "qwen4-35b-g8d",
            "max_tokens": 256,
            "stream": False,
            "system": claude_system,
            "tools": claude_tools,
            "messages": t2_req["messages"]
            + [
                {"role": "assistant", "content": [{"type": "tool_use", "id": tool_use_id_2, "name": "Edit", "input": json.loads(arg_json_2)}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use_id_2, "content": "OK: replaced 1 line"}]},
            ],
        }
        code3, raw3 = _post_raw(f"{base}/v1/messages", t3_req)
        assert code3 == 200
        doc3 = json.loads(raw3)
        assert doc3["stop_reason"] == "end_turn"
        btypes3 = [b["type"] for b in doc3["content"]]
        assert btypes3 == ["thinking", "text"], f"Unexpected blocks: {doc3['content']}"
        assert "return `a + b`" in doc3["content"][1]["text"]
        print("[PASS 2/3] Multi-turn Claude Code `/v1/messages` SSE + JSON tool-use round-trip verified (3 turns + count_tokens)!")
    finally:
        srv.shutdown()
        srv.server_close()


def test_openai_cursor_codex_tool_roundtrip() -> None:
    scripted = [
        # Streaming OpenAI tool call (WITH tools)
        '<think>Checking status.</think><tool_call>\n{"name": "Bash", "arguments": {"cmd": "git status"}}\n</tool_call>',
        # Non-streaming OpenAI tool call (WITH tools)
        '<think>Listing files.</think><tool_call>\n{"name": "Read", "arguments": {"file_path": "README.md"}}\n</tool_call>',
        # Non-streaming OpenAI plain-text (WITHOUT tools -> must NOT strip <tool_call> out of content!)
        '<think>Formatting reply.</think><tool_call>\n{"name": "Read", "arguments": {"file_path": "README.md"}}\n</tool_call>',
        # Streaming OpenAI plain-text (tool_choice="none" -> must NOT strip <tool_call> out of content!)
        '<tool_call>\n{"name": "Read", "arguments": {"file_path": "README.md"}}\n</tool_call>',
    ]
    call_idx = 0

    def _mock_gen(_req: Dict[str, Any]):
        nonlocal call_idx
        s = scripted[call_idx]
        call_idx += 1
        return _chunk_str(s, step=4), 25, len(s) // 4

    state = LocalInferenceState(model_name="qwen4-35b-g8d", generate_fn=_mock_gen)
    srv = make_invram_run_server("127.0.0.1", 0, state)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        oai_tools = [
            {
                "type": "function",
                "function": {"name": "Bash", "description": "Run shell command", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
            }
        ]
        # 1. Streaming OpenAI `/v1/chat/completions` with list content blocks
        code_s, raw_s = _post_raw(
            f"{base}/v1/chat/completions",
            {
                "model": "qwen4-35b-g8d",
                "stream": True,
                "tools": oai_tools,
                "tool_choice": "auto",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Run git status"}]}],
            },
        )
        assert code_s == 200
        chunks, saw_done = _parse_openai_sse(raw_s)
        assert saw_done is True
        # Final OpenAI SSE chunk carries empty choices + accurate usage telemetry right before `[DONE]`!
        assert chunks[-1]["choices"] == [] and "usage" in chunks[-1], f"Missing final SSE usage chunk: {chunks[-1]}"
        u_s = chunks[-1]["usage"]
        assert u_s["prompt_tokens"] == 25 and u_s["completion_tokens"] > 0 and u_s["total_tokens"] == u_s["prompt_tokens"] + u_s["completion_tokens"]
        choice_chunks = [c for c in chunks if c.get("choices")]
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in choice_chunks)
        assert reasoning == "Checking status."
        tc_name = ""
        tc_args = ""
        tc_id = ""
        for c in choice_chunks:
            for tc in c["choices"][0]["delta"].get("tool_calls") or []:
                if tc.get("id"):
                    tc_id = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    tc_name = fn["name"]
                if fn.get("arguments"):
                    tc_args += fn["arguments"]
        assert tc_id.startswith("call_") and tc_name == "Bash" and json.loads(tc_args) == {"cmd": "git status"}
        assert choice_chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"

        # 2. Non-streaming OpenAI `/v1/chat/completions` (WITH tools)
        code_j, raw_j = _post_raw(
            f"{base}/v1/chat/completions",
            {
                "model": "qwen4-35b-g8d",
                "stream": False,
                "tools": oai_tools,
                "messages": [{"role": "user", "content": "Read README"}],
            },
        )
        assert code_j == 200
        doc_j = json.loads(raw_j)
        ch0 = doc_j["choices"][0]
        assert ch0["finish_reason"] == "tool_calls"
        assert ch0["message"]["reasoning_content"] == "Listing files."
        assert ch0["message"]["tool_calls"][0]["function"]["name"] == "Read"
        assert json.loads(ch0["message"]["tool_calls"][0]["function"]["arguments"]) == {"file_path": "README.md"}

        # 3. Non-streaming OpenAI WITHOUT `tools` -> `<tool_call>` MUST remain intact inside `message.content`!
        code_pt, raw_pt = _post_raw(
            f"{base}/v1/chat/completions",
            {
                "model": "qwen4-35b-g8d",
                "stream": False,
                "messages": [{"role": "user", "content": "Print a <tool_call> example"}],
            },
        )
        assert code_pt == 200
        ch_pt = json.loads(raw_pt)["choices"][0]
        assert ch_pt["finish_reason"] == "stop"
        assert "tool_calls" not in ch_pt["message"]
        assert "<tool_call>" in ch_pt["message"]["content"] and "README.md" in ch_pt["message"]["content"]

        # 4. Streaming OpenAI WITH `tool_choice="none"` + `include_usage=False` -> `<tool_call>` stays in `delta.content`, no `tool_calls`, no usage chunk!
        code_tn, raw_tn = _post_raw(
            f"{base}/v1/chat/completions",
            {
                "model": "qwen4-35b-g8d",
                "stream": True,
                "stream_options": {"include_usage": False},
                "tools": oai_tools,
                "tool_choice": "none",
                "messages": [{"role": "user", "content": "Show raw tag"}],
            },
        )
        assert code_tn == 200
        ch_tn, done_tn = _parse_openai_sse(raw_tn)
        assert done_tn is True and ch_tn[-1]["choices"][0]["finish_reason"] == "stop" and "usage" not in ch_tn[-1]
        txt_tn = "".join(c["choices"][0]["delta"].get("content", "") for c in ch_tn if c.get("choices"))
        assert "<tool_call>" in txt_tn and all("tool_calls" not in c["choices"][0]["delta"] for c in ch_tn if c.get("choices"))
        print("[PASS 3/4] Cursor/Codex OpenAI `/v1/chat/completions` SSE usage + tool-use & plain-text `<tool_call>` guard verified!")
    finally:
        srv.shutdown()
        srv.server_close()


def test_enable_thinking_and_no_think_controls() -> None:
    from invram_run.tool_parser import format_qwen_chat_prompt, resolve_enable_thinking

    assert resolve_enable_thinking({}, default=True) is True
    assert resolve_enable_thinking({}, default=False) is False
    assert resolve_enable_thinking({"chat_template_kwargs": {"enable_thinking": False}}, default=True) is False
    assert resolve_enable_thinking({"chat_template_kwargs": {"enable_thinking": True}}, default=False) is True
    assert resolve_enable_thinking({"reasoning_effort": "none"}, default=True) is False
    assert resolve_enable_thinking({"reasoning_effort": "minimal"}, default=True) is False
    assert resolve_enable_thinking({"reasoning_effort": "0"}, default=True) is False
    assert resolve_enable_thinking({"reasoning_effort": "high"}, default=False) is True
    assert resolve_enable_thinking({"thinking": {"type": "disabled"}}, default=True) is False

    msgs = [{"role": "user", "content": "What is 2+2?"}]
    p_on = format_qwen_chat_prompt(msgs, enable_thinking=True)
    p_off = format_qwen_chat_prompt(msgs, enable_thinking=False)
    assert p_on.endswith("<|im_start|>assistant\n")
    assert p_off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n")

    # Verify native tokenizer template compatibility (both one that ignores enable_thinking and one that handles it)
    class _TokNoArg:
        chat_template = "dummy"
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, tools=None):
            return "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"

    class _TokWithArg:
        chat_template = "dummy"
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, tools=None, enable_thinking=True):
            return "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n" + ("" if enable_thinking else "<think>\n\n</think>\n\n")

    r1 = format_qwen_chat_prompt(msgs, tokenizer=_TokNoArg(), enable_thinking=False)
    assert r1.endswith("<|im_start|>assistant\n<think>\n\n</think>\n"), f"Unexpected r1: {r1!r}"
    r2 = format_qwen_chat_prompt(msgs, tokenizer=_TokWithArg(), enable_thinking=False)
    assert r2.count("<think>") == 1, f"Double-appended <think> tag: {r2!r}"
    print("[PASS 4/4] enable_thinking=False / reasoning_effort='none' / --no-think prompt rendering verified!")


def test_unified_diff_space_preservation_and_finish_reason_length() -> None:
    """#192 regression: preserve trailing/leading spaces in unified diffs & report finish_reason='length' on max_tokens."""
    from invram_run.tool_parser import stream_openai_sse
    # 1. diff_09_py_two_hunks ends with a single-space blank context line `" "`!
    diff_09 = (
        "--- a/cfg.py\n"
        "+++ b/cfg.py\n"
        "@@ -1,3 +1,3 @@\n"
        "-TIMEOUT = 5\n"
        "+TIMEOUT = 30\n"
        " \n"
        " RETRIES = 2\n"
        "@@ -6,3 +6,3 @@\n"
        "-DEBUG = True\n"
        "+DEBUG = False\n"
        " "
    )
    raw = f"[THINK]checking hunk lines[/THINK]\n{diff_09}\n"
    parsed = parse_assistant_output(raw, parse_tools=False)
    assert parsed["thinking"] == "checking hunk lines"
    assert parsed["text"] == diff_09, f"Trailing space corrupted: {parsed['text']!r}"
    assert parsed["text"].endswith("\n "), f"Missing trailing blank context line: {parsed['text']!r}"

    # 2. Leading single-space chunk in OpenAI SSE must NOT be dropped!
    sse_events = list(
        stream_openai_sse(["[THINK]ok[/THINK]", "\n", " ", "    return x\n"], model="m5", parse_tools=False)
    )
    deltas = []
    for raw_ev in sse_events:
        s = raw_ev.decode("utf-8").strip()
        if s.startswith("data: {"):
            ev = json.loads(s[len("data: "):])
            ch = ev.get("choices") or []
            if ch and "content" in ch[0].get("delta", {}):
                deltas.append(ch[0]["delta"]["content"])
    assert "".join(deltas) == "     return x\n", f"SSE dropped leading space: {deltas!r}"

    # 3. Non-streaming & streaming finish_reason='length' when hitting max_tokens!
    def _long_gen(req):
        max_n = int(req.get("max_tokens") or 5)
        return iter(["tok " for _ in range(max_n)]), 10, max_n

    state = LocalInferenceState(model_name="m5-len-test", load_native_weights=False, generate_fn=_long_gen)
    srv = make_invram_run_server("127.0.0.1", 0, state)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Non-streaming: 4 tokens == max_tokens=4 -> finish_reason == "length"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"model": "m5-len-test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["choices"][0]["finish_reason"] == "length", f"Expected length, got {body}"

        # Streaming SSE: 4 tokens == max_tokens=4 -> finish_reason == "length"
        req_s = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"model": "m5-len-test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_s, timeout=10) as resp:
            raw_sse = resp.read().decode("utf-8")
        fin_reasons = []
        for line in raw_sse.splitlines():
            if line.startswith("data: {"):
                ev = json.loads(line[len("data: "):])
                ch = ev.get("choices") or []
                if ch and ch[0].get("finish_reason") is not None:
                    fin_reasons.append(ch[0]["finish_reason"])
        assert fin_reasons == ["length"], f"Expected streaming finish_reason=['length'], got {fin_reasons}"
    finally:
        srv.shutdown()
        srv.server_close()
        state.close()
    print("[PASS 5/5] unified_diff space preservation (diff_09 trailing ' ') & finish_reason='length' verified!")


if __name__ == "__main__":
    test_prompt_formatting_and_parsers()
    test_claude_code_multiturn_anthropic_roundtrip()
    test_openai_cursor_codex_tool_roundtrip()
    test_enable_thinking_and_no_think_controls()
    test_unified_diff_space_preservation_and_finish_reason_length()
    print("[ALL PASS] Claude Code + OpenAI tool-use + SSE usage + diff-hygiene + finish_reason audit suite 5/5 PASSED!")
