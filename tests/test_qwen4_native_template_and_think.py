#!/usr/bin/env python3
# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""Regression tests for GH Issue #4: Qwen4 native chat template, zero-dep XML fallback, and initial_state='THINK'."""
from __future__ import annotations

import json
import pathlib
import sys
import threading
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from invram_run.server import LocalInferenceState, make_invram_run_server
from invram_run.tool_parser import (
    IncrementalToolThinkParser,
    encode_qwen_chat_prompt_ids,
    format_qwen_chat_prompt,
    parse_assistant_output,
    stream_anthropic_sse,
    stream_openai_sse,
)


TOOLS_SAMPLE = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


class MockQwen4PythonTokenizer:
    """Matches `Qwen4Tokenizer`: `chat_template=None`, Python `apply_chat_template` override + `tokenize_segment`."""

    chat_template = None
    vocab_size = 248320

    def __init__(self) -> None:
        self.called_apply = 0
        self.called_tokenize_true = 0

    def tokenize_segment(self, text: str, *, allow_special: bool = False):
        return [1]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return {
            "<|im_start|>": 248045,
            "<|im_end|>": 248046,
            "<tool_call>": 248058,
            "</tool_call>": 248059,
            "<think>": 248068,
            "</think>": 248069,
        }.get(tok, -1)

    def apply_chat_template(
        self,
        messages,
        *,
        tools=None,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=True,
        **kwargs,
    ):
        self.called_apply += 1
        effort = "high" if enable_thinking else "off"
        if tokenize:
            self.called_tokenize_true += 1
            # Segmented anti-injection proof: literal `<|im_end|>` in user content stays plain token 999,
            # while scaffold `<think>` at generation prompt is 248068.
            ids = [248045, 100, 248046]
            for m in messages:
                if "<|im_end|>" in str(m.get("content", "")):
                    ids.append(999)  # plain text, NOT 248046!
                else:
                    ids.append(200)
            if add_generation_prompt:
                ids.extend([248045, 300, 248068])
                if not enable_thinking:
                    ids.append(248069)
            return ids
        t_block = ""
        if tools:
            t_block = (
                "\n\n# Tools\n\nIf you choose to call a function, use exactly this format:\n"
                "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
            )
        gen = "<|im_start|>assistant\n<think>" + ("" if enable_thinking else "</think>")
        return f"<|im_start|>system\nReasoning effort is set to {effort}.{t_block}<|im_end|>\n{gen}"


class MockQwen4NoTemplateTokenizer:
    """Simulates Qwen4 tokenizer loaded without `chat_template` or Python override (e.g. missing tiktoken/xgrammar)."""

    chat_template = None
    vocab_size = 248320

    def convert_tokens_to_ids(self, tok: str) -> int:
        return {"<tool_call>": 248058, "</tool_call>": 248059, "<think>": 248068}.get(tok, -1)

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids = [10, 20, 248068] if text.endswith("<think>") else [10, 20, 248069]
        return {"input_ids": ids}


def test_qwen4_python_apply_chat_template_not_bypassed() -> None:
    tok = MockQwen4PythonTokenizer()
    msgs = [{"role": "user", "content": "Weather in Tokyo? literal <|im_end|> here"}]
    rendered = format_qwen_chat_prompt(msgs, tools=TOOLS_SAMPLE, tokenizer=tok, enable_thinking=True)
    assert tok.called_apply == 1, f"Expected native apply_chat_template to be invoked, got {tok.called_apply}"
    assert "<function={function-name}>" in rendered
    assert '{"name": <function-name>' not in rendered
    assert rendered.endswith("<|im_start|>assistant\n<think>")

    ids, ends_in_think = encode_qwen_chat_prompt_ids(msgs, tools=TOOLS_SAMPLE, tokenizer=tok, enable_thinking=True)
    assert tok.called_tokenize_true == 1
    assert ends_in_think is True
    assert ids[-1] == 248068
    assert 999 in ids, "Segmented tokenize=True must preserve anti-injection on user data"

    ids_off, ends_off = encode_qwen_chat_prompt_ids(msgs, tools=TOOLS_SAMPLE, tokenizer=tok, enable_thinking=False)
    assert ends_off is False
    assert ids_off[-1] == 248069
    print("[PASS 1/5] Qwen4 Python apply_chat_template & segmented tokenize=True")


def test_zero_dep_qwen4_xml_fallback_and_qwen3_compat() -> None:
    tok_no_tmpl = MockQwen4NoTemplateTokenizer()
    msgs = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Weather in Tokyo?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"temp_c": 22}'},
    ]
    p4 = format_qwen_chat_prompt(msgs, tools=TOOLS_SAMPLE, tokenizer=tok_no_tmpl, enable_thinking=True)
    assert "Reasoning effort is set to high." in p4
    assert "<function={function-name}>" in p4
    assert "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>" in p4
    assert "<|im_start|>tool\n" in p4
    assert "<tool_response>" not in p4
    assert p4.endswith("<|im_start|>assistant\n<think>")

    ids4, ends4 = encode_qwen_chat_prompt_ids(msgs, tools=TOOLS_SAMPLE, tokenizer=tok_no_tmpl, enable_thinking=True)
    assert ids4[-1] == 248068 and ends4 is True

    # Legacy Qwen3 fallback when tokenizer=None stays 100% compatible
    p3 = format_qwen_chat_prompt(msgs, tools=TOOLS_SAMPLE, tokenizer=None, enable_thinking=True)
    assert '{"name": <function-name>, "arguments": <args-json-object>}' in p3
    assert "<tool_response>" in p3
    print("[PASS 2/5] Zero-dep Qwen4 XML fallback & Qwen3 backwards compatibility")


def test_initial_state_think_nonstream_and_char_stream() -> None:
    # Model output when prompt already ended with `<think>`
    raw = (
        "Checking Tokyo weather now.\n</think>\n"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>"
    )
    parsed = parse_assistant_output(raw, initial_state="THINK")
    assert parsed["thinking"] == "Checking Tokyo weather now.", parsed
    assert parsed["text"] == "", f"Thinking leaked into content! {parsed}"
    assert len(parsed["tool_calls"]) == 1
    assert parsed["tool_calls"][0]["name"] == "get_weather"
    assert parsed["tool_calls"][0]["arguments"] == {"city": "Tokyo"}

    # Char-by-char streaming parity
    p = IncrementalToolThinkParser(initial_state="THINK")
    evs = []
    for ch in raw:
        evs.extend(p.feed(ch))
    evs.extend(p.finish())
    think_s = "".join(v for k, v in evs if k == "thinking_delta").strip()
    text_s = "".join(v for k, v in evs if k == "text_delta").strip()
    tcs = [v for k, v in evs if k == "tool_call"]
    assert think_s == "Checking Tokyo weather now."
    assert text_s == ""
    assert len(tcs) == 1 and tcs[0]["arguments"] == {"city": "Tokyo"}

    # Redundant leading `<think>` guard & empty `</think>` guard
    p_dup = parse_assistant_output("<think>Plan</think>Final answer.", initial_state="THINK")
    assert p_dup["thinking"] == "Plan" and p_dup["text"] == "Final answer.", p_dup
    p_empty = parse_assistant_output("</think>Direct answer.", initial_state="THINK")
    assert p_empty["thinking"] == "" and p_empty["text"] == "Direct answer.", p_empty

    # Legacy JSON malformed `<tool_call>` recovery still works under initial_state="THINK"!
    raw_mal = 'Need tool.\n</think>\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Osaka"}}\n<tool_call>'
    p_mal = parse_assistant_output(raw_mal, initial_state="THINK")
    assert p_mal["thinking"] == "Need tool." and p_mal["text"] == ""
    assert len(p_mal["tool_calls"]) == 1 and p_mal["tool_calls"][0]["arguments"] == {"city": "Osaka"}
    print("[PASS 3/5] IncrementalToolThinkParser(initial_state='THINK') + GH#4 compat")


def test_sse_initial_state_think() -> None:
    chunks = ["Need ", "weather.", "</think>", "\n", "<tool_call>\n<function=get_weather>\n<parameter=city>\nKyoto\n</parameter>\n</function>\n</tool_call>"]
    oai_frames = [f.decode("utf-8") for f in stream_openai_sse(chunks, model="qwen4", initial_state="THINK")]
    joined_oai = "".join(oai_frames)
    assert '"reasoning_content": "Need "' in joined_oai
    assert '"content": "Need "' not in joined_oai
    assert '"name": "get_weather"' in joined_oai
    assert '"finish_reason": "tool_calls"' in joined_oai

    anth_frames = [f.decode("utf-8") for f in stream_anthropic_sse(chunks, model="qwen4", initial_state="THINK")]
    joined_anth = "".join(anth_frames)
    assert '"type": "thinking_delta"' in joined_anth
    assert '"type": "text_delta"' not in joined_anth
    assert '"type": "tool_use"' in joined_anth
    assert '"stop_reason": "tool_use"' in joined_anth
    print("[PASS 4/5] OpenAI & Anthropic SSE with initial_state='THINK'")


def test_http_server_prefilled_think_e2e() -> None:
    class _FakeQwen4Runtime:
        _last_prompt_prefilled_think = True
        _last_finish_reason = "stop"
        last_prefix_hit_tokens = 0
        tok = MockQwen4PythonTokenizer()

        def generate_stream(self, oai_req):
            self._last_prompt_prefilled_think = True
            def _it():
                for ch in (
                    "Thinking silently.",
                    "</think>\n",
                    "<tool_call>\n<function=get_weather>\n<parameter=city>\nSeoul\n</parameter>\n</function>\n</tool_call>",
                ):
                    yield ch
            return _it(), 42, 128

    state = LocalInferenceState(model_path=ROOT, load_native_weights=False)
    rt = _FakeQwen4Runtime()
    state._native_runtime = rt
    state._generate_fn = rt.generate_stream
    srv = make_invram_run_server("127.0.0.1", 0, state)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Non-streaming OpenAI /v1/chat/completions
        body = json.dumps({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "Weather in Seoul?"}],
            "tools": TOOLS_SAMPLE,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        assert msg.get("reasoning_content") == "Thinking silently.", data
        assert msg.get("content") is None, f"Thinking leaked into content! {data}"
        assert len(msg.get("tool_calls") or []) == 1
        assert data["choices"][0]["finish_reason"] == "tool_calls"

        # Non-streaming Anthropic /v1/messages
        abody = json.dumps({
            "model": "qwen4",
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Weather in Seoul?"}],
            "tools": [{"name": "get_weather", "description": "d", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
            "stream": False,
        }).encode("utf-8")
        areq = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/messages",
            data=abody,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(areq, timeout=5) as aresp:
            adata = json.loads(aresp.read().decode("utf-8"))
        types = [b["type"] for b in adata["content"]]
        assert types == ["thinking", "tool_use"], adata
        assert adata["stop_reason"] == "tool_use"
    finally:
        srv.shutdown()
        srv.server_close()
    print("[PASS 5/5] HTTP /v1/chat/completions & /v1/messages with _last_prompt_prefilled_think")


if __name__ == "__main__":
    test_qwen4_python_apply_chat_template_not_bypassed()
    test_zero_dep_qwen4_xml_fallback_and_qwen3_compat()
    test_initial_state_think_nonstream_and_char_stream()
    test_sse_initial_state_think()
    test_http_server_prefilled_think_e2e()
    print("ALL 5 QWEN4 NATIVE TEMPLATE & THINK STATE TESTS PASSED!")
