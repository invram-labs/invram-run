# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""Qwen3/Qwen4 Tool-Call & `<think>` Parser + Chat Prompt Formatter for OpenAI & Anthropic Endpoints.

Zero external dependencies. Ships as readable top-level Python source (Hybrid Option A):
  - Formats OpenAI-normalized `messages` (including list content blocks, `tool_calls`, `role="tool"`)
    plus `tools` and `tool_choice` into Qwen3/Qwen4 ChatML prompts (using `tokenizer.apply_chat_template`
    when available, with a deterministic Qwen ChatML fallback).
  - Parses both JSON (`<tool_call>{"name": ..., "arguments": ...}</tool_call>`) and Qwen3.5/Qwen4 XML
    (`<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`) tool calls plus
    `<think>...</think>` blocks cleanly for BOTH streaming SSE and non-streaming JSON responses.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

_OPEN_THINK = "<think>"
_CLOSE_THINK = "</think>"
_MISTRAL_OPEN_THINK = "[THINK]"
_MISTRAL_CLOSE_THINK = "[/THINK]"
_OPEN_TOOL = "<tool_call>"
_CLOSE_TOOL = "</tool_call>"
_MISTRAL_OPEN_TOOL = "[TOOL_CALLS]"
_MISTRAL_ARGS_TAG = "[ARGS]"

_XML_FUNC_RE = re.compile(r"<function\s*=\s*([^>\s]+)\s*>(.*?)</function>", re.DOTALL | re.IGNORECASE)
_XML_FUNC_UNCLOSED_RE = re.compile(r"<function\s*=\s*([^>\s]+)\s*>(.*)", re.DOTALL | re.IGNORECASE)
_XML_PARAM_RE = re.compile(r"<parameter\s*=\s*([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)
_XML_PARAM_OPEN_RE = re.compile(r"<parameter\s*=", re.IGNORECASE)
_XML_FUNC_MALFORMED_CLOSE_RE = re.compile(r"<function\s*>", re.IGNORECASE)

_QWEN_TOOLS_HEADER = (
    "\n\n# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n{tools_json}\n</tools>\n\n"
    "For each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n'
    "</tool_call>"
)

_QWEN4_TOOLS_HEADER = (
    "\n\n# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n{tools_json}\n</tools>\n\n"
    "If you choose to call a function, use exactly this format:\n"
    "<tool_call>\n"
    "<function={function-name}>\n"
    "<parameter={parameter-name}>\n"
    "{parameter-value}\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>"
)


def flatten_message_content(content: Any) -> str:
    """Flatten OpenAI/Anthropic string or list-of-blocks message content to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict):
                btype = blk.get("type")
                if btype == "text":
                    t_val = blk.get("text", "")
                    if t_val:
                        parts.append(str(t_val))
                elif btype == "tool_result":
                    parts.append(flatten_message_content(blk.get("content", "")))
                elif btype in ("thinking", "redacted_thinking"):
                    continue
                elif btype in ("image", "image_url"):
                    parts.append("[image]")
        return "\n".join(p for p in parts if p)
    return str(content)


def _normalize_tool_call_obj(tc: Dict[str, Any]) -> Tuple[str, Dict[str, Any], str]:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    name = str(fn.get("name") or tc.get("name") or "")
    raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments", tc.get("input", {}))
    if isinstance(raw_args, dict):
        args_dict = raw_args
        args_str = json.dumps(raw_args, ensure_ascii=False)
    elif isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            args_dict, args_str = {}, "{}"
        else:
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    args_dict = parsed
                    args_str = json.dumps(parsed, ensure_ascii=False)
                else:
                    args_dict = {"value": parsed}
                    args_str = json.dumps(args_dict, ensure_ascii=False)
            except Exception:
                args_dict = {"raw": s}
                args_str = json.dumps(args_dict, ensure_ascii=False)
    else:
        args_dict, args_str = {}, "{}"
    return name, args_dict, args_str


def normalize_openai_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize OpenAI/Cursor/Codex messages (flattening list blocks and normalizing tool_calls)."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user"))
        content = flatten_message_content(m.get("content"))
        nm: Dict[str, Any] = {"role": role, "content": content}
        if role == "assistant" and isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
            norm_tcs = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                name, args_dict, _ = _normalize_tool_call_obj(tc)
                if not name:
                    continue
                norm_tcs.append(
                    {
                        "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {"name": name, "arguments": args_dict},
                    }
                )
            if norm_tcs:
                nm["tool_calls"] = norm_tcs
        if role == "tool":
            if m.get("tool_call_id"):
                nm["tool_call_id"] = str(m["tool_call_id"])
            if m.get("name"):
                nm["name"] = str(m["name"])
        out.append(nm)
    return out


def _tool_choice_instruction(tool_choice: Any) -> str:
    if tool_choice is None or tool_choice == "auto":
        return ""
    if tool_choice == "none":
        return "\nDo not call any functions; reply directly with text."
    if tool_choice == "required":
        return "\nYou MUST call at least one of the provided tools in your response using <tool_call>...</tool_call>."
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else {}
        fname = fn.get("name") or tool_choice.get("name")
        if fname:
            return f"\nYou MUST call the `{fname}` tool in your response using <tool_call>...</tool_call>."
    return ""


def resolve_enable_thinking(req: Optional[Dict[str, Any]], *, default: bool = True) -> bool:
    """Resolve Qwen3/Qwen4 thinking toggle from OpenAI / vLLM / Anthropic request fields."""
    if not isinstance(req, dict):
        return bool(default)
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, dict) and "enable_thinking" in ctk and ctk["enable_thinking"] is not None:
        return bool(ctk["enable_thinking"])
    if "enable_thinking" in req and req["enable_thinking"] is not None:
        return bool(req["enable_thinking"])
    re_val = req.get("reasoning_effort")
    if re_val is not None:
        if str(re_val).strip().lower() in ("none", "minimal", "0", "false", "off"):
            return False
        return True
    th = req.get("thinking")
    if isinstance(th, dict) and str(th.get("type", "")).strip().lower() == "disabled":
        return False
    return bool(default)


def _has_native_chat_template(tokenizer: Any) -> bool:
    """Return True if `tokenizer` has a Jinja `chat_template` OR overrides `apply_chat_template` in Python (e.g. Qwen4)."""
    if tokenizer is None:
        return False
    if getattr(tokenizer, "chat_template", None):
        return True
    if not callable(getattr(tokenizer, "apply_chat_template", None)):
        return False
    cls = type(tokenizer)
    cls_name = cls.__name__.lower()
    if "qwen4" in cls_name or hasattr(tokenizer, "tokenize_segment"):
        return True
    fn = getattr(cls, "apply_chat_template", None)
    qual = str(getattr(fn, "__qualname__", "") or "")
    owner = qual.split(".", 1)[0] if "." in qual else ""
    if owner and owner not in (
        "PreTrainedTokenizerBase",
        "PreTrainedTokenizer",
        "PreTrainedTokenizerFast",
        "TokenizersBackend",
    ):
        return True
    return False


def _is_qwen4_tokenizer(tokenizer: Any) -> bool:
    """Detect Qwen4 tokenizers (vocab >= 248000, `<tool_call>`=248058, or `Qwen4*` class) for native XML fallback."""
    if tokenizer is None:
        return False
    if "qwen4" in type(tokenizer).__name__.lower() or hasattr(tokenizer, "tokenize_segment"):
        return True
    try:
        vs = int(getattr(tokenizer, "vocab_size", 0) or 0)
        if vs >= 248000:
            return True
    except Exception:
        pass
    try:
        conv = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(conv) and conv("<tool_call>") == 248058 and conv("</tool_call>") == 248059:
            return True
    except Exception:
        pass
    return False


def _format_qwen4_xml_tool_call(name: str, args_dict: Dict[str, Any]) -> str:
    lines: List[str] = ["<tool_call>", f"<function={name}>"]
    for k, v in args_dict.items():
        v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        lines.append(f"<parameter={k}>")
        lines.append(v_str)
        lines.append("</parameter>")
    lines.append("</function>")
    lines.append("</tool_call>")
    return "\n".join(lines)


def _prepare_template_messages(
    norm_msgs: Sequence[Dict[str, Any]],
    tc_note: str,
) -> List[Dict[str, Any]]:
    tmpl_msgs = [dict(m) for m in norm_msgs]
    if tc_note:
        if tmpl_msgs and tmpl_msgs[0].get("role") == "system":
            tmpl_msgs[0]["content"] = (tmpl_msgs[0].get("content") or "") + tc_note
        else:
            tmpl_msgs.insert(0, {"role": "system", "content": tc_note.strip()})
    return tmpl_msgs


def format_qwen_chat_prompt(
    messages: Sequence[Dict[str, Any]],
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    tool_choice: Any = None,
    tokenizer: Any = None,
    enable_thinking: bool = True,
    protocol: str = "auto",
) -> str:
    """Render OpenAI-normalized messages + tools + tool_choice into a Qwen3/Qwen4 ChatML prompt."""
    norm_msgs = normalize_openai_messages(messages)
    active_tools = list(tools) if (isinstance(tools, (list, tuple)) and tools and tool_choice != "none") else None
    tc_note = _tool_choice_instruction(tool_choice)
    no_think_suffix = "<think>\n\n</think>\n"

    # Prefer the model's native tokenizer chat template (both Jinja AND Python overrides like `Qwen4Tokenizer`)
    if _has_native_chat_template(tokenizer):
        try:
            tmpl_msgs = _prepare_template_messages(norm_msgs, tc_note)
            kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if active_tools:
                kw["tools"] = active_tools
            try:
                rendered = tokenizer.apply_chat_template(tmpl_msgs, enable_thinking=bool(enable_thinking), **kw)
            except TypeError:
                rendered = tokenizer.apply_chat_template(tmpl_msgs, **kw)
            if isinstance(rendered, str) and rendered:
                if (not enable_thinking) and rendered.endswith("<|im_start|>assistant\n"):
                    rendered += no_think_suffix
                return rendered
        except Exception:
            pass

    use_qwen4 = (str(protocol).lower() == "qwen4") or (
        str(protocol).lower() == "auto" and _is_qwen4_tokenizer(tokenizer)
    )

    if use_qwen4:
        # Zero-dep exact mirror of Qwen4's native XML ChatML protocol (`encoding_qwen4.py` / `chat_template.jinja`)
        effort = "high" if enable_thinking else "off"
        parts4: List[str] = []
        lead_sys = f"Reasoning effort is set to {effort}."
        if active_tools:
            norm_tools = []
            for t in active_tools:
                if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                    norm_tools.append(t)
                elif isinstance(t, dict) and "function" in t:
                    norm_tools.append({"type": "function", "function": t["function"]})
                elif isinstance(t, dict):
                    norm_tools.append({"type": "function", "function": t})
            tools_json = "\n".join(json.dumps(t, ensure_ascii=False) for t in norm_tools)
            lead_sys += _QWEN4_TOOLS_HEADER.replace("{tools_json}", tools_json)
        if tc_note:
            lead_sys += tc_note
        parts4.append(f"<|im_start|>system\n{lead_sys}<|im_end|>\n")

        for m in norm_msgs:
            role = "system" if m["role"] == "developer" else m["role"]
            if role in ("system", "user"):
                parts4.append(f"<|im_start|>{role}\n{m['content']}<|im_end|>\n")
            elif role == "tool":
                parts4.append(f"<|im_start|>tool\n{m['content']}\n<|im_end|>\n")
            elif role == "assistant":
                content_s = m["content"].strip()
                tcs = m.get("tool_calls") or []
                tc_str = "".join(
                    _format_qwen4_xml_tool_call(*_normalize_tool_call_obj(tc)[:2])
                    for tc in tcs
                )
                parts4.append(f"<|im_start|>assistant\n<think></think>{content_s}{tc_str}<|im_end|>\n")
            else:
                parts4.append(f"<|im_start|>{role}\n{m['content']}<|im_end|>\n")

        parts4.append("<|im_start|>assistant\n<think>" + ("" if enable_thinking else "</think>"))
        return "".join(parts4)

    # Deterministic Qwen3 ChatML fallback (handles tools, tool_calls, and tool_response natively)
    parts: List[str] = []
    sys_content = ""
    start_idx = 0
    if norm_msgs and norm_msgs[0]["role"] == "system":
        sys_content = norm_msgs[0]["content"]
        start_idx = 1

    if active_tools:
        tools_json = "\n".join(json.dumps(t, ensure_ascii=False) for t in active_tools)
        sys_content = (sys_content or "You are a helpful assistant.") + _QWEN_TOOLS_HEADER.replace("{tools_json}", tools_json)
    if tc_note:
        sys_content = (sys_content or "You are a helpful assistant.") + tc_note
    if sys_content:
        parts.append(f"<|im_start|>system\n{sys_content}<|im_end|>\n")

    i = start_idx
    n = len(norm_msgs)
    while i < n:
        m = norm_msgs[i]
        role = m["role"]
        if role == "tool":
            # Group consecutive `role="tool"` turns into one Qwen user `<tool_response>` turn
            tr_blocks: List[str] = []
            while i < n and norm_msgs[i]["role"] == "tool":
                tr_blocks.append(f"<tool_response>\n{norm_msgs[i]['content']}\n</tool_response>")
                i += 1
            parts.append(f"<|im_start|>user\n" + "\n".join(tr_blocks) + "<|im_end|>\n")
            continue

        if role == "assistant" and m.get("tool_calls"):
            body_parts: List[str] = []
            if m["content"]:
                body_parts.append(m["content"])
            for tc in m["tool_calls"]:
                name, args_dict, _ = _normalize_tool_call_obj(tc)
                payload = json.dumps({"name": name, "arguments": args_dict}, ensure_ascii=False)
                body_parts.append(f"<tool_call>\n{payload}\n</tool_call>")
            parts.append(f"<|im_start|>assistant\n" + "\n".join(body_parts) + "<|im_end|>\n")
            i += 1
            continue

        parts.append(f"<|im_start|>{role}\n{m['content']}<|im_end|>\n")
        i += 1

    parts.append("<|im_start|>assistant\n" + (no_think_suffix if not enable_thinking else ""))
    return "".join(parts)


def encode_qwen_chat_prompt_ids(
    messages: Sequence[Dict[str, Any]],
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    tool_choice: Any = None,
    tokenizer: Any = None,
    enable_thinking: bool = True,
    protocol: str = "auto",
) -> Tuple[List[int], bool]:
    """Encode Qwen3/Qwen4 chat prompt to token IDs + `prompt_ends_in_think` flag.

    Prefers native segmented `tokenizer.apply_chat_template(..., tokenize=True)` (so user/tool
    data segments cannot inject control tokens on `Qwen4Tokenizer`), falling back cleanly to
    `format_qwen_chat_prompt()` + `tokenizer.encode()`.
    """
    norm_msgs = normalize_openai_messages(messages)
    active_tools = list(tools) if (isinstance(tools, (list, tuple)) and tools and tool_choice != "none") else None
    tc_note = _tool_choice_instruction(tool_choice)

    think_open_id: Optional[int] = None
    if tokenizer is not None:
        try:
            conv = getattr(tokenizer, "convert_tokens_to_ids", None)
            if callable(conv):
                tid = conv(_OPEN_THINK)
                if isinstance(tid, int) and tid >= 0:
                    think_open_id = tid
        except Exception:
            pass
        if think_open_id is None and _is_qwen4_tokenizer(tokenizer):
            think_open_id = 248068

    if _has_native_chat_template(tokenizer):
        try:
            tmpl_msgs = _prepare_template_messages(norm_msgs, tc_note)
            kw: Dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
            if active_tools:
                kw["tools"] = active_tools
            try:
                enc = tokenizer.apply_chat_template(tmpl_msgs, enable_thinking=bool(enable_thinking), **kw)
            except TypeError:
                enc = tokenizer.apply_chat_template(tmpl_msgs, **kw)
            raw_ids: Any = enc["input_ids"] if isinstance(enc, dict) and "input_ids" in enc else enc
            if hasattr(raw_ids, "tolist"):
                raw_ids = raw_ids.tolist()
            if isinstance(raw_ids, list) and raw_ids and isinstance(raw_ids[0], list):
                raw_ids = raw_ids[0]
            if isinstance(raw_ids, list) and raw_ids and all(isinstance(x, int) for x in raw_ids):
                ids = [int(x) for x in raw_ids]
                ends_in_think = bool(enable_thinking and think_open_id is not None and ids[-1] == think_open_id)
                return ids, ends_in_think
        except Exception:
            pass

    prompt = format_qwen_chat_prompt(
        messages,
        tools=tools,
        tool_choice=tool_choice,
        tokenizer=tokenizer,
        enable_thinking=enable_thinking,
        protocol=protocol,
    )
    ends_in_think = bool(enable_thinking and prompt.endswith(_OPEN_THINK))
    if tokenizer is None:
        return [], ends_in_think
    try:
        out = tokenizer(prompt, add_special_tokens=False)
        raw_ids = out["input_ids"] if isinstance(out, dict) else out.input_ids
    except TypeError:
        out = tokenizer(prompt)
        raw_ids = out["input_ids"] if isinstance(out, dict) else out.input_ids
    if hasattr(raw_ids, "tolist"):
        raw_ids = raw_ids.tolist()
    if isinstance(raw_ids, list) and raw_ids and isinstance(raw_ids[0], list):
        raw_ids = raw_ids[0]
    ids = [int(x) for x in raw_ids]
    if not ends_in_think and enable_thinking and think_open_id is not None and ids and ids[-1] == think_open_id:
        ends_in_think = True
    return ids, ends_in_think


def parse_single_tool_call_body(body: str) -> Optional[Dict[str, Any]]:
    """Parse inner text of `<tool_call>...</tool_call>` (JSON or Qwen XML `<function=...>`) into `{name, arguments, arguments_json}`."""
    s = body.strip()
    if not s:
        return None

    # Format A: JSON object `{"name": "...", "arguments": {...}}`
    if s.startswith("{") or '"name"' in s:
        i0 = s.find("{")
        if i0 != -1:
            try:
                obj, _ = json.JSONDecoder().raw_decode(s, i0)
                if isinstance(obj, dict) and obj.get("name"):
                    name = str(obj["name"]).strip()
                    raw_args = obj.get("arguments", obj.get("parameters", {}))
                    if isinstance(raw_args, str):
                        try:
                            parsed_a = json.loads(raw_args)
                            args_dict = parsed_a if isinstance(parsed_a, dict) else {"raw": raw_args}
                        except Exception:
                            args_dict = {"raw": raw_args}
                    elif isinstance(raw_args, dict):
                        args_dict = raw_args
                    else:
                        args_dict = {}
                    return {
                        "name": name,
                        "arguments": args_dict,
                        "arguments_json": json.dumps(args_dict, ensure_ascii=False),
                    }
            except Exception:
                pass

    # Format B: Qwen3.5/Qwen4 XML `<function=NAME><parameter=K>V</parameter></function>`
    # Also supports low-risk fallback when `</function>` dropped its slash (e.g. `<function>` or EOF)
    # provided there is no unclosed `<parameter=...>` tag.
    m_fn = _XML_FUNC_RE.search(s)
    xml_name = ""
    xml_inner = ""
    if m_fn is not None:
        xml_name = m_fn.group(1).strip().strip("\"'")
        xml_inner = m_fn.group(2)
    else:
        m_fn_open = _XML_FUNC_UNCLOSED_RE.search(s)
        if m_fn_open is not None:
            cand_name = m_fn_open.group(1).strip().strip("\"'")
            cand_inner = m_fn_open.group(2)
            param_matches = list(_XML_PARAM_RE.finditer(cand_inner))
            tail_after_params = cand_inner[param_matches[-1].end() :] if param_matches else cand_inner
            has_unclosed_param = _XML_PARAM_OPEN_RE.search(tail_after_params) is not None
            if cand_name and not has_unclosed_param and (
                param_matches or _XML_FUNC_MALFORMED_CLOSE_RE.search(cand_inner) is not None
            ):
                xml_name = cand_name
                xml_inner = cand_inner

    if xml_name:
        args_dict: Dict[str, Any] = {}
        for pm in _XML_PARAM_RE.finditer(xml_inner):
            pk = pm.group(1).strip().strip("\"'")
            pv_raw = pm.group(2)
            # Trim single leading/trailing newline that Qwen XML templates emit around parameter values
            if pv_raw.startswith("\n"):
                pv_raw = pv_raw[1:]
            if pv_raw.endswith("\n"):
                pv_raw = pv_raw[:-1]
            pv_strip = pv_raw.strip()
            if pv_strip in ("true", "false", "null") or (
                pv_strip and (pv_strip[0] in "[{0123456789-" and pv_strip[-1] in "]}0123456789")
            ):
                try:
                    args_dict[pk] = json.loads(pv_strip)
                    continue
                except Exception:
                    pass
            args_dict[pk] = pv_raw
        return {
            "name": xml_name,
            "arguments": args_dict,
            "arguments_json": json.dumps(args_dict, ensure_ascii=False),
        }

    return None


def _partial_tag_suffix_len(buf: str, tags: Tuple[str, ...]) -> int:
    """Return length of longest suffix of `buf` that is a strict prefix of any tag in `tags`."""
    best = 0
    for tag in tags:
        max_k = min(len(buf), len(tag) - 1)
        for k in range(max_k, best, -1):
            if buf.endswith(tag[:k]):
                best = k
                break
    return best


def parse_mistral_tool_calls_body(body: str) -> List[Dict[str, Any]]:
    """Parse Mistral `[TOOL_CALLS]` payload: JSON list/object OR `fn_name[ARGS]{...}`."""
    s = body.strip()
    if not s:
        return []
    out: List[Dict[str, Any]] = []

    # 1. Mistral v11 / n4-v6 `[TOOL_CALLS]name[ARGS]{...}` format (possibly chained)
    if _MISTRAL_ARGS_TAG in s:
        for seg in s.split(_MISTRAL_OPEN_TOOL):
            seg = seg.strip()
            if not seg or _MISTRAL_ARGS_TAG not in seg:
                continue
            name_part, args_part = seg.split(_MISTRAL_ARGS_TAG, 1)
            name = name_part.strip()
            # Optional `[CALL_ID]xxx` prefix stripping
            if "[CALL_ID]" in name:
                name = name.split("[CALL_ID]", 1)[0].strip()
            _, args_dict, args_str = _normalize_tool_call_obj({"name": name, "arguments": args_part.strip()})
            if name:
                out.append({"name": name, "arguments": args_dict, "arguments_json": args_str})
        if out:
            return out

    # 2. JSON array `[{"name": ..., "arguments": ...}, ...]` or single JSON object
    try:
        obj = json.loads(s)
        items = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
        for it in items:
            if not isinstance(it, dict):
                continue
            name, args_dict, args_str = _normalize_tool_call_obj(it)
            if name:
                out.append({"name": name, "arguments": args_dict, "arguments_json": args_str})
    except Exception:
        pass
    return out


class IncrementalToolThinkParser:
    """Low-latency streaming state machine splitting `<think>`/`[THINK]` and `<tool_call>`/`[TOOL_CALLS]`."""

    def __init__(
        self,
        stop_sequences: Optional[Sequence[str]] = None,
        *,
        parse_tools: bool = True,
        initial_state: str = "TEXT",
    ):
        init_s = str(initial_state or "TEXT").upper()
        if init_s not in ("TEXT", "THINK"):
            init_s = "TEXT"
        self._state = init_s  # "TEXT" | "THINK" | "TOOL" | "MISTRAL_TOOL"
        self._buf = ""
        self._tool_buf = ""
        self._think_close_tag = _CLOSE_THINK
        self._strip_leading_open_think = init_s == "THINK"
        self._parse_tools = bool(parse_tools)
        self._stops = [str(s) for s in (stop_sequences or []) if s]
        self._max_stop_len = max((len(s) for s in self._stops), default=0)
        self.stopped = False
        self.stop_sequence: Optional[str] = None

    def feed(self, chunk: str) -> List[Tuple[str, Any]]:
        if not chunk or self.stopped:
            return []
        self._buf += chunk
        events: List[Tuple[str, Any]] = []

        # Stop-sequence check across state buffer
        if self._stops:
            earliest_idx = -1
            matched_stop: Optional[str] = None
            for s in self._stops:
                idx = self._buf.find(s)
                if idx != -1 and (earliest_idx == -1 or idx < earliest_idx):
                    earliest_idx = idx
                    matched_stop = s
            if earliest_idx != -1:
                self._buf = self._buf[:earliest_idx]
                self.stopped = True
                self.stop_sequence = matched_stop
                events.extend(self._drain(final=True))
                return events

        events.extend(self._drain(final=False))
        return events

    def finish(self) -> List[Tuple[str, Any]]:
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> List[Tuple[str, Any]]:
        events: List[Tuple[str, Any]] = []
        while self._buf:
            if self._state == "TEXT":
                i_think = self._buf.find(_OPEN_THINK)
                i_mthink = self._buf.find(_MISTRAL_OPEN_THINK)
                i_tool = self._buf.find(_OPEN_TOOL) if self._parse_tools else -1
                i_mtool = self._buf.find(_MISTRAL_OPEN_TOOL) if self._parse_tools else -1
                cands = [
                    (i, kind, tag_len, close_tag)
                    for i, kind, tag_len, close_tag in (
                        (i_think, "THINK", len(_OPEN_THINK), _CLOSE_THINK),
                        (i_mthink, "THINK", len(_MISTRAL_OPEN_THINK), _MISTRAL_CLOSE_THINK),
                        (i_tool, "TOOL", len(_OPEN_TOOL), _CLOSE_TOOL),
                        (i_mtool, "MISTRAL_TOOL", len(_MISTRAL_OPEN_TOOL), ""),
                    )
                    if i != -1
                ]
                if cands:
                    idx, kind, tag_len, close_tag = min(cands, key=lambda x: x[0])
                    if idx > 0:
                        events.append(("text_delta", self._buf[:idx]))
                    self._buf = self._buf[idx + tag_len :]
                    self._state = kind
                    if kind == "THINK":
                        self._think_close_tag = close_tag
                    elif kind in ("TOOL", "MISTRAL_TOOL"):
                        self._tool_buf = ""
                    continue
                if final:
                    events.append(("text_delta", self._buf))
                    self._buf = ""
                    break
                open_tags = (
                    (_OPEN_THINK, _MISTRAL_OPEN_THINK, _OPEN_TOOL, _MISTRAL_OPEN_TOOL)
                    if self._parse_tools
                    else (_OPEN_THINK, _MISTRAL_OPEN_THINK)
                )
                hold = max(
                    _partial_tag_suffix_len(self._buf, open_tags),
                    _partial_tag_suffix_len(self._buf, tuple(self._stops)) if self._stops else 0,
                )
                emit_n = len(self._buf) - hold
                if emit_n > 0:
                    events.append(("text_delta", self._buf[:emit_n]))
                    self._buf = self._buf[emit_n:]
                break

            if self._state == "THINK":
                if self._strip_leading_open_think:
                    # Guard against a model redundantly emitting `<think>` right after a prompt-prefilled `<think>`
                    if self._buf.startswith(_OPEN_THINK):
                        self._buf = self._buf[len(_OPEN_THINK) :]
                        self._strip_leading_open_think = False
                        continue
                    if (not final) and _OPEN_THINK.startswith(self._buf):
                        break
                    self._strip_leading_open_think = False
                close_tag = self._think_close_tag
                i_close = self._buf.find(close_tag)
                if i_close != -1:
                    if i_close > 0:
                        events.append(("thinking_delta", self._buf[:i_close]))
                    self._buf = self._buf[i_close + len(close_tag) :]
                    self._state = "TEXT"
                    continue
                if final:
                    events.append(("thinking_delta", self._buf))
                    self._buf = ""
                    break
                hold = max(
                    _partial_tag_suffix_len(self._buf, (close_tag,)),
                    _partial_tag_suffix_len(self._buf, tuple(self._stops)) if self._stops else 0,
                )
                emit_n = len(self._buf) - hold
                if emit_n > 0:
                    events.append(("thinking_delta", self._buf[:emit_n]))
                    self._buf = self._buf[emit_n:]
                break

            if self._state == "MISTRAL_TOOL":
                if final:
                    self._tool_buf += self._buf
                    self._buf = ""
                    break
                hold = _partial_tag_suffix_len(self._buf, tuple(self._stops)) if self._stops else 0
                move_n = len(self._buf) - hold
                if move_n > 0:
                    self._tool_buf += self._buf[:move_n]
                    self._buf = self._buf[move_n:]
                break

            if self._state == "TOOL":
                i_close = self._buf.find(_CLOSE_TOOL)
                i_open = self._buf.find(_OPEN_TOOL)
                if i_open != -1 and (i_close == -1 or i_open < i_close):
                    cand = self._tool_buf + self._buf[:i_open]
                    if not cand.strip():
                        # Discard redundant doubled `<tool_call>` open tag
                        self._tool_buf = ""
                        self._buf = self._buf[i_open + len(_OPEN_TOOL) :]
                        continue
                    parsed = parse_single_tool_call_body(cand)
                    if parsed is not None:
                        # Recover malformed closing tag (`<tool_call>` missing `/`) after a complete call
                        events.append(("tool_call", parsed))
                        self._tool_buf = ""
                        self._buf = self._buf[i_open + len(_OPEN_TOOL) :]
                        self._state = "TEXT"
                        continue
                    # Literal `<tool_call>` inside a JSON string or XML parameter value: absorb & keep scanning
                    self._tool_buf += self._buf[: i_open + len(_OPEN_TOOL)]
                    self._buf = self._buf[i_open + len(_OPEN_TOOL) :]
                    continue
                if i_close != -1:
                    self._tool_buf += self._buf[:i_close]
                    self._buf = self._buf[i_close + len(_CLOSE_TOOL) :]
                    parsed = parse_single_tool_call_body(self._tool_buf)
                    if parsed is not None:
                        events.append(("tool_call", parsed))
                    else:
                        # Malformed `<tool_call>` degrades safely to visible text
                        events.append(("text_delta", f"{_OPEN_TOOL}{self._tool_buf}{_CLOSE_TOOL}"))
                    self._tool_buf = ""
                    self._state = "TEXT"
                    continue
                if final:
                    self._tool_buf += self._buf
                    self._buf = ""
                    break
                hold = max(
                    _partial_tag_suffix_len(self._buf, (_CLOSE_TOOL, _OPEN_TOOL)),
                    _partial_tag_suffix_len(self._buf, tuple(self._stops)) if self._stops else 0,
                )
                move_n = len(self._buf) - hold
                if move_n > 0:
                    self._tool_buf += self._buf[:move_n]
                    self._buf = self._buf[move_n:]
                break

        if final and not self.stopped:
            if self._state == "MISTRAL_TOOL" and self._tool_buf:
                parsed_list = parse_mistral_tool_calls_body(self._tool_buf)
                if parsed_list:
                    for tc in parsed_list:
                        events.append(("tool_call", tc))
                else:
                    events.append(("text_delta", f"{_MISTRAL_OPEN_TOOL}{self._tool_buf}"))
                self._tool_buf = ""
                self._state = "TEXT"
            elif self._state == "TOOL" and self._tool_buf:
                parsed = parse_single_tool_call_body(self._tool_buf)
                if parsed is not None:
                    events.append(("tool_call", parsed))
                else:
                    events.append(("text_delta", f"{_OPEN_TOOL}{self._tool_buf}"))
                self._tool_buf = ""
                self._state = "TEXT"
        elif final and self.stopped and self._state in ("TOOL", "MISTRAL_TOOL"):
            # Explicit stop sequence must NOT flush an unclosed pending tool call
            self._tool_buf = ""
            self._state = "TEXT"

        return events


def _finalize_parser_events(
    events: Sequence[Tuple[str, Any]],
    *,
    stopped: bool,
    id_prefix: str = "call_",
) -> Dict[str, Any]:
    think_parts: List[str] = []
    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    for ev_type, val in events:
        if ev_type == "thinking_delta":
            think_parts.append(val)
        elif ev_type == "text_delta":
            text_parts.append(val)
        elif ev_type == "tool_call":
            tc = dict(val)
            tc["id"] = f"{id_prefix}{uuid.uuid4().hex[:12]}"
            tool_calls.append(tc)
    raw_text_out = "".join(text_parts).strip("\r\n")
    if not raw_text_out.strip():
        text_out = ""
    elif stopped:
        text_out = raw_text_out.strip()
    else:
        text_out = raw_text_out
    return {
        "thinking": "".join(think_parts).strip(),
        # Strip only CR/LF unless empty or truncated by stop_sequences (preserves ` ` lines in unified diffs!)
        "text": text_out,
        "tool_calls": tool_calls,
    }


def parse_assistant_output(
    raw_text: str,
    *,
    stop_sequences: Optional[Sequence[str]] = None,
    id_prefix: str = "call_",
    parse_tools: bool = True,
    initial_state: str = "TEXT",
) -> Dict[str, Any]:
    """Parse complete model output into `{thinking, text, tool_calls}` for non-streaming JSON responses."""
    parser = IncrementalToolThinkParser(
        stop_sequences=stop_sequences, parse_tools=parse_tools, initial_state=initial_state
    )
    events = parser.feed(raw_text) + parser.finish()
    return _finalize_parser_events(events, stopped=parser.stopped, id_prefix=id_prefix)


def parse_assistant_stream(
    chunks: Iterable[str],
    *,
    stop_sequences: Optional[Sequence[str]] = None,
    id_prefix: str = "call_",
    parse_tools: bool = True,
    initial_state: str = "TEXT",
) -> Tuple[Dict[str, Any], int, bool, Optional[str]]:
    """Consume `chunks` with early-exit on `stop_sequences`, returning `(parsed, c_toks, stopped, stop_sequence)`."""
    parser = IncrementalToolThinkParser(
        stop_sequences=stop_sequences, parse_tools=parse_tools, initial_state=initial_state
    )
    events: List[Tuple[str, Any]] = []
    c_toks = 0
    for chunk in chunks:
        if not chunk:
            continue
        c_toks += 1
        events.extend(parser.feed(chunk))
        if parser.stopped:
            break
    events.extend(parser.finish())
    parsed = _finalize_parser_events(events, stopped=parser.stopped, id_prefix=id_prefix)
    return parsed, c_toks, parser.stopped, parser.stop_sequence


def stream_openai_sse(
    chunks: Iterable[str],
    model: str,
    completion_id: Optional[str] = None,
    stop_sequences: Optional[Sequence[str]] = None,
    parse_tools: bool = True,
    prompt_tokens: Optional[int] = None,
    include_usage: bool = True,
    max_tokens: Optional[int] = None,
    finish_reason_fn: Optional[Any] = None,
    initial_state: str = "TEXT",
) -> Iterator[bytes]:
    """Stream model text chunks as OpenAI `/v1/chat/completions` SSE with `reasoning_content` + optional `tool_calls`."""
    cid = completion_id or f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    parser = IncrementalToolThinkParser(
        stop_sequences=stop_sequences, parse_tools=parse_tools, initial_state=initial_state
    )
    sent_role = False
    sent_text = False
    tc_idx = 0
    c_toks = 0

    def _emit_events(events: List[Tuple[str, Any]]) -> Iterator[bytes]:
        nonlocal sent_role, sent_text, tc_idx
        for ev_type, val in events:
            if ev_type == "thinking_delta" and val:
                delta: Dict[str, Any] = {"reasoning_content": val}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                ev = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                yield f"data: {json.dumps(ev)}\n\n".encode("utf-8")
            elif ev_type == "text_delta" and val:
                # Skip leading pure newline chunks between `</think>` and content, but preserve leading spaces (` `)!
                if not sent_text and not val.strip("\r\n"):
                    continue
                sent_text = True
                delta = {"content": val}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                ev = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                yield f"data: {json.dumps(ev)}\n\n".encode("utf-8")
            elif ev_type == "tool_call":
                call_id = f"call_{uuid.uuid4().hex[:12]}"
                delta_start: Dict[str, Any] = {
                    "tool_calls": [
                        {
                            "index": tc_idx,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": val["name"], "arguments": ""},
                        }
                    ]
                }
                if not sent_role:
                    delta_start["role"] = "assistant"
                    delta_start["content"] = None
                    sent_role = True
                ev1 = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta_start, "finish_reason": None}],
                }
                yield f"data: {json.dumps(ev1)}\n\n".encode("utf-8")
                ev2 = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": tc_idx, "function": {"arguments": val["arguments_json"]}}
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(ev2)}\n\n".encode("utf-8")
                tc_idx += 1

    for chunk in chunks:
        if not chunk:
            continue
        c_toks += 1
        yield from _emit_events(parser.feed(chunk))
        if parser.stopped:
            break
    yield from _emit_events(parser.finish())

    hit_length = False
    if not parser.stopped:
        if callable(finish_reason_fn):
            try:
                hit_length = finish_reason_fn(c_toks) == "length"
            except Exception:
                hit_length = False
        elif max_tokens is not None and int(max_tokens) > 0 and c_toks >= int(max_tokens):
            hit_length = True
    finish_reason = "tool_calls" if tc_idx > 0 else ("length" if hit_length else "stop")
    end_ev = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    yield f"data: {json.dumps(end_ev)}\n\n".encode("utf-8")
    if include_usage and prompt_tokens is not None:
        usage_ev = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(c_toks),
                "total_tokens": int(prompt_tokens) + int(c_toks),
            },
        }
        yield f"data: {json.dumps(usage_ev)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"


def _fmt_anth_sse(event: str, payload: Dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")


def stream_anthropic_sse(
    chunks: Iterable[str],
    model: str,
    *,
    input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    msg_id: Optional[str] = None,
    stop_sequences: Optional[Sequence[str]] = None,
    parse_tools: bool = True,
    max_tokens: Optional[int] = None,
    finish_reason_fn: Optional[Any] = None,
    initial_state: str = "TEXT",
) -> Iterator[bytes]:
    """Stream model text chunks as Anthropic `/v1/messages` SSE (`thinking`, `text`, and optional `tool_use` blocks)."""
    mid = msg_id or f"msg_{uuid.uuid4().hex[:16]}"
    usage_init: Dict[str, Any] = {"input_tokens": int(input_tokens), "output_tokens": 0}
    if cache_read_input_tokens > 0:
        usage_init["cache_read_input_tokens"] = int(cache_read_input_tokens)

    yield _fmt_anth_sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": mid,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": usage_init,
            },
        },
    )

    parser = IncrementalToolThinkParser(
        stop_sequences=stop_sequences, parse_tools=parse_tools, initial_state=initial_state
    )
    open_block_type: Optional[str] = None  # None | "thinking" | "text"
    block_idx = 0
    out_toks = 0
    tool_count = 0

    def _close_open() -> Iterator[bytes]:
        nonlocal open_block_type, block_idx
        if open_block_type is not None:
            yield _fmt_anth_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
            open_block_type = None
            block_idx += 1

    def _emit_events(events: List[Tuple[str, Any]]) -> Iterator[bytes]:
        nonlocal open_block_type, block_idx, tool_count
        for ev_type, val in events:
            if ev_type == "thinking_delta" and val:
                if open_block_type != "thinking":
                    yield from _close_open()
                    yield _fmt_anth_sse(
                        "content_block_start",
                        {"type": "content_block_start", "index": block_idx, "content_block": {"type": "thinking", "thinking": ""}},
                    )
                    open_block_type = "thinking"
                yield _fmt_anth_sse(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": val}},
                )
            elif ev_type == "text_delta" and val:
                # Skip leading pure newline fragments (e.g. `\n` between `</think>` and content), preserve leading spaces!
                if open_block_type != "text" and not val.strip("\r\n"):
                    continue
                if open_block_type != "text":
                    yield from _close_open()
                    yield _fmt_anth_sse(
                        "content_block_start",
                        {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}},
                    )
                    open_block_type = "text"
                yield _fmt_anth_sse(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": val}},
                )
            elif ev_type == "tool_call":
                yield from _close_open()
                tid = f"toolu_{uuid.uuid4().hex[:12]}"
                yield _fmt_anth_sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": block_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": tid,
                            "name": val["name"],
                            "input": {},
                        },
                    },
                )
                yield _fmt_anth_sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": {"type": "input_json_delta", "partial_json": val["arguments_json"]},
                    },
                )
                yield _fmt_anth_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                block_idx += 1
                tool_count += 1

    for chunk in chunks:
        if not chunk:
            continue
        out_toks += 1
        yield from _emit_events(parser.feed(chunk))
        if parser.stopped:
            break
    yield from _emit_events(parser.finish())
    yield from _close_open()

    # Anthropic requires at least one content block on empty replies
    if block_idx == 0:
        yield _fmt_anth_sse(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        )
        yield _fmt_anth_sse("content_block_stop", {"type": "content_block_stop", "index": 0})

    hit_length = False
    if not parser.stopped:
        if callable(finish_reason_fn):
            try:
                hit_length = finish_reason_fn(out_toks) == "length"
            except Exception:
                hit_length = False
        elif max_tokens is not None and int(max_tokens) > 0 and out_toks >= int(max_tokens):
            hit_length = True

    if tool_count > 0:
        stop_reason = "tool_use"
        stop_seq_out = None
    elif parser.stopped:
        stop_reason = "stop_sequence"
        stop_seq_out = parser.stop_sequence
    elif hit_length:
        stop_reason = "max_tokens"
        stop_seq_out = None
    else:
        stop_reason = "end_turn"
        stop_seq_out = None

    yield _fmt_anth_sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq_out},
            "usage": {"output_tokens": out_toks},
        },
    )
    yield _fmt_anth_sse("message_stop", {"type": "message_stop"})
