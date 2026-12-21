from invram_run.tool_parser import IncrementalToolThinkParser, parse_assistant_output


OPEN = '<tool_call>\n{"name": "lookup_weather", "arguments": {"city": "Tokyo"}}\n'
CLOSED = OPEN + "</tool_call>"


def test_pending_call_at_every_split():
    for chunks in [[OPEN], list(OPEN)] + [[OPEN[:i], OPEN[i:]] for i in range(len(OPEN) + 1)]:
        parser = IncrementalToolThinkParser()
        for chunk in chunks:
            assert parser.feed(chunk) == []
        assert not parser._buf
        [(kind, call)] = parser.finish()
        assert kind == "tool_call"
        assert call["name"] == "lookup_weather"
        assert call["arguments"] == {"city": "Tokyo"}
        assert parser.finish() == []


def test_closed_then_pending_call_preserves_text_and_thinking():
    result = parse_assistant_output("<think>plan</think>Checking " + CLOSED + OPEN.replace("Tokyo", "Paris"))
    assert result["thinking"] == "plan"
    assert result["text"] == "Checking"
    assert [call["arguments"]["city"] for call in result["tool_calls"]] == ["Tokyo", "Paris"]


def test_malformed_pending_call_falls_back_to_text():
    for text in ('<tool_call>{"name":"f","arguments":', '<tool_call>{bad json}'):
        result = parse_assistant_output(text)
        assert result["tool_calls"] == []
        assert result["text"] == text
    assert not parse_assistant_output("<tool_call>")["tool_calls"]
    assert not parse_assistant_output("<tool_call></tool_call>")["tool_calls"]


def test_explicit_stop_does_not_flush_pending_call():
    parser = IncrementalToolThinkParser(stop_sequences=["STOP"])
    assert parser.feed(OPEN) == []
    assert parser.feed("STOP") == []
    assert parser.finish() == []
