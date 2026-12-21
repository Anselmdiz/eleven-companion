"""One-shot (non streamed) Ollama calls: JSON-constrained output and tool calls."""
import json

import httpx
import pytest

from jarvis.llm import LLM, ToolsUnsupported

SCHEMA = {"type": "object", "properties": {"intent": {"type": "string"}}, "required": ["intent"]}


def _llm(handler, model="qwen3:8b"):
    return LLM("http://ollama", model, transport=httpx.MockTransport(handler))


def test_chat_json_posts_schema_without_stream_and_parses():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": '{"intent": "self"}'}, "done": True})
    out = _llm(handler).chat_json([{"role": "user", "content": "x"}], SCHEMA)
    assert out == {"intent": "self"}
    body = seen[0]
    assert body["stream"] is False and body["format"] == SCHEMA and body["think"] is False
    assert body["options"]["temperature"] == 0 and body["options"]["num_predict"] == 120
    assert body["options"]["num_ctx"] == 4096


@pytest.mark.parametrize("handler", [
    lambda req: httpx.Response(200, json={"message": {"content": "not json"}}),
    lambda req: httpx.Response(200, json={"message": {"content": "[1, 2]"}}),
    lambda req: httpx.Response(500, json={"error": "boom"}),
])
def test_chat_json_returns_none_on_invalid_json_or_http_error(handler):
    assert _llm(handler).chat_json([{"role": "user", "content": "x"}], SCHEMA) is None


def test_chat_json_returns_none_on_timeout():
    def handler(req):
        raise httpx.ReadTimeout("slow", request=req)
    assert _llm(handler).chat_json([{"role": "user", "content": "x"}], SCHEMA, timeout_s=0.1) is None


def test_chat_tools_returns_message_with_tool_calls():
    seen = []
    call = {"function": {"name": "character", "arguments": {}}}

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "",
                                                     "tool_calls": [call]}, "done": True})
    tools = [{"type": "function", "function": {"name": "character", "parameters": {"type": "object"}}}]
    msg = _llm(handler).chat_tools([{"role": "user", "content": "x"}], tools)
    assert msg["tool_calls"] == [call]
    assert seen[0]["tools"] == tools and seen[0]["stream"] is False


def test_chat_tools_raises_tools_unsupported():
    def handler(req):
        return httpx.Response(400, json={"error": "registry.ollama.ai/library/gemma3:12b does not support tools"})
    with pytest.raises(ToolsUnsupported):
        _llm(handler, "gemma3:12b").chat_tools([{"role": "user", "content": "x"}], [])
