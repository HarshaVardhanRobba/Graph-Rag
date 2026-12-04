"""Test doubles for the LLM gateway (backend/app/gateway_client.py)."""

import json


def completion(item) -> dict:
    """An OpenAI-format chat completion dict. `item` is a tool-call payload (dict), None (a
    reply with no tool call), or a string (a plain text reply)."""
    if isinstance(item, str):
        message = {"role": "assistant", "content": item, "tool_calls": None}
    elif item is None:
        message = {"role": "assistant", "content": "hello", "tool_calls": None}
    else:
        call = {"type": "function", "function": {"name": "tool", "arguments": json.dumps(item)}}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
    return {"model": "fake-model", "choices": [{"index": 0, "message": message}]}


class FakeGateway:
    """Mimics GatewayClient.chat. Each queued item is a tool-call payload (dict), None (no
    tool call), a string (a plain reply) or an Exception to raise. Every request is kept as
    {"feature", "request_class", "messages", **params}."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def chat(self, feature, request_class, messages, **params):
        self.requests.append(
            {"feature": feature, "request_class": request_class, "messages": messages, **params}
        )
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return completion(item)
